// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::{cli, config::Configuration};
use clap::{CommandFactory, FromArgMatches, Parser};

const BASE: &str = "http://127.0.0.1:41823";
const KEY: &str = "private-test-session";
const SERVED: &str = "org/loaded-model";

fn client(agent: &str, flags: &[&str]) -> Client {
    cli::Cli::try_parse_from(
        ["flare", "start", agent, "--model", "org/core@gb10"]
            .into_iter()
            .chain(flags.iter().copied()),
    )
    .unwrap()
    .into_session()
    .1
    .unwrap()
}

fn model() -> Model {
    Model::from_info(
        serde_json::from_value(json!({"id": SERVED})).unwrap(),
        &json!({
            "model_info": {"flare.context_length": 65536},
            "capabilities": ["completion", "tools", "thinking"]
        }),
    )
    .unwrap()
}

#[test]
fn omitting_the_core_selects_local_discovery_and_rejects_loading_options() {
    let address = |flags: &[&str], settings: &str| {
        let matches = cli::Cli::command()
            .try_get_matches_from(
                ["flare", "start", "opencode"]
                    .into_iter()
                    .chain(flags.iter().copied()),
            )
            .unwrap();
        let (cli, owned) = cli::Cli::from_arg_matches(&matches).unwrap().into_session();
        assert!(owned.is_none());
        let cli::Command::Start(start) = cli.command else {
            panic!()
        };
        start.attach_address(
            matches.subcommand_matches("start").unwrap(),
            &Configuration::parse(settings).unwrap().server,
        )
    };
    assert_eq!(address(&[], "").unwrap(), "127.0.0.1:8000".parse().unwrap());
    let settings = "[server]\nhost='0.0.0.0'\nport=9123";
    assert_eq!(
        address(&["--temp", "0.7"], settings).unwrap(),
        "127.0.0.1:9123".parse().unwrap()
    );
    assert_eq!(
        address(&["--port", "8123", "--api-key-file", "key"], settings).unwrap(),
        "127.0.0.1:8123".parse().unwrap()
    );
    for flag in [
        &["--gpus", "1"][..],
        &["--offline"],
        &["--kv-cache-limit", "memory"],
    ] {
        assert!(address(flag, "").unwrap_err().contains("--model"));
    }
    assert!(address(&["--port", "0"], "").is_err());
    assert!(
        cli::Cli::try_parse_from([
            "flare",
            "start",
            "pi",
            "--model",
            "core",
            "--api-key-file",
            "key"
        ])
        .is_err()
    );
}

#[test]
fn discovery_authenticates_private_servers_and_only_supplies_a_saved_key_on_challenge() {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;

    for (credential, id, protected) in [
        (Credential::Saved(KEY), SERVED, false),
        (Credential::Saved(KEY), SERVED, true),
        (Credential::Private(KEY), MODEL, true),
    ] {
        let challenge = protected && matches!(credential, Credential::Saved(_));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            let respond = |method: &str, key: Option<&str>, status: &str, body: Value| {
                let (mut stream, _) = listener.accept().unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut reader = BufReader::new(&stream);
                let mut headers = String::new();
                while !headers.ends_with("\r\n\r\n") {
                    assert_ne!(reader.read_line(&mut headers).unwrap(), 0);
                }
                assert!(headers.starts_with(method));
                let headers = headers.to_ascii_lowercase();
                let header = |name: &str| headers.lines().find_map(|line| line.strip_prefix(name));
                assert_eq!(
                    header("authorization: "),
                    key.map(|key| format!("bearer {key}")).as_deref()
                );
                if method.starts_with("POST") {
                    let mut bytes = vec![0; header("content-length: ").unwrap().parse().unwrap()];
                    reader.read_exact(&mut bytes).unwrap();
                    assert_eq!(
                        serde_json::from_slice::<Value>(&bytes).unwrap(),
                        json!({"model":id})
                    );
                }
                let body = body.to_string();
                write!(stream, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            };
            if challenge {
                respond("GET /v1/models ", None, "401 Unauthorized", json!({}));
            }
            respond(
                "GET /v1/models ",
                protected.then_some(KEY),
                "200 OK",
                json!({"data":[{
                    "id": id, "root": "checkpoint",
                    "max_model_len": 262144,
                    "architecture": {"input_modalities":["text","image"],"output_modalities":["text"]},
                    "flare": {
                        "default_max_tokens": 262144,
                        "sampling_defaults": {"temperature":1.0, "top_k":20, "top_p":0.95, "min_p":0.0},
                        "sampling_ranges": {"temperature":{"min":0.7,"max":1.0},"top_k":null},
                        "thinking_token_budget": 1536
                    }
                }]}),
            );
            respond(
                "POST /api/show ",
                Some(if protected { KEY } else { "local" }),
                "200 OK",
                json!({"capabilities":["completion","tools","thinking"],"model_info":{"general.name":id}}),
            );
        });
        let (model, key) = Model::discover(&base, credential).unwrap();
        server.join().unwrap();
        assert_eq!(key, if protected { KEY } else { "local" });
        assert_eq!(model.id, id);
        assert_eq!(model.flare["sampling_defaults"]["top_k"], 20);
        assert_eq!(model.flare["thinking_token_budget"], 1536);
        let dir = tempfile::tempdir().unwrap();
        let cmd = client("opencode", &[])
            .command(dir.path(), &base, key, &model)
            .unwrap();
        let config: Value = serde_json::from_str(env(&cmd, "OPENCODE_CONFIG_CONTENT")).unwrap();
        let entry = &config["providers"]["flare"]["models"][id];
        assert_eq!(entry["limit"], json!({"context":262144, "output":32768}));
        assert_eq!(entry["capabilities"]["input"], json!(["text", "image"]));
        assert_eq!(entry["capabilities"]["output"], json!(["text"]));
        assert_eq!(entry["capabilities"]["tools"], true);
        assert_eq!(entry["capabilities"]["reasoning"]["supported"], true);
        assert_eq!(entry["capabilities"]["temperature"], true);
        assert_eq!(entry["body"], json!({}));
    }
}

#[test]
fn discovery_uses_show_only_for_missing_card_fields() {
    let info = json!({
        "model_info":{"general.name":SERVED, "flare.context_length":8192},
        "capabilities":["completion","vision"]
    });
    let discover = |card| Model::from_info(serde_json::from_value(card).unwrap(), &info).unwrap();
    let legacy = discover(json!({"id":SERVED}));
    assert_eq!(legacy.context, 8192);
    assert!(legacy.vision && !legacy.tools && !legacy.thinking);
    assert!(!legacy.adjustable_temperature());

    let partial = discover(json!({
        "id":SERVED, "max_model_len":4096,
        "architecture":{"input_modalities":["text"]},
        "flare":{"sampling_ranges":{"temperature":{"min":1.0,"max":1.0}}}
    }));
    assert_eq!(partial.context, 4096);
    assert!(!partial.vision && !partial.adjustable_temperature());
    let dir = tempfile::tempdir().unwrap();
    client("vscode", &["--temp", "0.8"])
        .command(dir.path(), BASE, KEY, &partial)
        .unwrap();
    let config = read(dir.path(), "User/chatLanguageModels.json");
    let entry = &config[0]["models"][0];
    assert_eq!(entry["vision"], false);
    assert_eq!(entry["maxInputTokens"], 3072);
    assert_eq!(entry["maxOutputTokens"], 1024);
    assert_eq!(entry["modelOptions"], json!({"temperature":0.8}));
}

#[test]
fn discovery_rejects_a_changed_model_invalid_limit_or_non_text_card() {
    let info = json!({
        "model_info":{"general.name":SERVED, "flare.context_length":8192},
        "capabilities":["completion","vision"]
    });
    for card in [
        json!({"id":"other"}),
        json!({"id":SERVED,"max_model_len":1}),
        json!({"id":SERVED,"architecture":{"input_modalities":["image"]}}),
        json!({"id":SERVED,"architecture":{"output_modalities":["video"]}}),
    ] {
        assert!(Model::from_info(serde_json::from_value(card).unwrap(), &info).is_err());
    }
}

fn env<'a>(command: &'a Command, name: &str) -> &'a str {
    command
        .get_envs()
        .find(|(key, _)| key == &name)
        .unwrap()
        .1
        .unwrap()
        .to_str()
        .unwrap()
}

fn read(dir: &Path, name: &str) -> Value {
    serde_json::from_slice(&fs::read(dir.join(name)).unwrap()).unwrap()
}

#[test]
fn local_session_uses_run_loading_options_and_ignores_public_listener_defaults() {
    let matches = cli::Cli::command()
        .try_get_matches_from([
            "flare",
            "start",
            "opencode",
            "--model",
            "org/core@gb10",
            "--gpus",
            "1,2",
            "--verify-weights",
            "--publisher-keys",
            "publisher.json",
            "--offline",
            "--max-concurrency",
            "3",
            "--kv-cache-limit",
            "auto",
        ])
        .unwrap();
    let (mut cli, client) = cli::Cli::from_arg_matches(&matches).unwrap().into_session();
    client.unwrap().validate().unwrap();
    let config = Configuration::parse(
        "[server]\nhost='0.0.0.0'\nport=8090\napi_key='persistent'\nscheduler_policy='throughput'\n[memory]\nkv_cache_limit='concurrency'\n[defaults]\nmax_concurrency=4\n[paths]\ncore_cache='~/models'"
    ).unwrap();
    config.apply(&mut cli, &matches, Path::new("home")).unwrap();
    let cli::Command::Run(mut run) = cli.command else {
        panic!()
    };
    config
        .apply_model(&mut run.serving, Some(&mut run.served_model_name), &[])
        .unwrap();
    assert_eq!(run.bind_address(), "127.0.0.1:0".parse().unwrap());
    assert!(run.no_advertise);
    assert_eq!(run.scheduler_policy, "throughput");
    assert_eq!(
        run.kv_cache_limit,
        flare_helios::runtime_core::KvCacheLimit::Auto
    );
    assert_eq!(run.served_model_name.as_deref(), Some(MODEL));
    assert_eq!(run.core.as_deref(), Some(Path::new("org/core@gb10")));
    assert_eq!(run.gpus, [1, 2]);
    assert!(run.hub.offline && run.verify_weights);
    assert_eq!(run.publisher_keys, [Path::new("publisher.json")]);
    assert_eq!(
        run.hub.core_cache.as_deref(),
        Some(Path::new("home/models"))
    );
    assert_eq!(run.max_concurrency.unwrap().get(), 3);
    assert_ne!(session_key().unwrap(), session_key().unwrap());
}

#[test]
fn opencode_pins_the_private_server_and_passes_the_exact_request_fields() {
    let client = client(
        "opencode",
        &[
            "--temp",
            "1.0",
            "--top-p",
            "0.95",
            "--top-k",
            "20",
            "--min-p",
            "0.0",
            "--reasoning-effort",
            "high",
            "--",
            "run",
            "--format",
            "json",
            "a b; $HOME",
        ],
    );
    client.validate().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let cmd = client.command(dir.path(), BASE, KEY, &model()).unwrap();
    assert_eq!(cmd.get_program(), "opencode");
    assert_eq!(
        cmd.get_args().collect::<Vec<_>>(),
        ["run", "--standalone", "--format", "json", "a b; $HOME"]
    );
    let config: Value = serde_json::from_str(env(&cmd, "OPENCODE_CONFIG_CONTENT")).unwrap();
    let provider = &config["providers"]["flare"];
    assert_eq!(config["model"], "flare/org/loaded-model");
    assert_eq!(config["small_model"], config["model"]);
    assert_eq!(provider["settings"]["baseURL"], format!("{BASE}/v1"));
    assert_eq!(env(&cmd, provider["env"][0].as_str().unwrap()), KEY);
    let entry = &provider["models"][SERVED];
    assert_eq!(entry["limit"]["context"], 65536);
    assert_eq!(entry["capabilities"]["input"], json!(["text"]));
    assert_eq!(
        entry["body"],
        json!({
            "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "reasoning_effort": "high"
        })
    );
}

#[test]
fn invalid_options_fail_before_loading() {
    for (option, value) in [
        ("--temp", "inf"),
        ("--temp", "-1"),
        ("--top-p", "1.01"),
        ("--min-p", "NaN"),
        ("--top-k", "-2"),
        ("--top-k", "0.5"),
        ("--reasoning-effort", "auto"),
        ("--host", "0.0.0.0"),
    ] {
        assert!(
            cli::Cli::try_parse_from([
                "flare", "start", "opencode", "--model", "demo", option, value
            ])
            .is_err()
        );
    }
    assert!(client("codex", &["--top-p", "0.9"]).validate().is_err());
    assert!(client("dsh", &["--temp", "1"]).validate().is_err());
    assert!(client("vscode", &["--min-p", "0"]).validate().is_err());
    assert!(
        Model::from_info(
            serde_json::from_value(json!({"id": SERVED})).unwrap(),
            &json!({
                "capabilities":["image_generation"], "model_info":{"flare.context_length":4096}
            })
        )
        .is_err()
    );
    assert_eq!(
        client("pi", &["--top-k", "-1"]).request(),
        json!({"top_k":-1})
    );
}

#[test]
fn messages_and_responses_use_protocol_specific_effort_and_credentials() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let flags = ["--reasoning-effort", "high"];
    let cmd = client("claude", &flags)
        .command(path, BASE, KEY, &model())
        .unwrap();
    assert_eq!(env(&cmd, "ANTHROPIC_BASE_URL"), BASE);
    assert_eq!(env(&cmd, "ANTHROPIC_API_KEY"), KEY);
    assert!(cmd.get_args().any(|arg| arg == SERVED));
    let settings = read(path, "settings.json");
    assert_eq!(settings["env"]["ANTHROPIC_BASE_URL"], BASE);
    assert_eq!(settings["env"]["ANTHROPIC_API_KEY"], KEY);
    assert_eq!(settings["env"]["ANTHROPIC_AUTH_TOKEN"], "");
    assert_eq!(settings["env"]["CLAUDE_CODE_USE_VERTEX"], "");
    assert_eq!(settings["apiKeyHelper"], "");
    assert!(cmd.get_args().any(|arg| arg == path.join("settings.json")));
    let body: Value = serde_json::from_str(env(&cmd, "CLAUDE_CODE_EXTRA_BODY")).unwrap();
    assert_eq!(body, json!({"output_config":{"effort":"high"}}));

    let cmd = client("codex", &flags)
        .command(path, BASE, KEY, &model())
        .unwrap();
    assert_eq!(Path::new(env(&cmd, "CODEX_HOME")), path);
    let config: toml::Value =
        toml::from_str(&fs::read_to_string(path.join("config.toml")).unwrap()).unwrap();
    assert_eq!(config["model_reasoning_effort"].as_str(), Some("high"));
    let provider = &config["model_providers"]["flare"];
    assert_eq!(provider["wire_api"].as_str(), Some("responses"));
    assert_eq!(provider["base_url"].as_str().unwrap(), format!("{BASE}/v1"));
    assert_eq!(env(&cmd, provider["env_key"].as_str().unwrap()), KEY);
    let entry = &read(path, config["model_catalog_json"].as_str().unwrap())["models"][0];
    assert_eq!(config["model"].as_str(), Some(SERVED));
    assert_eq!(entry["slug"], SERVED);
    assert_eq!(entry["default_reasoning_level"], "high");
    assert_eq!(entry["context_window"], 65536);
    assert_eq!(entry["input_modalities"], json!(["text"]));
}

#[test]
fn chat_clients_use_private_settings_and_the_bound_port() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let command = |name, flags: &[&str]| {
        client(name, flags)
            .command(path, BASE, KEY, &model())
            .unwrap()
    };
    let cmd = command("vscode", &["--temperature", "0.5"]);
    assert_eq!(cmd.get_program(), "code");
    assert!(cmd.get_args().any(|arg| arg == "--wait"));
    assert!(cmd.get_args().any(|arg| arg == path));
    let entry = &read(path, "User/chatLanguageModels.json")[0]["models"][0];
    assert_eq!(entry["id"], SERVED);
    assert_eq!(entry["url"], format!("{BASE}/v1/chat/completions"));
    assert_eq!(
        entry["requestHeaders"]["Authorization"],
        format!("Bearer {KEY}")
    );
    assert_eq!(entry["modelOptions"], json!({"temperature":0.5}));

    let cmd = command("dsh", &["--reasoning-effort", "high"]);
    assert_eq!(Path::new(env(&cmd, "DSH_HOME")), path);
    assert_eq!(cmd.get_args().next().unwrap(), "web");
    let patch = read(path, "flare.patch.yml");
    assert_eq!(
        patch[0]["config"]["providers"]["flare"]["baseURL"],
        format!("{BASE}/v1")
    );
    assert_eq!(patch[1]["config"]["reasoningEffort"], "high");
    assert_eq!(patch[1]["config"]["model"], SERVED);

    let cmd = command("hermes", &["--top-k", "20"]);
    assert_eq!(Path::new(env(&cmd, "HERMES_HOME")), path);
    assert_eq!(
        Path::new(env(&cmd, "HERMES_GATEWAY_LOCK_DIR")),
        path.join("gateway-locks")
    );
    let config = read(path, "config.yaml");
    assert_eq!(config["gateway"]["unmanaged_idle_exit_seconds"], 2);
    assert_eq!(config["model"]["provider"], "custom:flare");
    assert_eq!(config["model"]["default"], SERVED);
    assert_eq!(
        config["providers"]["flare"]["base_url"],
        format!("{BASE}/v1")
    );
    assert_eq!(
        config["providers"]["flare"]["extra_body"],
        json!({"top_k":20})
    );

    let cmd = command("openclaw", &[]);
    assert_eq!(cmd.get_args().collect::<Vec<_>>(), ["tui", "--local"]);
    assert_eq!(Path::new(env(&cmd, "OPENCLAW_STATE_DIR")), path);
    let config = read(path, "openclaw.json");
    assert_eq!(
        config["agents"]["defaults"]["model"]["primary"],
        "flare/org/loaded-model"
    );
    assert_eq!(
        config["models"]["providers"]["flare"]["baseUrl"],
        format!("{BASE}/v1")
    );

    let cmd = command("pi", &["--min-p", "0"]);
    assert_eq!(Path::new(env(&cmd, "PI_CODING_AGENT_DIR")), path);
    let provider = &read(path, "models.json")["providers"]["flare"];
    assert_eq!(provider["models"][0]["id"], SERVED);
    assert!(cmd.get_args().any(|arg| arg == SERVED));
    assert_eq!(provider["baseUrl"], format!("{BASE}/v1"));
    assert_eq!(provider["apiKey"], "${FLARE_SESSION_KEY}");
    assert_eq!(env(&cmd, KEY_ENV), KEY);
    assert_eq!(
        provider["models"][0]["samplingParams"],
        json!({"min_p":0.0})
    );
}

#[test]
fn headless_dsh_preserves_the_prompt_and_maps_disabled_reasoning() {
    let dir = tempfile::tempdir().unwrap();
    let client = client(
        "dsh",
        &["--reasoning-effort", "none", "--", "headless", "a b"],
    );
    let cmd = client.command(dir.path(), BASE, KEY, &model()).unwrap();
    let mut args = cmd.get_args();
    assert_eq!(args.next().unwrap(), "headless");
    assert_eq!(args.next().unwrap(), "--patch");
    let patch = read(dir.path(), args.next().unwrap().to_str().unwrap());
    assert_eq!(args.collect::<Vec<_>>(), ["a b"]);
    let provider = &patch[0]["config"]["providers"]["flare"];
    assert_eq!(provider["models"][0]["reasoningEfforts"]["off"], "none");
    assert_eq!(patch[1]["config"]["reasoningEffort"], "off");
}

#[cfg(unix)]
#[test]
fn supervisor_returns_the_process_status_and_reaps_on_shutdown() {
    let dir = tempfile::tempdir().unwrap();
    let marker = dir.path().join("launched");
    assert!(supervise(Command::new("touch").arg(&marker), || false).is_err());
    assert!(!marker.exists());
    let mut exit = Command::new("sh");
    exit.args(["-c", "exit 23"]);
    assert_eq!(supervise(&mut exit, || true).unwrap(), ExitCode::from(23));
    let mut sleep = Command::new("sleep");
    sleep.arg("60");
    let running = std::cell::Cell::new(true);
    assert_eq!(
        supervise(&mut sleep, || running.replace(false)).unwrap(),
        ExitCode::FAILURE
    );
    assert!(supervise(&mut Command::new("no-such-flare-client"), || true).is_err());
}
