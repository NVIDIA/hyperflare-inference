// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! Session-scoped coding clients for a local Flare listener.

use std::{
    ffi::OsString,
    fs,
    net::SocketAddr,
    path::Path,
    process::{Child, Command, ExitCode},
    thread,
    time::{Duration, Instant},
};

use clap::{Args, ValueEnum};
use ring::rand::{SecureRandom, SystemRandom};
use serde::Deserialize;
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

// Private servers use this alias. Attached clients use the server's advertised ID.
pub const MODEL: &str = "flare";
const KEY_ENV: &str = "FLARE_SESSION_KEY";

pub fn session_key() -> Result<String> {
    let mut bytes = [0u8; 32];
    SystemRandom::new()
        .fill(&mut bytes)
        .map_err(|_| "could not generate a session key")?;
    Ok(bytes.iter().map(|byte| format!("{byte:02x}")).collect())
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Agent {
    Opencode,
    Claude,
    Codex,
    Vscode,
    Dsh,
    Hermes,
    Openclaw,
    Pi,
}

#[derive(Debug, Args)]
pub struct Client {
    /// Installed client to run. OpenCode requires version 2. VS Code uses the code executable.
    #[arg(value_enum)]
    agent: Agent,

    /// Sampling temperature. The loaded core bounds all sampling requests.
    #[arg(long = "temp", visible_alias = "temperature", value_parser = temperature)]
    temperature: Option<f64>,

    /// Nucleus sampling probability.
    #[arg(long, value_parser = probability)]
    top_p: Option<f64>,

    /// Top-k cutoff. Use -1 or 0 to disable.
    #[arg(long, allow_negative_numbers = true, value_parser = clap::value_parser!(i32).range(-1..))]
    top_k: Option<i32>,

    /// Minimum relative token probability.
    #[arg(long, value_parser = probability)]
    min_p: Option<f64>,

    /// Requested reasoning effort, interpreted by the core's prompt encoder.
    #[arg(long, value_parser = ["none", "minimal", "low", "medium", "high", "xhigh", "max"])]
    reasoning_effort: Option<String>,

    /// Arguments for the client, after --.
    #[arg(last = true, value_name = "CLIENT_ARGS")]
    args: Vec<OsString>,
}

fn temperature(value: &str) -> std::result::Result<f64, String> {
    value
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v >= 0.)
        .ok_or_else(|| "expected a finite, nonnegative temperature".into())
}

fn probability(value: &str) -> std::result::Result<f64, String> {
    value
        .parse::<f64>()
        .ok()
        .filter(|v| (0.0..=1.0).contains(v))
        .ok_or_else(|| "expected a probability between 0 and 1".into())
}

enum Credential<'a> {
    Private(&'a str),
    Saved(&'a str),
}

#[derive(Deserialize)]
struct Catalog {
    data: Vec<Card>,
}

#[derive(Deserialize)]
struct Card {
    id: String,
    max_model_len: Option<u32>,
    #[serde(default)]
    architecture: Architecture,
    #[serde(default)]
    flare: Value,
}

#[derive(Default, Deserialize)]
struct Architecture {
    input_modalities: Option<Vec<String>>,
    output_modalities: Option<Vec<String>>,
}

struct Model {
    id: String,
    context: u64,
    vision: bool,
    thinking: bool,
    tools: bool,
    flare: Value,
}

impl Model {
    fn discover<'a>(base: &str, credential: Credential<'a>) -> Result<(Self, &'a str)> {
        // Keep credentials on the selected loopback listener.
        let http: ureq::Agent = ureq::Agent::config_builder()
            .proxy(None)
            .max_redirects(0)
            .timeout_global(Some(Duration::from_secs(5)))
            .build()
            .into();
        let url = format!("{base}/v1/models");
        let authenticated = |key: &str| {
            http.get(&url)
                .header("authorization", format!("Bearer {key}"))
                .call()
        };
        let (mut response, key) = match credential {
            Credential::Private(key) => (authenticated(key)?, key),
            // Some clients require a nonempty key even on a public listener.
            // Never give them a saved credential unless the server requires it.
            Credential::Saved(key) => match http.get(&url).call() {
                Ok(response) => (response, "local"),
                Err(ureq::Error::StatusCode(401)) if !key.is_empty() => (authenticated(key)?, key),
                Err(error) => return Err(error.into()),
            },
        };
        let catalog: Catalog = serde_json::from_str(&response.body_mut().read_to_string()?)?;
        let [card]: [Card; 1] = catalog
            .data
            .try_into()
            .map_err(|_| "expected exactly one loaded Flare model")?;
        if card.id.trim().is_empty() {
            return Err("missing served model ID".into());
        }
        if matches!(credential, Credential::Private(_)) && card.id != MODEL {
            return Err("unexpected model ID on the private Flare server".into());
        }
        let mut response = http
            .post(format!("{base}/api/show"))
            .header("authorization", format!("Bearer {key}"))
            .header("content-type", "application/json")
            .send(json!({"model": card.id}).to_string())?;
        let info = serde_json::from_str(&response.body_mut().read_to_string()?)?;
        Ok((Self::from_info(card, &info)?, key))
    }

    fn from_info(card: Card, info: &Value) -> Result<Self> {
        let details = &info["model_info"];
        if details
            .get("general.name")
            .is_some_and(|name| name != &card.id)
        {
            return Err("model ID changed between /v1/models and /api/show".into());
        }
        let capabilities = info["capabilities"]
            .as_array()
            .ok_or("missing model capabilities")?;
        let has = |name: &str| capabilities.iter().any(|cap| cap == name);
        let input = card.architecture.input_modalities;
        let output = card.architecture.output_modalities;
        if input
            .as_ref()
            .is_some_and(|types| !types.iter().any(|t| t == "text"))
        {
            return Err("coding clients require a core with text input".into());
        }
        if !output.map_or_else(
            || has("completion"),
            |types| types.iter().any(|t| t == "text"),
        ) {
            return Err("coding clients require a core with text output".into());
        }
        let context = card
            .max_model_len
            .map(u64::from)
            .or_else(|| details["flare.context_length"].as_u64())
            .filter(|&n| n >= 2)
            .ok_or("missing or invalid model context length")?;
        Ok(Self {
            id: card.id,
            context,
            vision: input.map_or_else(|| has("vision"), |types| types.iter().any(|t| t == "image")),
            thinking: has("thinking"),
            tools: has("tools"),
            flare: card.flare,
        })
    }

    fn adjustable_temperature(&self) -> bool {
        let range = &self.flare["sampling_ranges"]["temperature"];
        matches!((range["min"].as_f64(), range["max"].as_f64()), (Some(min), Some(max)) if min < max)
    }
}

impl Client {
    pub fn validate(&self) -> Result<()> {
        let sampling = self.temperature.is_some()
            || self.top_p.is_some()
            || self.top_k.is_some()
            || self.min_p.is_some();
        match self.agent {
            Agent::Codex | Agent::Dsh if sampling => {
                return Err("Codex and DeepSeek Harness accept --reasoning-effort only. Omit sampling flags or use OpenCode.".into());
            }
            Agent::Codex if self.reasoning_effort.as_deref() == Some("max") => {
                return Err("Codex accepts reasoning effort up to xhigh".into());
            }
            Agent::Vscode
                if self.top_k.is_some()
                    || self.min_p.is_some()
                    || self.reasoning_effort.is_some() =>
            {
                return Err("VS Code accepts only --temp and --top-p as model options".into());
            }
            _ => {}
        }
        Ok(())
    }

    fn request(&self) -> Value {
        let mut body = json!({
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "reasoning_effort": self.reasoning_effort,
        });
        body.as_object_mut().unwrap().retain(|_, v| !v.is_null());
        body
    }

    pub fn run(
        &self,
        address: SocketAddr,
        key: &str,
        running: impl Fn() -> bool,
    ) -> Result<ExitCode> {
        let base = format!("http://{address}");
        let (model, key) = Model::discover(&base, Credential::Private(key))?;
        self.launch(&base, key, &model, running)
    }

    pub fn attach(
        &self,
        address: SocketAddr,
        key: &str,
        running: impl Fn() -> bool,
    ) -> Result<ExitCode> {
        let base = format!("http://{address}");
        let (model, key) = Model::discover(&base, Credential::Saved(key)).map_err(|error| {
            if matches!(error.downcast_ref::<ureq::Error>(), Some(ureq::Error::StatusCode(401 | 403))) {
                format!("Flare at {base} rejected authentication. Check --api-key-file, server.api_key_file or server.api_key.")
            } else {
                format!("Cannot use the Flare server at {base} ({error}). Check --port or pass --model CORE to start a private server.")
            }
        })?;
        self.launch(&base, key, &model, running)
    }

    fn launch(
        &self,
        base: &str,
        key: &str,
        model: &Model,
        running: impl Fn() -> bool,
    ) -> Result<ExitCode> {
        let mut builder = tempfile::Builder::new();
        builder.prefix("flare-client-");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(fs::Permissions::from_mode(0o700));
        }
        let dir = if matches!(self.agent, Agent::Codex) {
            // Codex refuses to install its command helpers under the system temp directory.
            let root = crate::environment::home_directory()?.join(".cache/flare");
            fs::create_dir_all(&root)?;
            builder.tempdir_in(root)?
        } else {
            builder.tempdir()?
        };
        let mut command = self.command(dir.path(), base, key, model)?;
        let result = supervise(&mut command, running);
        if matches!(self.agent, Agent::Hermes) {
            // Hermes runs its session gateway in a separate process. Keep the home
            // available until it finishes draining, without signalling a PID from disk.
            let pid = dir.path().join("gateway.pid");
            let deadline = Instant::now() + Duration::from_secs(10);
            while pid.try_exists()? {
                if Instant::now() >= deadline {
                    return Err("Hermes gateway did not exit after the client disconnected".into());
                }
                thread::sleep(Duration::from_millis(100));
            }
        }
        result
    }

    fn command(&self, dir: &Path, base: &str, key: &str, model: &Model) -> Result<Command> {
        let api = format!("{base}/v1");
        let id = model.id.as_str();
        let selector = format!("flare/{id}");
        let context = model.context;
        // Leave space for the conversation on clients that require a fixed output budget.
        let output = (context / 4).clamp(1, 32768);
        let input = if model.vision {
            json!(["text", "image"])
        } else {
            json!(["text"])
        };
        let mut body = self.request();
        let mut args = self.args.as_slice();
        let mut command = match self.agent {
            Agent::Opencode => Command::new("opencode"),
            Agent::Claude => Command::new("claude"),
            Agent::Codex => Command::new("codex"),
            Agent::Vscode => Command::new("code"),
            Agent::Dsh => Command::new("dsh"),
            Agent::Hermes => Command::new("hermes"),
            Agent::Openclaw => Command::new("openclaw"),
            Agent::Pi => Command::new("pi"),
        };
        match self.agent {
            Agent::Opencode => {
                let config = json!({
                    "model": selector, "small_model": selector,
                    "providers": {"flare": {
                        "name": "Flare", "env": [KEY_ENV],
                        "package": "@opencode/ai/providers/openai-compatible",
                        "settings": {"baseURL": api},
                        "models": {(id): {
                            "name": "Flare", "body": body,
                            "limit": {"context": context, "output": output},
                            "capabilities": {"tools": model.tools, "input": input, "output": ["text"],
                                "temperature": model.adjustable_temperature(), "reasoning": {"supported": model.thinking}}
                        }}
                    }}
                });
                if let Some((first, tail)) = args.split_first()
                    && matches!(first.to_str(), Some("run" | "models" | "mini" | "acp"))
                {
                    command.arg(first);
                    args = tail;
                }
                command
                    .arg("--standalone")
                    .env(KEY_ENV, key)
                    .env("OPENCODE_CONFIG_CONTENT", config.to_string());
            }
            Agent::Claude => {
                if let Some(effort) = body.as_object_mut().unwrap().remove("reasoning_effort") {
                    body["output_config"] = json!({"effort": effort});
                }
                // Claude applies project settings after process variables. Pin the same
                // route in --settings and keep credential helpers off the local listener.
                let mut env = std::collections::BTreeMap::from([
                    ("ANTHROPIC_BASE_URL", base.to_owned()),
                    ("ANTHROPIC_API_KEY", key.to_owned()),
                    ("CLAUDE_CODE_MAX_CONTEXT_TOKENS", context.to_string()),
                    ("CLAUDE_CODE_MAX_OUTPUT_TOKENS", output.to_string()),
                    ("CLAUDE_CODE_EXTRA_BODY", body.to_string()),
                    ("CLAUDE_CODE_SUBAGENT_MODEL", "inherit".into()),
                ]);
                command.envs(&env);
                for name in [
                    "ANTHROPIC_AUTH_TOKEN",
                    "ANTHROPIC_UNIX_SOCKET",
                    "CLAUDE_CODE_OAUTH_TOKEN",
                    "CLAUDE_CODE_USE_BEDROCK",
                    "CLAUDE_CODE_USE_VERTEX",
                    "CLAUDE_CODE_USE_FOUNDRY",
                    "CLAUDE_CODE_USE_MANTLE",
                    "CLAUDE_CODE_USE_ANTHROPIC_AWS",
                    "CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD",
                ] {
                    command.env_remove(name);
                    env.insert(name, String::new());
                }
                let path = dir.join("settings.json");
                fs::write(&path, json!({"env": env, "apiKeyHelper": ""}).to_string())?;
                command.args(["--model", id, "--settings"]).arg(path);
            }
            Agent::Codex => {
                let mut catalog: Value =
                    serde_json::from_str(include_str!("../../docs/clients/codex-models.json"))?;
                let mut config: toml::Table =
                    toml::from_str(include_str!("../../docs/clients/codex.toml"))?;
                let entry = &mut catalog["models"][0];
                entry["slug"] = id.into();
                config["model"] = id.into();
                entry["context_window"] = context.into();
                entry["input_modalities"] = input;
                if let Some(effort) = &self.reasoning_effort {
                    config.insert("model_reasoning_effort".into(), effort.as_str().into());
                    entry["default_reasoning_level"] = json!(effort);
                    entry["supported_reasoning_levels"] =
                        json!([{"effort": effort, "description": "Flare session"}]);
                    entry["supports_reasoning_summaries"] = true.into();
                }
                let catalog_path = dir.join("models.json");
                fs::write(&catalog_path, catalog.to_string())?;
                config["model_catalog_json"] = toml::Value::try_from(&catalog_path)?;
                let provider = config["model_providers"]["flare"].as_table_mut().unwrap();
                provider.insert("base_url".into(), api.into());
                provider.insert("env_key".into(), KEY_ENV.into());
                fs::write(dir.join("config.toml"), toml::to_string(&config)?)?;
                command.env("CODEX_HOME", dir).env(KEY_ENV, key);
            }
            Agent::Vscode => {
                let config = json!([{"name": "Flare", "vendor": "customendpoint", "models": [{
                    "id": id, "name": "Flare", "url": format!("{api}/chat/completions"),
                    "apiType": "chat-completions", "requestHeaders": {"Authorization": format!("Bearer {key}")},
                    "contextWindow": context, "maxInputTokens": context - output, "maxOutputTokens": output,
                    "vision": model.vision, "toolCalling": model.tools, "thinking": model.thinking,
                    "modelOptions": body
                }]}]);
                fs::create_dir(dir.join("User"))?;
                fs::write(dir.join("User/chatLanguageModels.json"), config.to_string())?;
                command
                    .args(["--new-window", "--wait", "--user-data-dir"])
                    .arg(dir);
                if args.is_empty() {
                    command.arg(".");
                }
                eprintln!("Select Flare in the VS Code Chat model picker.");
            }
            Agent::Dsh => {
                let mut selection = json!({"provider": "flare", "model": id});
                let mut entry = json!({"id": id, "contextWindow": context, "maxTokens": output, "input": input});
                if let Some(effort) = &self.reasoning_effort {
                    if effort == "none" {
                        // DSH requires a thinking level alongside its off switch.
                        selection["reasoningEffort"] = "off".into();
                        entry["reasoningEfforts"] = json!({"off": "none", "high": "high"});
                    } else {
                        selection["reasoningEffort"] = json!(effort);
                        entry["reasoningEfforts"] = json!({(effort): effort});
                    }
                }
                let patch = json!([
                    {"id": "llm-pi-ai", "name": "@deepseek-ai/dsh-llm-pi-ai", "config": {"providers": {
                        "flare": {"api": "openai-completions", "baseURL": api, "apiKeyEnv": KEY_ENV,
                            "compat": {"maxTokensField": "max_tokens", "supportsDeveloperRole": false,
                                "supportsReasoningEffort": true},
                            "models": [entry]}
                    }}},
                    {"id": "agent-default-model", "name": "@deepseek-ai/dsh-agent-default-model", "config": selection}
                ]);
                let path = dir.join("flare.patch.yml");
                fs::write(&path, patch.to_string())?;
                if let Some((first, tail)) = args.split_first()
                    && matches!(first.to_str(), Some("web" | "headless"))
                {
                    command.arg(first);
                    args = tail;
                } else {
                    command.arg("web");
                }
                command
                    .arg("--patch")
                    .arg(path)
                    .env("DSH_HOME", dir)
                    .env(KEY_ENV, key);
            }
            Agent::Hermes => {
                let config = json!({
                    "gateway": {"unmanaged_idle_exit_seconds": 2},
                    "model": {"provider": "custom:flare", "default": id, "api_mode": "openai", "context_length": context},
                    "providers": {"flare": {"base_url": api, "api_mode": "openai", "key_env": KEY_ENV, "extra_body": body}}
                });
                fs::write(dir.join("config.yaml"), config.to_string())?;
                command
                    .env("HERMES_HOME", dir)
                    .env("HERMES_GATEWAY_LOCK_DIR", dir.join("gateway-locks"))
                    .env_remove("HERMES_TUI_GATEWAY_URL")
                    .env_remove("HERMES_PROFILE")
                    .env_remove("HERMES_CONFIG")
                    .env_remove("HERMES_CONFIG_PATH")
                    .env(KEY_ENV, key);
            }
            Agent::Openclaw | Agent::Pi => {
                let mut providers = json!({"flare": {"api": "openai-completions", "baseUrl": api,
                "apiKey": format!("${{{KEY_ENV}}}"), "models": [{
                    "id": id, "name": "Flare", "contextWindow": context,
                    "maxTokens": output, "input": input
                }]}});
                command.env(KEY_ENV, key);
                if matches!(self.agent, Agent::Pi) {
                    providers["flare"]["models"][0]["samplingParams"] = body;
                    fs::write(
                        dir.join("models.json"),
                        json!({"providers": providers}).to_string(),
                    )?;
                    command.env("PI_CODING_AGENT_DIR", dir).args([
                        "--provider",
                        "flare",
                        "--model",
                        id,
                    ]);
                } else {
                    let config = json!({
                        "models": {"mode": "replace", "providers": providers},
                        "agents": {"defaults": {
                            "model": {"primary": selector},
                            "models": {(selector): {"params": {"extra_body": body}}},
                            "skipBootstrap": true, "workspace": std::env::current_dir()?
                        }},
                        "memory": {"search": {"provider": "none", "fallback": "none"}}
                    });
                    let path = dir.join("openclaw.json");
                    fs::write(&path, config.to_string())?;
                    command
                        .env("OPENCLAW_CONFIG_PATH", path)
                        .env("OPENCLAW_STATE_DIR", dir);
                    if args.is_empty() {
                        command.args(["tui", "--local"]);
                    }
                }
            }
        }
        command.args(args);
        Ok(command)
    }
}

fn supervise(command: &mut Command, running: impl Fn() -> bool) -> Result<ExitCode> {
    if !running() {
        return Err("server stopped before client launch".into());
    }
    let mut child = command.spawn().map_err(|e| {
        format!(
            "could not start {}. Check that it is installed and on PATH ({e})",
            command.get_program().to_string_lossy()
        )
    })?;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                return Ok(status
                    .code()
                    .and_then(|n| u8::try_from(n).ok())
                    .map(ExitCode::from)
                    .unwrap_or(ExitCode::FAILURE));
            }
            Ok(None) if running() => thread::sleep(Duration::from_millis(100)),
            result => {
                stop(&mut child)?;
                result?;
                return Ok(ExitCode::FAILURE);
            }
        }
    }
}

fn stop(child: &mut Child) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        // The child has not been reaped, so its PID still belongs to this session.
        unsafe {
            libc::kill(child.id() as libc::pid_t, libc::SIGTERM);
        }
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if child.try_wait()?.is_some() {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(50));
        }
    }
    child.kill()?;
    child.wait()?;
    Ok(())
}

#[cfg(test)]
mod tests;
