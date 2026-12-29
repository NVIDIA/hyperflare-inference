/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Sampling-parameter clamps: which request values count, and how request preparation
//! reports them.

use super::clamps::SamplingClampCounts;
use super::*;
use crate::frontend::{Asset, FrontendAssets, FrontendSettings};
use crate::server::protocol::{Protocol, decode};
use serde_json::json;
use sha2::{Digest, Sha256};

fn field(parameter: SamplingParameter, value: Value) -> Map<String, Value> {
    let mut body = Map::new();
    body.insert(parameter.name().into(), value);
    body
}

fn clamps_of(parameters: &[SamplingParameter]) -> SamplingClamps {
    let mut clamps = SamplingClamps::default();
    for &parameter in parameters {
        clamps.insert(parameter);
    }
    clamps
}

fn counted(
    body: &Map<String, Value>,
    defaults: &SamplingParameters,
    ranges: &SamplingRanges,
) -> SamplingClampCounts {
    let counts = SamplingClampCounts::default();
    counts.record(
        sampling_parameters_clamped(body, defaults, ranges)
            .unwrap()
            .1,
    );
    counts
}

/// Counts in `SamplingParameter::ALL` order: temperature, top_p, top_k, min_p,
/// repetition_penalty, presence_penalty, frequency_penalty.
fn counts_of(counts: &SamplingClampCounts) -> Vec<u64> {
    SamplingParameter::ALL
        .iter()
        .map(|&parameter| counts.count(parameter))
        .collect()
}

#[test]
fn fixed_cores_count_each_explicit_nondefault_value_under_its_parameter() {
    let defaults = SamplingParameters::default();
    let ranges = SamplingRanges::default();
    for (index, value) in [
        json!(0),
        json!(0.5),
        json!(1),
        json!(0.2),
        json!(1.5),
        json!(-3),
        json!(9),
    ]
    .into_iter()
    .enumerate()
    {
        let parameter = SamplingParameter::ALL[index];
        let body = field(parameter, value.clone());
        let (sampling, clamps) = sampling_parameters_clamped(&body, &defaults, &ranges).unwrap();
        assert_eq!(clamps, clamps_of(&[parameter]), "{parameter:?}");
        assert_eq!(
            sampling.values(),
            defaults.values(),
            "{parameter:?} {value}"
        );
        assert_eq!(sampling.top_k, defaults.top_k, "{parameter:?} {value}");
        let mut expected = [0; 7];
        expected[index] = 1;
        assert_eq!(
            counts_of(&counted(&body, &defaults, &ranges)),
            expected,
            "{parameter:?}"
        );
    }

    // A negative fixed `top_k` clamps the spellings that disable top-k filtering.
    let disabled = SamplingParameters {
        top_k: -1,
        ..SamplingParameters::default()
    };
    assert_eq!(
        counts_of(&counted(
            &field(SamplingParameter::TopK, json!(0)),
            &disabled,
            &ranges
        )),
        vec![0, 0, 1, 0, 0, 0, 0]
    );
    assert_eq!(
        counts_of(&counted(
            &field(SamplingParameter::TopK, json!(u64::MAX)),
            &disabled,
            &ranges
        )),
        vec![0, 0, 1, 0, 0, 0, 0]
    );
    assert_eq!(
        counts_of(&counted(
            &field(SamplingParameter::TopK, json!(-1)),
            &disabled,
            &ranges
        )),
        vec![0; 7]
    );

    // One request clamping several parameters counts each of them once.
    let every = json!({"temperature":0,"top_p":0.5,"top_k":0,"min_p":0.2,
        "repetition_penalty":1.5,"presence_penalty":-3,"frequency_penalty":9});
    assert_eq!(
        counts_of(&counted(every.as_object().unwrap(), &defaults, &ranges)),
        vec![1; 7]
    );
}

#[test]
fn bounded_cores_count_only_values_strictly_outside_the_inclusive_range() {
    let defaults = SamplingParameters::default();
    let ranges = SamplingRanges {
        temperature: Some(SamplingRange { min: 0.5, max: 1.5 }),
        top_p: Some(SamplingRange { min: 0.5, max: 1. }),
        min_p: Some(SamplingRange { min: 0., max: 0.5 }),
        repetition_penalty: Some(SamplingRange { min: 0.5, max: 2. }),
        presence_penalty: Some(SamplingRange { min: -2., max: 2. }),
        frequency_penalty: Some(SamplingRange { min: -1., max: 1. }),
        top_k: Some(SamplingRange { min: 1, max: 100 }),
    };
    let cases: [(SamplingParameter, &[Value], &[Value]); 7] = [
        (
            SamplingParameter::Temperature,
            &[json!(0.5), json!(1.0), json!(1.5)],
            &[json!(-1e100), json!(0.4999), json!(1.5001), json!(1e100)],
        ),
        (
            SamplingParameter::TopP,
            &[json!(0.5), json!(0.95), json!(1)],
            &[json!(0.4999), json!(1.0001)],
        ),
        (
            SamplingParameter::TopK,
            &[json!(1), json!(50), json!(100)],
            &[
                json!(i64::MIN),
                json!(-1),
                json!(0),
                json!(101),
                json!(u64::MAX),
            ],
        ),
        (
            SamplingParameter::MinP,
            &[json!(0), json!(0.5)],
            &[json!(-0.0001), json!(0.5001)],
        ),
        (
            SamplingParameter::RepetitionPenalty,
            &[json!(0.5), json!(2)],
            &[json!(0.4999), json!(2.0001)],
        ),
        (
            SamplingParameter::PresencePenalty,
            &[json!(-2), json!(0), json!(2)],
            &[json!(-2.0001), json!(2.0001)],
        ),
        (
            SamplingParameter::FrequencyPenalty,
            &[json!(-1), json!(1)],
            &[json!(-1.0001), json!(1.0001)],
        ),
    ];
    for (index, (parameter, inside, outside)) in cases.into_iter().enumerate() {
        for value in inside {
            let body = field(parameter, value.clone());
            let (sampling, clamps) =
                sampling_parameters_clamped(&body, &defaults, &ranges).unwrap();
            assert!(clamps.is_empty(), "{parameter:?} {value}");
            assert_eq!(
                counts_of(&counted(&body, &defaults, &ranges)),
                vec![0; 7],
                "{parameter:?} {value}"
            );
            match parameter {
                SamplingParameter::TopK => {
                    assert_eq!(sampling.top_k, value.as_i64().unwrap() as i32, "{value}");
                }
                SamplingParameter::Temperature => {
                    assert_eq!(
                        sampling.temperature,
                        value.as_f64().unwrap() as f32,
                        "{value}"
                    );
                }
                _ => {}
            }
        }
        for value in outside {
            let mut expected = [0; 7];
            expected[index] = 1;
            assert_eq!(
                counts_of(&counted(
                    &field(parameter, value.clone()),
                    &defaults,
                    &ranges
                )),
                expected,
                "{parameter:?} {value}"
            );
        }
    }

    // Values inside the declared bounds beside clamped ones leave no trace.
    let mixed = json!({"temperature":0.7,"top_k":50,"top_p":2,"min_p":1});
    assert_eq!(
        counts_of(&counted(mixed.as_object().unwrap(), &defaults, &ranges)),
        vec![0, 1, 0, 1, 0, 0, 0]
    );
}

#[test]
fn decimal_at_the_advertised_fp32_limit_is_not_a_policy_change() {
    let defaults = SamplingParameters {
        temperature: 0.7,
        ..SamplingParameters::default()
    };
    let ranges = SamplingRanges::default();
    for (input, count) in [(0.7, 0), (0.69, 1), (0.71, 1)] {
        let body = field(SamplingParameter::Temperature, json!(input));
        assert_eq!(
            counted(&body, &defaults, &ranges).count(SamplingParameter::Temperature),
            count
        );
    }
}

#[test]
fn omitted_and_null_fields_never_count_and_invalid_values_are_rejected() {
    let defaults = SamplingParameters {
        seed: 123,
        top_k: -1,
        ..SamplingParameters::default()
    };
    let ranges = SamplingRanges::default();
    for body in [
        json!({}),
        json!({"temperature":null,"top_p":null,"top_k":null,"min_p":null,
            "repetition_penalty":null,"presence_penalty":null,"frequency_penalty":null}),
    ] {
        let (sampling, clamps) =
            sampling_parameters_clamped(body.as_object().unwrap(), &defaults, &ranges).unwrap();
        assert!(clamps.is_empty(), "{body}");
        assert_eq!(sampling.values(), defaults.values(), "{body}");
        assert_eq!((sampling.top_k, sampling.seed), (-1, 123), "{body}");
    }

    for value in [
        json!({"temperature":"0.5"}),
        json!({"temperature":false}),
        json!({"top_k":1.5}),
        json!({"seed":-1}),
    ] {
        let body = value.as_object().unwrap();
        assert!(
            sampling_parameters_clamped(body, &defaults, &ranges).is_err(),
            "{value}"
        );
    }
}

/// A tokenizer-only frontend for raw Completions. Its fixed sampling contract keeps
/// every explicit distribution value and `top_k` other than the defaults.
struct Ingress {
    frontend: Frontend,
    compiler: crate::grammar::GrammarCompiler,
    config: ModelConfig,
}

impl Ingress {
    fn load() -> Self {
        let bytes = crate::grammar::tests::byte_tokenizer()
            .to_string(false)
            .unwrap();
        let path = std::env::temp_dir().join(format!(
            "flare-sampling-clamps-{}-{:?}.json",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, &bytes).unwrap();
        let settings: FrontendSettings = serde_json::from_value(json!({
            "prompt_encoder": 4, "tokenizer": {}, "eos_token_ids": [256],
        }))
        .unwrap();
        let frontend = Frontend::load_with_settings(
            FrontendAssets {
                tokenizer: Asset {
                    sha256: format!("{:x}", Sha256::digest(&bytes)),
                    path: path.clone(),
                    range: None,
                },
                tokens: Default::default(),
                chat_template: None,
            },
            Default::default(),
            &settings,
        )
        .unwrap();
        std::fs::remove_file(&path).unwrap();
        let mut config =
            crate::frontend::test_support::model_config(crate::model::testing::metadata());
        config.contract.vocabulary = frontend.tokenizer().get_vocab_size(true);
        config.contract.input_vocabulary = config.contract.vocabulary;
        config.eos_token_ids = vec![256];
        config.limits.max_sequence_tokens = 16;
        let compiler = crate::grammar::GrammarCompiler::new(
            frontend.tokenizer(),
            config.contract.vocabulary,
            &config.eos_token_ids,
            &[],
        )
        .unwrap();
        Self {
            frontend,
            compiler,
            config,
        }
    }

    /// Prepares every choice of a decoded request the way `http::start_generation` does,
    /// returning the choice count and the request's stream mode.
    fn prepare(&self, clamps: &SamplingClampCounts, body: Value) -> Result<(usize, bool)> {
        let decoded = decode(Protocol::Completions, body, false)?;
        let size = decoded.request.generation_count()?;
        let mut prepared = Vec::with_capacity(size);
        for index in 0..size {
            prepared.push(prepare_validated_inference_with_prefix(
                &self.frontend,
                None,
                &self.compiler,
                &self.config,
                &decoded.request,
                index,
                false,
                None,
                None,
                false,
            )?);
        }
        let sampling_clamps = prepared
            .first()
            .map(|p| p.sampling_clamps)
            .unwrap_or_default();
        if !sampling_clamps.is_empty() {
            clamps.record(sampling_clamps);
        }
        Ok((size, decoded.stream))
    }
}

#[test]
fn ingress_counts_each_clamped_parameter_once_per_accepted_request() {
    let ingress = Ingress::load();
    let counts = SamplingClampCounts::default();
    let clamped = json!({"prompt":"a", "max_tokens":4, "temperature":0, "top_k":1});
    for stream in [false, true] {
        let mut body = clamped.clone();
        body["stream"] = json!(stream);
        assert_eq!(ingress.prepare(&counts, body).unwrap(), (1, stream));
    }
    assert_eq!(counts_of(&counts), vec![2, 0, 2, 0, 0, 0, 0]);

    // Four choices share one request's sampling parameters.
    let batched = json!({"prompt":["a", "b"], "n":2, "max_tokens":4, "top_p":0.5});
    assert_eq!(ingress.prepare(&counts, batched).unwrap().0, 4);
    assert_eq!(counts_of(&counts), vec![2, 1, 2, 0, 0, 0, 0]);

    // Values at the declared bounds and omitted fields are not clamps.
    ingress
        .prepare(
            &counts,
            json!({"prompt":"a", "max_tokens":4, "temperature":1, "top_k":20}),
        )
        .unwrap();
    assert_eq!(counts_of(&counts), vec![2, 1, 2, 0, 0, 0, 0]);

    // A choice rejected after its sampling values resolved fails the request.
    for body in [
        json!({"prompt":"a", "max_tokens":64, "temperature":0}),
        json!({"prompt":["a", "bbbbbbbbbbbbbbbbbbbb"], "max_tokens":4, "temperature":0}),
    ] {
        assert!(ingress.prepare(&counts, body.clone()).is_err(), "{body}");
    }
    // A request that generates nothing resolves sampling values without counting them.
    ingress
        .prepare(
            &counts,
            json!({"prompt":"a", "max_tokens":0, "temperature":0}),
        )
        .unwrap();
    assert_eq!(counts_of(&counts), vec![2, 1, 2, 0, 0, 0, 0]);
}

#[test]
fn filtered_parser_tools_stamp_namespace_only_when_bare_name_is_unique_in_full_catalog() {
    let tok_bytes = crate::grammar::tests::byte_tokenizer()
        .to_string(false)
        .unwrap();
    let tpl_bytes = "{% for m in messages %}{{ m.content }}{% mark %}{% endfor %}";
    let tok_path = std::env::temp_dir().join(format!(
        "flare-ns-stamp-tok-{}-{:?}.json",
        std::process::id(),
        std::thread::current().id()
    ));
    let tpl_path = std::env::temp_dir().join(format!(
        "flare-ns-stamp-tpl-{}-{:?}.jinja",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::write(&tok_path, &tok_bytes).unwrap();
    std::fs::write(&tpl_path, tpl_bytes).unwrap();
    let frontend = Frontend::load(
        FrontendAssets {
            tokenizer: Asset {
                sha256: format!("{:x}", Sha256::digest(&tok_bytes)),
                path: tok_path.clone(),
                range: None,
            },
            tokens: Default::default(),
            chat_template: Some(Asset {
                sha256: format!("{:x}", Sha256::digest(tpl_bytes.as_bytes())),
                path: tpl_path.clone(),
                range: None,
            }),
        },
        Default::default(),
    )
    .unwrap();
    std::fs::remove_file(&tok_path).unwrap();
    std::fs::remove_file(&tpl_path).unwrap();
    let mut config = crate::frontend::test_support::model_config(crate::model::testing::metadata());
    config.contract.vocabulary = frontend.tokenizer().get_vocab_size(true);
    config.contract.input_vocabulary = config.contract.vocabulary;
    config.contract.frontend.tools = Some(crate::model::contract::ToolParser {
        kind: crate::model::contract::ToolParserKind::QwenCoder,
        wrapping_newlines: 0,
        tag_separator: String::new(),
        open: String::new(),
        close: String::new(),
        args_marker: String::new(),
        call_id_marker: String::new(),
    });
    config.eos_token_ids = vec![256];
    config.limits.max_sequence_tokens = 2048;
    let compiler = crate::grammar::GrammarCompiler::new(
        frontend.tokenizer(),
        config.contract.vocabulary,
        &config.eos_token_ids,
        &[],
    )
    .unwrap();

    let prepare_tools = |body: Value| {
        let decoded = decode(Protocol::Responses, body, false).unwrap();
        let prepared = prepare_validated_inference_with_prefix(
            &frontend,
            None,
            &compiler,
            &config,
            &decoded.request,
            0,
            false,
            None,
            None,
            false,
        )
        .unwrap();
        prepared.output.unwrap().content.tools
    };

    // 1. Exact bare `lookup` + namespaced `db__lookup` under Named("db__lookup"):
    // parser tool must NOT receive `namespace`, preserving exact-match precedence.
    let exact_tools = prepare_tools(json!({
        "input": "hi",
        "tools": [
            {"type": "function", "name": "lookup", "parameters": {"type": "object", "properties": {}}},
            {"type": "namespace", "name": "db", "tools": [
                {"type": "function", "name": "lookup", "parameters": {"type": "object", "properties": {}}}
            ]}
        ],
        "tool_choice": {"type": "function", "name": "db__lookup"}
    }));
    assert_eq!(exact_tools.len(), 1);
    assert_eq!(exact_tools[0]["function"]["name"], "db__lookup");
    assert!(exact_tools[0]["function"].get("namespace").is_none());

    // 2. Ambiguous `a__lookup` + `b__lookup` under Named("a__lookup"):
    // parser tool must NOT receive `namespace`, preserving ambiguity rejection.
    let ambig_tools = prepare_tools(json!({
        "input": "hi",
        "tools": [
            {"type": "namespace", "name": "a", "tools": [
                {"type": "function", "name": "lookup", "parameters": {"type": "object", "properties": {}}}
            ]},
            {"type": "namespace", "name": "b", "tools": [
                {"type": "function", "name": "lookup", "parameters": {"type": "object", "properties": {}}}
            ]}
        ],
        "tool_choice": {"type": "function", "name": "a__lookup"}
    }));
    assert_eq!(ambig_tools.len(), 1);
    assert_eq!(ambig_tools[0]["function"]["name"], "a__lookup");
    assert!(ambig_tools[0]["function"].get("namespace").is_none());

    // 3. Unique `db__lookup` + unrelated `other__fetch` under Named("db__lookup"):
    // parser tool DOES receive `namespace: "db"`.
    let unique_tools = prepare_tools(json!({
        "input": "hi",
        "tools": [
            {"type": "namespace", "name": "db", "tools": [
                {"type": "function", "name": "lookup", "parameters": {"type": "object", "properties": {}}}
            ]},
            {"type": "namespace", "name": "other", "tools": [
                {"type": "function", "name": "fetch", "parameters": {"type": "object", "properties": {}}}
            ]}
        ],
        "tool_choice": {"type": "function", "name": "db__lookup"}
    }));
    assert_eq!(unique_tools.len(), 1);
    assert_eq!(unique_tools[0]["function"]["name"], "db__lookup");
    assert_eq!(unique_tools[0]["function"]["namespace"], "db");

    // 4. Strict namespaced tool under ToolChoice::Auto wires bare_alias into the
    // compiled Qwen grammar so bare `<function=lookup>` cannot bypass strict constraints.
    let auto_decoded = decode(
        Protocol::Responses,
        json!({
            "input": "hi",
            "tools": [
                {"type": "namespace", "name": "db", "tools": [
                    {
                        "type": "function",
                        "name": "lookup",
                        "strict": true,
                        "parameters": {
                            "type": "object",
                            "properties": {"q": {"type": "string", "pattern": "^ok$"}},
                            "required": ["q"],
                            "additionalProperties": false
                        }
                    }
                ]}
            ]
        }),
        false,
    )
    .unwrap();
    let accepts = |wire: &[u8]| -> bool {
        let prepared = prepare_validated_inference_with_prefix(
            &frontend,
            None,
            &compiler,
            &config,
            &auto_decoded.request,
            0,
            false,
            None,
            None,
            false,
        )
        .unwrap();
        let mut grammar = prepared.prompt.grammar.expect("strict grammar must compile");
        for &byte in wire {
            if grammar.advance(u32::from(byte)).is_err() {
                return false;
            }
        }
        grammar.allows(256)
    };
    assert!(
        accepts(b"<tool_call><function=db__lookup><parameter=q>ok</parameter></function></tool_call>"),
        "canonical namespaced strict tool with valid arg must be accepted"
    );
    assert!(
        !accepts(b"<tool_call><function=db__lookup><parameter=q>bad</parameter></function></tool_call>"),
        "canonical namespaced strict tool with invalid arg must be rejected"
    );
    assert!(
        !accepts(b"<tool_call><function=lookup><parameter=q>ok</parameter></function></tool_call>"),
        "ToolChoice::Auto must exclude unambiguous bare alias of strict namespaced tool even with valid arg"
    );
    assert!(
        !accepts(b"<tool_call><function=lookup><parameter=q>bad</parameter></function></tool_call>"),
        "ToolChoice::Auto must exclude unambiguous bare alias of strict namespaced tool from qwen_other_name"
    );
    assert!(
        accepts(b"<tool_call><function=other><parameter=q>any</parameter></function></tool_call>"),
        "unrelated undeclared tool must remain accepted under ToolChoice::Auto"
    );
}
