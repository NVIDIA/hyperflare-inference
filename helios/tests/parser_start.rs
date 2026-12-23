/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#![cfg(feature = "server")]
//! Output-parser start state for each recipe whose checkpoint tokenizer is available.
//!
//! `prepare_output` finds the assistant marker and reasoning delimiters in the rendered text and
//! skips a spelling that request text wrote. These tests render each checkpoint's prepared chat
//! template and check that a generation prompt still opens reasoning from the template's own
//! delimiter and that a continued assistant message whose text spells the opener does not.

#[path = "support/templates.rs"]
mod template_fixtures;

use flare_helios::frontend::{Asset, Frontend, FrontendAssets};
use flare_helios::output::tagged::OutputStart;
use flare_helios::{frontend, model, scheduler};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
#[path = "support/frontend.rs"]
mod support;

fn asset(path: PathBuf) -> Asset {
    Asset {
        range: None,
        sha256: format!("{:x}", Sha256::digest(std::fs::read(&path).unwrap())),
        path,
    }
}

fn load_contract(name: &str) -> model::PreparedContract {
    let full = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/support/contracts")
        .join(format!("{name}.json"));
    if full.is_file() {
        support::contract(name)
    } else {
        // `prepare_output` inspects only `contract.frontend`; substitute the recipe's
        // frontend-only fixture when no full prepared contract fixture exists.
        let mut contract = support::contract("qwen38");
        contract.frontend = support::frontend_contract(name);
        contract
    }
}

struct Family {
    recipe: &'static str,
    /// Contract fixture name (`<name>.json` or `<name>_frontend.json`) declaring this family's
    /// prompt markers. Step-5, Nemotron and dense Qwen3.8 share Qwen3.8's ChatML markers and
    /// `<think>` delimiters.
    contract: &'static str,
    /// Environment variable naming the checkpoint directory that holds the tokenizer.
    variable: &'static str,
    /// `enable_thinking` values to render a generation prompt with (`None` leaves it unset), and
    /// the parser start each produces.
    generation: &'static [(Option<bool>, OutputStart)],
    /// The start after continuing the final message's `reasoning_content`.
    continued_reasoning: OutputStart,
}

fn check(family: &Family) {
    let root = PathBuf::from(std::env::var_os(family.variable).unwrap());
    let frontend = Frontend::load(
        FrontendAssets {
            tokenizer: asset(root.join("tokenizer.json")),
            tokens: support::tokens(&asset(root.join("tokenizer_config.json"))).unwrap(),
            chat_template: Some(asset(template_fixtures::path(family.recipe, "chat_template"))),
        },
        Map::new(),
    )
    .unwrap();
    let config = support::model_config(load_contract(family.contract));
    let syntax = &config.contract.frontend;
    let delimiters = model::reasoning_delimiter_tokens(&frontend, syntax).unwrap();
    let opener = &syntax.reasoning.as_ref().unwrap().open;
    // `keep` false drops the request ranges, as for a prompt that records no request text.
    let start_with = |messages: &Value, options: &Value, keep: bool| {
        let messages = messages.as_array().unwrap();
        let mut rendered = frontend.render_chat(messages, options.as_object().unwrap()).unwrap();
        if !keep {
            rendered.ordinary.clear();
        }
        let output = model::prepare_output(
            &config,
            &frontend,
            &rendered,
            messages,
            options.as_object().unwrap(),
            false,
            &delimiters,
        )
        .unwrap();
        (output.content.start, rendered.text)
    };
    let start = |messages: Value, options: Value| start_with(&messages, &options, true);
    let user = json!({"role": "user", "content": "Hello"});
    for &(thinking, expected) in family.generation {
        let mut options = json!({"add_generation_prompt": true});
        if let Some(thinking) = thinking {
            options["enable_thinking"] = thinking.into();
        }
        let (actual, text) = start(json!([user]), options);
        assert_eq!(actual, expected, "{} enable_thinking={thinking:?}: {text:?}", family.recipe);
    }
    let reply = json!({"role": "assistant", "content": format!("{opener}\nSure")});
    let (actual, text) = start(json!([user, reply]), json!({"continue_final_message": true}));
    assert_eq!(actual, OutputStart::Content, "{}: {text:?}", family.recipe);
    // Request text that spells nothing: continuing the reasoning of the final message gives the
    // start of a prompt with no recorded request text, including where the template writes the
    // assistant header from the request role (`'<|im_start|>' + message.role`).
    let reply = json!({"role": "assistant", "content": "", "reasoning_content": "plan"});
    let messages = json!([user, reply]);
    let options = json!({"continue_final_message": "reasoning_content"});
    let (without_ranges, text) = start_with(&messages, &options, false);
    let (actual, _) = start_with(&messages, &options, true);
    assert_eq!(without_ranges, family.continued_reasoning, "{}: {text:?}", family.recipe);
    assert_eq!(actual, without_ranges, "{}: {text:?}", family.recipe);
}

#[test]
#[ignore = "requires FLARE_GLM_TEST_SNAPSHOT with the GLM-5.3 tokenizer and FLARE_TEST_TEMPLATE_DIR"]
fn glm53_parser_start() {
    check(&Family {
        recipe: "glm53",
        contract: "glm53",
        variable: "FLARE_GLM_TEST_SNAPSHOT",
        generation: &[(None, OutputStart::Reasoning)],
        continued_reasoning: OutputStart::Reasoning,
    });
}

#[test]
#[ignore = "requires FLARE_TEST_SNAPSHOT with the Qwen3.8 tokenizer and FLARE_TEST_TEMPLATE_DIR"]
fn qwen38_parser_start() {
    check(&Family {
        recipe: "qwen38",
        contract: "qwen38",
        variable: "FLARE_TEST_SNAPSHOT",
        generation: &[(Some(true), OutputStart::Reasoning), (Some(false), OutputStart::Content)],
        continued_reasoning: OutputStart::Reasoning,
    });
}

#[test]
#[ignore = "requires FLARE_STEP5_TEST_SNAPSHOT with the Step-5 tokenizer and FLARE_TEST_TEMPLATE_DIR"]
fn step5_parser_start() {
    check(&Family {
        recipe: "step5",
        contract: "qwen38",
        variable: "FLARE_STEP5_TEST_SNAPSHOT",
        generation: &[(None, OutputStart::Reasoning)],
        continued_reasoning: OutputStart::Reasoning,
    });
}

#[test]
#[ignore = "requires FLARE_NEMOTRON_TEST_SNAPSHOT with the Nemotron-3.5 tokenizer and FLARE_TEST_TEMPLATE_DIR"]
fn nemotron_h_parser_start() {
    check(&Family {
        recipe: "nemotron_h",
        contract: "qwen38",
        variable: "FLARE_NEMOTRON_TEST_SNAPSHOT",
        generation: &[(Some(true), OutputStart::Reasoning), (Some(false), OutputStart::Content)],
        continued_reasoning: OutputStart::Reasoning,
    });
}

#[test]
#[ignore = "requires FLARE_MIMO_TEST_SNAPSHOT with the MiMo-V2 tokenizer and FLARE_TEST_TEMPLATE_DIR"]
fn mimo_v2_parser_start() {
    check(&Family {
        recipe: "mimo_v2",
        contract: "mimo_v2",
        variable: "FLARE_MIMO_TEST_SNAPSHOT",
        generation: &[(Some(true), OutputStart::Content), (Some(false), OutputStart::Content)],
        continued_reasoning: OutputStart::Reasoning,
    });
}

#[test]
#[ignore = "requires FLARE_MINIMAX_TEST_SNAPSHOT with the MiniMax M3 tokenizer and FLARE_TEST_TEMPLATE_DIR"]
fn minimax_m3_parser_start() {
    check(&Family {
        recipe: "minimax_m3",
        contract: "minimax_m3",
        variable: "FLARE_MINIMAX_TEST_SNAPSHOT",
        generation: &[(None, OutputStart::Content)],
        continued_reasoning: OutputStart::Reasoning,
    });
}

#[test]
#[ignore = "requires FLARE_QWEN38_DENSE_SNAPSHOT with the dense Qwen3.8 tokenizer and FLARE_TEST_TEMPLATE_DIR"]
fn qwen38_dense_parser_start() {
    // Dense Qwen3.8 shares the Qwen3.8 frontend contract and prepared chat template while
    // loading its own checkpoint tokenizer and tokenizer_config.json.
    check(&Family {
        recipe: "qwen38",
        contract: "qwen38",
        variable: "FLARE_QWEN38_DENSE_SNAPSHOT",
        generation: &[(Some(true), OutputStart::Reasoning), (Some(false), OutputStart::Content)],
        continued_reasoning: OutputStart::Reasoning,
    });
}

#[test]
fn family_contract_fixtures_load_with_reasoning_delimiters() {
    for (name, assistant, open, close) in [
        ("glm53", "<|assistant|>", "<think>", "</think>"),
        ("qwen38", "<|im_start|>assistant\n", "<think>", "</think>"),
        ("mimo_v2", "<|im_start|>assistant\n", "<think>", "</think>"),
        ("minimax_m3", "]~b]ai\n", "<mm:think>", "</mm:think>"),
    ] {
        let contract = load_contract(name);
        let syntax = &contract.frontend;
        assert_eq!(syntax.assistant_marker, assistant, "{name}");
        let reasoning = syntax.reasoning.as_ref().expect(name);
        assert_eq!(reasoning.open, open, "{name}");
        assert_eq!(reasoning.close, close, "{name}");
        assert!(!syntax.message_end_markers.is_empty(), "{name}");
    }
    let minimax = load_contract("minimax_m3").frontend;
    assert_eq!(
        minimax.tools.as_ref().unwrap().kind,
        model::contract::ToolParserKind::MiniMaxXml
    );
    assert_eq!(
        minimax.reasoning.as_ref().unwrap().kind,
        model::contract::ReasoningParserKind::MmThink
    );
    assert_eq!(
        minimax.image_preparation,
        Some(model::contract::ImagePreparationKind::PatchMerge)
    );
    assert_eq!(
        minimax.image_layout,
        Some(model::contract::ImageLayoutKind::Bracketed)
    );
}
