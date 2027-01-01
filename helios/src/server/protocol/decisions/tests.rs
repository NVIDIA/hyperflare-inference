/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

fn body(question: Value) -> Value {
    json!({"model":"local","state":{"message":"Charged twice"},"questions":{"q":question}})
}

#[test]
fn systemone_wire_fixtures_preserve_structured_values_and_false_true_order() {
    let input = body(
        json!({"type":"choice","instructions":{"ask":["which?",true]},
        "criteria":{"billing":null,"support":["Other help",{"x":1}]}}),
    );
    let (decoded, questions) = parse_systemone(input).unwrap();
    assert_eq!(decoded.questions.len(), 1);
    assert_eq!(
        questions[0].instructions,
        PromptContent::Json(json!({"ask":["which?",true]}))
    );
    let QuestionKind::Options(options) = &questions[0].kind else {
        panic!("expected options");
    };
    assert_eq!(
        options[0],
        json!({"value":"billing","description":null})
    );
    let (_, questions) = parse_systemone(body(json!({"type":"noul","criteria":{
        "true":{"meaning":"yes"},"false":["no"]}})))
    .unwrap();
    let QuestionKind::Options(options) = &questions[0].kind else {
        panic!("expected options");
    };
    assert_eq!(
        options.as_slice(),
        [
            json!({"value":false,"description":["no"]}),
            json!({"value":true,"description":{"meaning":"yes"}})
        ]
    );
}

#[test]
fn systemone_schema_rejections_have_jev_details() {
    for question in [
        json!(null),
        json!({"type":"unknown"}),
        json!({"type":"box","criteria":["x"]}),
        json!({"type":"choice"}),
        json!({"type":"choice","criteria":{}}),
        json!({"type":"score","criteria":[null]}),
        json!({"type":"noul","instructions":true}),
        json!({"type":"noul","criteria":{"true":null}}),
        json!({"type":"choice","criteria":{"x":42}}),
        json!({"type":"score","criteria":[true]}),
    ] {
        let (status, error) = parse_systemone(body(question)).unwrap_err();
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(error["detail"][0]["loc"], json!(["body", "questions", "q"]));
        assert!(error["detail"][0]["msg"].is_string());
    }
    for key in ["model", "state", "questions"] {
        let mut value = body(json!({"type":"noul"}));
        value.as_object_mut().unwrap().remove(key);
        assert!(parse_systemone(value).is_err());
    }
    for state in [Value::Null, json!(1), json!(false)] {
        let mut value = body(json!({"type":"noul"}));
        value["state"] = state;
        assert!(parse_systemone(value).is_err());
    }
}

#[test]
fn systemone_bounds_include_singletons_and_reject_excess_before_scoring() {
    for count in [1, 10, 128] {
        let criteria: Map<_, _> = (0..count).map(|i| (i.to_string(), Value::Null)).collect();
        assert!(parse_systemone(body(json!({"type":"choice","criteria":criteria}))).is_ok());
    }
    for count in [0, 129] {
        let criteria: Map<_, _> = (0..count).map(|i| (i.to_string(), Value::Null)).collect();
        assert!(parse_systemone(body(json!({"type":"choice","criteria":criteria}))).is_err());
    }
    for count in [0, 1, 10, 11] {
        let result = parse_systemone(body(
            json!({"type":"score","criteria":vec![json!("level");count]}),
        ));
        assert_eq!(result.is_ok(), (1..=10).contains(&count));
    }
    for count in [0, 1, 64, 65] {
        let questions: Map<_, _> = (0..count)
            .map(|i| (i.to_string(), json!({"type":"noul"})))
            .collect();
        assert_eq!(
            parse_systemone(json!({"model":"local","state":"x","questions":questions})).is_ok(),
            (1..=64).contains(&count)
        );
    }
}

#[test]
fn label_softmax_uses_raw_id_keyed_reads_and_preserves_mass() {
    let value = crate::execution::TokenLogprobs {
        token: 99,
        logprob: -0.1,
        top: vec![(7, -1001.0), (9, -1000.0), (99, -0.1)],
    };
    let (p, mass) = probabilities(&[9, 7], &value).unwrap();
    assert!((p[0] - 1.0 / (1.0 + (-1.0f64).exp())).abs() < 1e-15);
    assert_eq!(mass, 0.0);
    let value = crate::execution::TokenLogprobs {
        token: 9,
        logprob: -1.0,
        top: vec![(9, -1.0), (7, -2.0)],
    };
    let (p, mass) = probabilities(&[7, 9], &value).unwrap();
    assert!((mass - ((-1.0f64).exp() + (-2.0f64).exp())).abs() < 1e-15);
    assert!(p[1] > p[0]);
    for invalid in [
        vec![],
        vec![(7, f32::NAN)],
        vec![(7, f32::INFINITY)],
        vec![(7, 0.1)],
        vec![(7, -1.0), (7, -2.0)],
    ] {
        let value = crate::execution::TokenLogprobs {
            top: invalid,
            ..value.clone()
        };
        assert!(probabilities(&[7], &value).is_err());
    }
}

#[test]
fn jev_confidence_uses_first_mode_and_ordered_level_distance() {
    let choice = json!({"type":"choice","criteria":{"first":null,"second":null,"third":null}});
    let result = systemone_answer(&choice, &[0.6, 0.3, 0.1]);
    assert_eq!(result["choice"], "first");
    assert!((result["confidence"].as_f64().unwrap() - 0.4).abs() < 1e-15);
    assert_eq!(
        systemone_answer(&choice, &[1.0 / 3.0; 3])["choice"],
        "first"
    );
    let score = json!({"type":"score","criteria":["low",{"level":"mid"},["high"]]});
    let result = systemone_answer(&score, &[0.0, 0.5, 0.5]);
    assert_eq!(result["score"], 1.5);
    assert_eq!(result["confidence"], 0.25);
    assert_eq!(result["legend"]["1"], json!({"level":"mid"}));
    assert_eq!(
        systemone_answer(&score, &[0.5, 0.0, 0.5])["confidence"],
        0.0
    );
    for question in [
        json!({"type":"choice","criteria":{"only":null}}),
        json!({"type":"score","criteria":["only"]}),
    ] {
        assert_eq!(systemone_answer(&question, &[1.0])["confidence"], 1.0);
    }
    assert_eq!(
        systemone_answer(&json!({"type":"noul"}), &[0.25, 0.75]),
        json!({"type":"noul","noul":0.75})
    );
}

#[test]
fn structured_content_is_deterministic_and_never_substitutes_keys() {
    let assets = json!({"abc":"data:image/png;base64,AA==","abcdef":"data:image/png;base64,BB=="})
        .as_object()
        .unwrap()
        .clone();
    let mut used = HashSet::new();
    let mut parts = Vec::new();
    content(
        &mut parts,
        &json!({"abc":"abcdef","z":["xabcdefabc",true]}),
        &assets,
        &mut used,
        &mut 4096,
    )
    .unwrap();
    assert_eq!(parts[0]["text"], "{\"abc\":");
    assert_eq!(parts[1]["image_url"]["url"], assets["abcdef"]);
    let images: Vec<_> = parts
        .iter()
        .filter_map(|part| part.get("image_url"))
        .collect();
    assert_eq!(images.len(), 3);
    assert_eq!(images[1]["url"], assets["abc"]);
    assert_eq!(used.len(), 2);
    let mut plain = Vec::new();
    content(
        &mut plain,
        &json!({"z":1,"a":"x\ny"}),
        &Map::new(),
        &mut HashSet::new(),
        &mut 4096,
    )
    .unwrap();
    assert_eq!(plain[0]["text"], "{\"a\":\"x\\ny\",\"z\":1}");
}

#[test]
fn prompts_share_complete_state_messages_and_keep_option_names_literal() {
    let assets = json!({"photo":"data:image/png;base64,AA=="})
        .as_object()
        .unwrap()
        .clone();
    let mut used = HashSet::new();
    let one = Question {
        instructions: PromptContent::Json(json!("first")),
        kind: QuestionKind::Options(vec![json!({"value":"photo","description":null})]),
    };
    let two = Question {
        instructions: PromptContent::Json(json!({"second":["q"]})),
        kind: QuestionKind::Options(vec![json!({"value":"x","description":"y"})]),
    };
    let a = messages(
        &PromptContent::Json(json!({"z":1})),
        &one,
        &["A".into()],
        &assets,
        &mut used,
        4096,
    )
    .unwrap();
    let b = messages(
        &PromptContent::Json(json!({"z":1})),
        &two,
        &["A".into()],
        &assets,
        &mut used,
        4096,
    )
    .unwrap();
    assert_eq!(&a[..3], &b[..3]);
    assert_eq!(a.len(), 4);
    assert_eq!(a[3]["role"], "user");
    assert!(
        a[3]["content"][0]["text"]
            .as_str()
            .unwrap()
            .ends_with("Answer:")
    );
    assert!(used.is_empty());
    assert!(
        a[3]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("\"value\":\"photo\"")
    );
}

#[test]
fn assets_require_opt_in_unique_parts_valid_formats_and_complete_consumption() {
    let png = base64::engine::general_purpose::STANDARD.encode(b"\x89PNG\r\n\x1a\n");
    let assets = json!({"ref":{"type":"image","format":"png","data_base64":png}})
        .as_object()
        .unwrap()
        .clone();
    assert!(image_assets(&assets, Map::new(), false, 1024).is_err());
    assert!(image_assets(&assets, Map::new(), true, 4).is_err());
    assert_eq!(
        image_assets(&assets, Map::new(), true, 1024).unwrap()["ref"],
        json!(format!("data:image/png;base64,{png}"))
    );
    let mut multipart = assets.clone();
    multipart["ref"]["part"] = "file".into();
    multipart["ref"]["data_base64"] = "ignored".into();
    let parts = json!({"file":png}).as_object().unwrap().clone();
    assert!(image_assets(&multipart, parts.clone(), true, 1024).is_ok());
    multipart.insert("other".into(), multipart["ref"].clone());
    assert!(image_assets(&multipart, parts, true, 1024).is_err());
    assert!(
        image_assets(
            &Map::new(),
            json!({"unused":png}).as_object().unwrap().clone(),
            true,
            1024
        )
        .is_err()
    );
}

#[tokio::test]
async fn multipart_requires_json_first_unique_image_parts_and_valid_framing() {
    let permit = Arc::new(
        Arc::new(tokio::sync::Semaphore::new(1))
            .acquire_owned()
            .await
            .unwrap(),
    );
    let payload = "--test\r\nContent-Disposition: form-data; name=\"request\"\r\nContent-Type: application/json\r\n\r\n{\"state\":\"x\"}\r\n--test\r\nContent-Disposition: form-data; name=\"image\"; filename=\"x.png\"\r\nContent-Type: image/png\r\n\r\nraw\r\n--test--\r\n";
    let request = |payload: String| {
        Request::builder()
            .header("content-type", "multipart/form-data; boundary=test")
            .body(axum::body::Body::from(payload))
            .unwrap()
    };
    let (body, parts) = read_body(4096, request(payload.into()), permit.clone())
        .await
        .unwrap();
    assert_eq!(body["state"], "x");
    assert_eq!(parts["image"], "cmF3");
    for invalid in [
        payload.replace("name=\"request\"", "name=\"other\""),
        payload.replace("name=\"image\"", "name=\"request\""),
        payload.replace("image/png", "image/webp"),
        payload.replace("--test--", "--wrong--"),
    ] {
        assert!(
            read_body(4096, request(invalid), permit.clone())
                .await
                .is_err()
        );
    }
    assert_eq!(
        read_body(8, request(payload.into()), permit.clone())
            .await
            .unwrap_err()
            .status(),
        StatusCode::PAYLOAD_TOO_LARGE
    );
}

#[tokio::test]
async fn compressed_multipart_is_rejected_with_a_clear_error() {
    let permit = Arc::new(
        Arc::new(tokio::sync::Semaphore::new(1))
            .acquire_owned()
            .await
            .unwrap(),
    );
    for encoding in ["gzip", "deflate", "br", "zstd", "unknown"] {
        let request = Request::builder()
            .header("content-type", "multipart/form-data; boundary=test")
            .header("content-encoding", encoding)
            .body(axum::body::Body::from("compressed body"))
            .unwrap();
        let response = read_body(4096, request, permit.clone()).await.unwrap_err();
        assert_eq!(response.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
        let bytes = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            body["error"]["message"],
            "multipart requests require identity Content-Encoding"
        );
    }
}

#[test]
fn contextual_labels_reject_prefix_retokenization_multi_token_and_special_ids() {
    use crate::frontend::{Asset, Frontend, FrontendAssets};
    use sha2::{Digest, Sha256};
    let root = std::env::temp_dir().join(format!("flare-decision-labels-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .map(|c| c.to_string())
        .collect();
    alphabet.sort_unstable();
    alphabet.extend(["ĠA".into(), "ĠB".into()]);
    let vocab: tokenizers::models::bpe::Vocab = alphabet
        .into_iter()
        .enumerate()
        .map(|(id, text)| (text, id as u32))
        .collect();
    let model = tokenizers::models::bpe::BPE::builder()
        .vocab_and_merges(
            vocab,
            vec![("Ġ".into(), "A".into()), ("Ġ".into(), "B".into())],
        )
        .build()
        .unwrap();
    let mut tokenizer = tokenizers::Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(
        tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, true, false),
    ));
    tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
    tokenizer
        .add_special_tokens(
            [
                "SPECIAL",
                "<｜begin▁of▁sentence｜>",
                "<｜end▁of▁sentence｜>",
                "<｜System｜>",
                "<｜User｜>",
                "<｜Assistant｜>",
                "<think>",
                "</think>",
            ]
            .map(|text| tokenizers::AddedToken::from(text, true)),
        )
        .unwrap();
    tokenizer
        .add_special_tokens([
            tokenizers::AddedToken::from("<strip>", true).rstrip(true),
            tokenizers::AddedToken::from("<word>", true).single_word(true),
        ])
        .unwrap();
    let bytes = tokenizer.to_string(false).unwrap().into_bytes();
    let path = root.join("tokenizer.json");
    std::fs::write(&path, &bytes).unwrap();
    let template = b"{% mark %}{% for message in messages %}{{ message.role }}:{{ message.content }}{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}";
    let template_path = root.join("template.jinja");
    std::fs::write(&template_path, template).unwrap();
    // The vocabulary also has the space-prefixed `ĠA`; a reply that starts with "A" begins with `A`.
    let label = tokenizer.token_to_id("A").unwrap();
    let vocabulary = tokenizer.get_vocab_size(true);
    for encoder in [
        crate::frontend::PromptEncoder::Jinja,
        crate::frontend::PromptEncoder::DeepseekV4,
        crate::frontend::PromptEncoder::DeepseekV41,
    ] {
        let settings = serde_json::from_value(json!({"tokenizer":{},"eos_token_ids":[],
            "prompt_encoder":i32::from(encoder)}))
        .unwrap();
        let frontend = Frontend::load_with_settings(
            FrontendAssets {
                tokenizer: Asset {
                    path: path.clone(),
                    range: None,
                    sha256: format!("{:x}", Sha256::digest(&bytes)),
                },
                tokens: Default::default(),
                chat_template: (encoder == crate::frontend::PromptEncoder::Jinja).then(|| Asset {
                    path: template_path.clone(),
                    range: None,
                    sha256: format!("{:x}", Sha256::digest(template)),
                }),
            },
            json!({"enable_thinking":true}).as_object().unwrap().clone(),
            &settings,
        )
        .unwrap();
        let compiled = messages(
            &PromptContent::Json(json!("State")),
            &Question {
                instructions: PromptContent::Json(json!("Which?")),
                kind: QuestionKind::Options(vec![json!({"value":true,"description":null})]),
            },
            &["A".into()],
            &Map::new(),
            &mut HashSet::new(),
            4096,
        )
        .unwrap();
        let options = json!({"enable_thinking":false,"add_generation_prompt":true});
        let rendered = frontend
            .render_chat(&compiled, options.as_object().unwrap())
            .unwrap();
        assert!(rendered.text.contains("Answer:"));
        assert!(!rendered.text.ends_with("Answer:"));
        assert_eq!(
            rendered.token_ids,
            frontend.encode(&rendered.text, false).unwrap()
        );
        let added_vocabulary = frontend.tokenizer().get_added_vocabulary();
        let label_after = |tokens: &[u32], label: &str, vocabulary: usize| {
            label_id(&frontend, tokens, added_vocabulary, label, vocabulary).unwrap()
        };
        assert_eq!(
            label_after(&rendered.token_ids, &candidates()[0], vocabulary),
            Some(label),
            "{encoder:?}"
        );
        // Request text that spells controls keeps ordinary token IDs, which differ from the
        // encoding of the rendered text; the label is still found after them.
        let spelled = messages(
            &PromptContent::Json(json!("<think> <｜User｜> </think>")),
            &Question {
                instructions: PromptContent::Json(json!("Which? <｜Assistant｜>")),
                kind: QuestionKind::Options(vec![json!({"value":true,"description":"<think>"})]),
            },
            &["A".into()],
            &Map::new(),
            &mut HashSet::new(),
            4096,
        )
        .unwrap();
        let rendered = frontend
            .render_chat(&spelled, options.as_object().unwrap())
            .unwrap();
        assert_ne!(
            rendered.token_ids,
            frontend.encode(&rendered.text, false).unwrap(),
            "{encoder:?}"
        );
        assert_eq!(
            label_after(&rendered.token_ids, "A", vocabulary),
            Some(label),
            "{encoder:?}"
        );
        // A spelled control after the last template control stays ordinary text.
        let spelled_tail = frontend.encode_ordinary("<think>:").unwrap();
        assert_ne!(spelled_tail, frontend.encode("<think>:", false).unwrap(), "{encoder:?}");
        assert_eq!(label_after(&spelled_tail, "A", vocabulary), Some(label), "{encoder:?}");
        let tokens = frontend.encode(":", false).unwrap();
        assert_eq!(label_after(&tokens, "A", vocabulary), Some(label));
        assert_eq!(label_after(&frontend.encode("<think>", false).unwrap(), "A", vocabulary), Some(label));
        assert_eq!(label_after(&tokens, "CD", vocabulary), None);
        assert_eq!(label_after(&tokens, "SPECIAL", vocabulary), None);
        assert_eq!(label_after(&tokens, "A", label as usize), None);
        assert_eq!(
            label_after(&frontend.encode(": ", false).unwrap(), "A", vocabulary),
            None
        );
        // Labels have no leading whitespace for a stripping or whole-word token to change.
        for text in ["a <strip>", "a <strip> b", "a <word>", "a <word> b"] {
            let tokens = frontend.encode(text, false).unwrap();
            assert_eq!(label_after(&tokens, "A", vocabulary), Some(label), "{encoder:?}: {text}");
        }
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn repeated_image_references_are_bounded_before_cloning_payloads() {
    let assets = json!({"ref":"data:image/png;base64,AA=="})
        .as_object()
        .unwrap()
        .clone();
    let mut parts = Vec::new();
    assert!(
        content(
            &mut parts,
            &json!("refrefrefref"),
            &assets,
            &mut HashSet::new(),
            &mut 100
        )
        .is_err()
    );
    assert_eq!(
        parts
            .iter()
            .filter(|part| part["type"] == "image_url")
            .count(),
        1
    );
}

#[tokio::test]
async fn compressed_json_preserves_body_limits_and_releases_frontend_permits() {
    use std::io::Write;

    let slots = Arc::new(tokio::sync::Semaphore::new(1));
    for limit in [4096, 128] {
        let permit = Arc::new(slots.clone().acquire_owned().await.unwrap());
        let body = json!({"state":"x".repeat(1024)});
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(body.to_string().as_bytes()).unwrap();
        let request = Request::builder()
            .header("content-encoding", "gzip")
            .body(axum::body::Body::from(encoder.finish().unwrap()))
            .unwrap();
        let result = read_body(limit, request, permit.clone()).await;
        if limit == 4096 {
            let (decoded, parts) = result.unwrap();
            assert_eq!(decoded, body);
            assert!(parts.is_empty());
        } else {
            assert_eq!(result.unwrap_err().status(), StatusCode::PAYLOAD_TOO_LARGE);
        }
        assert_eq!(slots.available_permits(), 0);
        drop(permit);
        assert_eq!(slots.available_permits(), 1);
    }
}

fn decisions_body(question: Value) -> Value {
    json!({"model":"local","input":"Charged twice","questions":[question]})
}

#[test]
fn decisions_normalization_preserves_typed_values_names_and_message_joining() {
    let input = json!({"model":"local","input":[
        {"role":"user","content":[{"type":"input_text","text":"one"},{"type":"input_text","text":"two"}]},
        {"role":"user","type":"message","content":"three"}],"questions":[
        {"type":"predicate","name":"same","instructions":"refund?"},
        {"type":"choice","name":"same","instructions":"which?","choices":[{"value":false},{"value":"false"}]},
        {"type":"score","instructions":"urgency?","levels":[{"label":"Routine"},{"label":"Urgent","description":"Today"}]}],
        "safety_identifier":null});
    let original_questions = input["questions"].clone();
    let (state, questions) = adapter::parse(input).unwrap();
    assert_eq!(state, PromptContent::Json(json!("one\ntwo\n\nthree")));
    let QuestionKind::Options(choice_options) = &questions[1].kind else {
        panic!("expected choice options");
    };
    assert_eq!(choice_options[0]["value"], false);
    assert_eq!(choice_options[1]["value"], "false");
    let QuestionKind::Options(score_options) = &questions[2].kind else {
        panic!("expected score options");
    };
    assert_eq!(
        score_options[1]["description"],
        json!({"label":"Urgent","description":"Today"})
    );
    let answer = adapter::answer(&original_questions[1], &[0.75, 0.25], 0.4);
    assert_eq!(answer["choice"], false);
    assert_eq!(answer["name"], "same");
    assert_eq!(answer["probabilities"][1]["value"], "false");
}

#[test]
fn decisions_reject_unknown_fields_at_every_wire_level() {
    let valid = decisions_body(json!({"type":"predicate","instructions":"refund?"}));
    let mut invalid = Vec::new();
    for key in ["extra", "assets", "stream"] {
        let mut body = valid.clone();
        body[key] = json!({});
        invalid.push(body);
    }
    let mut body = valid.clone();
    body["questions"][0]["extra"] = json!({});
    invalid.push(body);
    invalid.push(decisions_body(json!({"type":"choice","instructions":"x","choices":[{"value":true,"extra":0},{"value":false}]})));
    invalid.push(decisions_body(json!({"type":"score","instructions":"x","levels":[{"label":"low","extra":0},{"label":"high"}]})));
    let mut body = valid.clone();
    body["input"] = json!([{"role":"user","content":"x","extra":0}]);
    invalid.push(body);
    let mut body = valid;
    body["input"] = json!([{"role":"user","content":[{"type":"input_text","text":"x","extra":0}]}]);
    invalid.push(body);
    for body in invalid {
        let parsed = adapter::parse(body);
        assert!(parsed.is_err());
    }
}

#[test]
fn decisions_reject_invalid_images_other_roles_null_names_and_invalid_types() {
    let png = "data:image/png;base64,AA==";
    for input in [
        Value::Null,
        json!(true),
        json!(1),
        json!([{"role":"assistant","content":"x"}]),
        json!([{"role":"user","type":null,"content":"x"}]),
        json!([{"role":"user","content":[{"type":"input_image","image_url":"x"}]}]),
        json!([{"role":"user","content":[{"type":"input_image","image_url":"https://example.com/a.png"}]}]),
        json!([{"role":"user","content":[{"type":"input_image","image_url":"http://example.com/a.png"}]}]),
        json!([{"role":"user","content":[{"type":"input_image","image_url":png,"detail":"low"}]}]),
        json!([{"role":"user","content":[{"type":"input_image","image_url":png,"detail":"high"}]}]),
        json!([{"role":"user","content":[{"type":"input_image","image_url":png,"file_id":"file-1"}]}]),
        json!([{"role":"user","content":[{"type":"input_image","image_url":"data:video/mp4;base64,AA=="}]}]),
        json!([{"role":"user","content":{"text":"x"}}]),
    ] {
        let mut body = decisions_body(json!({"type":"predicate","instructions":"x"}));
        body["input"] = input;
        assert!(adapter::parse(body).is_err());
    }
    for question in [
        json!({"type":"predicate","name":null,"instructions":"x"}),
        json!({"type":"predicate","name":false,"instructions":"x"}),
        json!({"type":"predicate"}),
        json!({"type":"predicate","instructions":[]}),
        json!({"type":"predicate","instructions":null}),
        json!({"type":"predicate","instructions":[{"type":"input_image","image_url":"https://example.com/b.png"}]}),
        json!({"type":"predicate","instructions":[{"type":"input_image","image_url":png,"detail":"original"}]}),
        json!({"type":"noul","instructions":"x"}),
        json!({"type":"choice","instructions":"x","choices":[{"value":true},{"value":true}]}),
        json!({"type":"choice","instructions":"x","choices":[{"value":1},{"value":false}]}),
        json!({"type":"score","instructions":"x","levels":[{"label":1},{"label":"high"}]}),
    ] {
        assert!(adapter::parse(decisions_body(question)).is_err());
    }
}

#[test]
fn decisions_accept_data_url_images_in_input_and_question_instructions() {
    let ref_img = "data:image/png;base64,AA==";
    let cand_one = "data:image/jpeg;base64,BB==";
    let cand_two = "data:image/webp;base64,CC==";
    let body = json!({
        "model": "local",
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Reference photo:"},
                    {"type": "input_image", "image_url": ref_img, "detail": "auto"}
                ]
            },
            {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": "data:image/gif;base64,DD==", "detail": null}
                ]
            }
        ],
        "questions": [
            {
                "type": "predicate",
                "name": "match_one",
                "instructions": [
                    {"type": "input_text", "text": "Same product?"},
                    {"type": "input_image", "image_url": cand_one}
                ]
            },
            {
                "type": "choice",
                "name": "match_two",
                "instructions": [
                    {"type": "input_text", "text": "Compare candidate:"},
                    {"type": "input_image", "image_url": cand_two, "detail": "auto"}
                ],
                "choices": [{"value": "same"}, {"value": "different"}]
            }
        ]
    });
    let (state, questions) = adapter::parse(body).unwrap();
    assert!(state.has_images());
    assert!(questions[0].instructions.has_images());
    assert!(questions[1].instructions.has_images());

    let labels = ["A".to_owned(), "B".to_owned()];
    let a = messages(&state, &questions[0], &labels, &Map::new(), &mut HashSet::new(), 4096).unwrap();
    let b = messages(&state, &questions[1], &labels, &Map::new(), &mut HashSet::new(), 4096).unwrap();
    assert_eq!(&a[..3], &b[..3]);

    let state_images: Vec<_> = a[1]["content"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|part| part["type"] == "image_url")
        .map(|part| part["image_url"]["url"].as_str().unwrap())
        .collect();
    assert_eq!(state_images, [ref_img, "data:image/gif;base64,DD=="]);

    let q1_images: Vec<_> = a[3]["content"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|part| part["type"] == "image_url")
        .map(|part| part["image_url"]["url"].as_str().unwrap())
        .collect();
    assert_eq!(q1_images, [cand_one]);

    let q2_images: Vec<_> = b[3]["content"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|part| part["type"] == "image_url")
        .map(|part| part["image_url"]["url"].as_str().unwrap())
        .collect();
    assert_eq!(q2_images, [cand_two]);

    assert!(
        messages(&state, &questions[0], &labels, &Map::new(), &mut HashSet::new(), 80).is_err()
    );
}

#[test]
fn box_questions_share_state_prefix_validate_images_and_parse_normalized_edges() {
    use sha2::Digest;

    let png = "data:image/png;base64,AA==";
    let (_, sy_questions) = parse_systemone(json!({
        "model": "local",
        "state": {"photo": "img1"},
        "assets": {"img1": {"type": "image", "format": "png", "data_base64": "AA=="}},
        "questions": {
            "present": {"type": "noul", "instructions": "is there a mug?"},
            "mug": {"type": "box", "instructions": "the coffee mug in `photo`"}
        }
    }))
    .unwrap();
    assert!(sy_questions.iter().any(|q| matches!(q.kind, QuestionKind::Options(_))));
    assert!(sy_questions.iter().any(|q| matches!(q.kind, QuestionKind::Box)));

    assert!(
        adapter::parse(decisions_body(json!({"type": "box", "instructions": "mug"}))).is_err()
    );

    let (dec_state, dec_questions) = adapter::parse(json!({
        "model": "local",
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Kitchen photo"},
                {"type": "input_image", "image_url": png}
            ]
        }],
        "questions": [
            {"type": "predicate", "name": "has_mug", "instructions": "Is there a mug?"},
            {"type": "box", "name": "mug_box", "instructions": "Locate the mug"}
        ]
    }))
    .unwrap();
    assert!(matches!(dec_questions[1].kind, QuestionKind::Box));

    let pred_msgs = messages(
        &dec_state,
        &dec_questions[0],
        &["A".into(), "B".into()],
        &Map::new(),
        &mut HashSet::new(),
        4096,
    )
    .unwrap();
    let box_msgs = messages(
        &dec_state,
        &dec_questions[1],
        &[],
        &Map::new(),
        &mut HashSet::new(),
        4096,
    )
    .unwrap();
    assert_eq!(&pred_msgs[..3], &box_msgs[..3]);
    assert!(
        !box_msgs[0]["content"]
            .as_str()
            .unwrap()
            .contains("Select exactly one option")
    );
    assert!(
        box_msgs[3]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("0 to 1000 scale")
    );

    let root = std::env::temp_dir().join(format!(
        "flare-decision-box-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .map(|c| c.to_string())
        .collect();
    alphabet.sort_unstable();
    let vocab: tokenizers::models::bpe::Vocab = alphabet
        .into_iter()
        .enumerate()
        .map(|(id, text)| (text, id as u32))
        .collect();
    let model = tokenizers::models::bpe::BPE::builder()
        .vocab_and_merges(vocab, vec![])
        .build()
        .unwrap();
    let mut tokenizer = tokenizers::Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(
        tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, true, false),
    ));
    tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
    let bytes = tokenizer.to_string(false).unwrap().into_bytes();
    let tok_path = root.join("tokenizer.json");
    std::fs::write(&tok_path, &bytes).unwrap();
    let tpl_path = root.join("template.jinja");
    std::fs::write(&tpl_path, b"{% mark %}a").unwrap();
    let settings = serde_json::from_value(json!({"tokenizer":{},"eos_token_ids":[]})).unwrap();
    let frontend = crate::frontend::Frontend::load_with_settings(
        crate::frontend::FrontendAssets {
            tokenizer: crate::frontend::Asset {
                path: tok_path,
                range: None,
                sha256: format!("{:x}", sha2::Sha256::digest(&bytes)),
            },
            tokens: Default::default(),
            chat_template: Some(crate::frontend::Asset {
                path: tpl_path,
                range: None,
                sha256: format!("{:x}", sha2::Sha256::digest(b"{% mark %}a")),
            }),
        },
        Map::new(),
        &settings,
    )
    .unwrap();

    let json_text = r#"{"left":190,"top":200,"right":680,"bottom":660}"#;
    let encoded = frontend.encode_ordinary(json_text).unwrap();
    let mut digit_tokens = 0usize;
    let logprobs: Vec<crate::server::token_spans::ReturnedLogprob> = encoded
        .iter()
        .enumerate()
        .map(|(idx, &id)| {
            let piece = frontend.decode(&[id], false).unwrap();
            let lp = if piece.bytes().any(|b| b.is_ascii_digit()) {
                digit_tokens += 1;
                -0.1f32
            } else {
                -5.0f32
            };
            crate::server::token_spans::ReturnedLogprob {
                value: crate::execution::TokenLogprobs {
                    token: id,
                    logprob: lp,
                    top: vec![],
                },
                start: idx,
                text_offset: idx,
                silent: false,
            }
        })
        .collect();
    let parsed = parse_box_output(&frontend, json_text, &logprobs).unwrap();
    assert!((parsed.left - 0.19).abs() < 1e-12);
    assert!((parsed.top - 0.20).abs() < 1e-12);
    assert!((parsed.right - 0.68).abs() < 1e-12);
    assert!((parsed.bottom - 0.66).abs() < 1e-12);
    let expected_conf = (digit_tokens as f64 * -0.1f64 / 4.0).exp();
    assert!((parsed.confidence.unwrap() - expected_conf).abs() < 1e-6);

    assert_eq!(
        box_answer(None, parsed),
        json!({
            "type": "box",
            "box": {"top": parsed.top, "bottom": parsed.bottom, "left": parsed.left, "right": parsed.right},
            "confidence": parsed.confidence,
        })
    );
    assert_eq!(
        box_answer(Some(&json!("mug_box")), parsed),
        json!({
            "type": "box",
            "name": "mug_box",
            "box": {"top": parsed.top, "bottom": parsed.bottom, "left": parsed.left, "right": parsed.right},
            "confidence": parsed.confidence,
        })
    );

    let no_logprobs = parse_box_output(&frontend, json_text, &[]).unwrap();
    assert_eq!(no_logprobs.confidence, None);

    let bad_logprob = vec![crate::server::token_spans::ReturnedLogprob {
        value: crate::execution::TokenLogprobs {
            token: encoded[0],
            logprob: f32::NAN,
            top: vec![],
        },
        start: 0,
        text_offset: 0,
        silent: false,
    }];
    assert!(parse_box_output(&frontend, json_text, &bad_logprob).is_err());

    let positive_logprob = vec![crate::server::token_spans::ReturnedLogprob {
        value: crate::execution::TokenLogprobs {
            token: encoded[0],
            logprob: 0.25,
            top: vec![],
        },
        start: 0,
        text_offset: 0,
        silent: false,
    }];
    assert!(parse_box_output(&frontend, json_text, &positive_logprob).is_err());

    let truncated_err = parse_box_output_for_termination(
        &frontend,
        r#"{"left":190,"top":200"#,
        &[],
        crate::output::Termination::OutputLimit,
    )
    .unwrap_err()
    .to_string();
    assert!(truncated_err.contains("output token limit before completing JSON"));

    let inverted_on_limit_err = parse_box_output_for_termination(
        &frontend,
        r#"{"left":680,"top":200,"right":190,"bottom":660}"#,
        &[],
        crate::output::Termination::OutputLimit,
    )
    .unwrap_err()
    .to_string();
    assert!(inverted_on_limit_err.contains("box coordinates must satisfy"));

    assert!(
        parse_box_output(
            &frontend,
            r#"{"left":680,"top":200,"right":190,"bottom":660}"#,
            &[],
        )
        .is_err()
    );
    assert!(
        parse_box_output(
            &frontend,
            r#"{"left":0,"top":0,"right":1001,"bottom":500}"#,
            &[],
        )
        .is_err()
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn decisions_limits_match_the_concrete_protocol_and_preserve_metadata_nullability() {
    for count in [0, 1, 64, 65] {
        let mut body = decisions_body(json!({"type":"predicate","instructions":"x"}));
        body["questions"] = json!(vec![body["questions"][0].clone(); count]);
        assert_eq!(adapter::parse(body).is_ok(), (1..=64).contains(&count));
    }
    for count in [1, 2, 128, 129] {
        let choices: Vec<_> = (0..count)
            .map(|index| json!({"value":index.to_string()}))
            .collect();
        assert_eq!(
            adapter::parse(decisions_body(
                json!({"type":"choice","instructions":"x","choices":choices})
            ))
            .is_ok(),
            (2..=128).contains(&count)
        );
    }
    for count in [1, 2, 10, 11] {
        let body = decisions_body(json!({
            "type": "score",
            "instructions": "x",
            "levels": vec![json!({"label": "level"}); count],
        }));
        let parsed = adapter::parse(body);
        assert_eq!(parsed.is_ok(), (2..=10).contains(&count));
    }
    for value in [
        Value::Null,
        json!("é".repeat(128)),
        json!("x".repeat(129)),
        json!(1),
    ] {
        let valid = value.is_null()
            || value
                .as_str()
                .is_some_and(|text| text.chars().count() <= 128);
        let mut body = decisions_body(json!({"type":"predicate","instructions":"x"}));
        body["safety_identifier"] = value;
        assert_eq!(adapter::parse(body).is_ok(), valid);
    }
}

#[test]
fn equivalent_protocol_questions_compile_identically_and_share_label_probabilities() {
    for (systemone, decisions) in [
        (
            json!({"type":"noul","instructions":"x"}),
            json!({"type":"predicate","instructions":"x"}),
        ),
        (
            json!({"type":"choice","instructions":"x","criteria":{"a":"A","b":null}}),
            json!({"type":"choice","instructions":"x","choices":[{"value":"a","description":"A"},{"value":"b"}]}),
        ),
        (
            json!({"type":"score","instructions":"x","criteria":["low",{"label":"high","description":"H"}]}),
            json!({"type":"score","instructions":"x","levels":[{"label":"low"},{"label":"high","description":"H"}]}),
        ),
    ] {
        let (_, left) = parse_systemone(
            json!({"model":"local","state":"Charged twice","questions":{"q":systemone}}),
        )
        .unwrap();
        let (state, right) = adapter::parse(decisions_body(decisions.clone())).unwrap();
        let labels = ["A".to_owned(), "B".to_owned()];
        let a = messages(
            &state,
            &left[0],
            &labels,
            &Map::new(),
            &mut HashSet::new(),
            4096,
        )
        .unwrap();
        let b = messages(
            &state,
            &right[0],
            &labels,
            &Map::new(),
            &mut HashSet::new(),
            4096,
        )
        .unwrap();
        assert_eq!(a, b);
        let raw = crate::execution::TokenLogprobs {
            token: 9,
            logprob: -1.0,
            top: vec![(7, -2.0), (9, -1.0)],
        };
        let (probabilities, mass) = probabilities(&[7, 9], &raw).unwrap();
        let answer = adapter::answer(&decisions, &probabilities, mass);
        assert!(answer["name"].is_null());
        if decisions["type"] == "predicate" {
            assert_eq!(answer["probability"], json!(probabilities[1]));
        } else {
            assert!((answer["confidence"].as_f64().unwrap() - (-1.0f64).exp()).abs() < 1e-15);
        }
    }
}

#[test]
fn decisions_confidence_and_usage_do_not_adopt_jev_semantics_or_infer_cache_writes() {
    let question = json!({"type":"choice","instructions":"x","choices":[{"value":"first"},{"value":"second"}]});
    let answer = adapter::answer(&question, &[0.6, 0.4], 0.2);
    assert_eq!(answer["confidence"], 0.12);
    assert_eq!(answer["choice"], "first");
    assert_eq!(
        adapter::answer(&question, &[0.5, 0.5], 0.2)["choice"],
        "first"
    );
    let question = json!({"type":"score","name":"s","levels":[{"label":"low"},{"label":"high"}]});
    let answer = adapter::answer(&question, &[0.25, 0.75], 0.4);
    assert_eq!(answer["score"], 0.75);
    assert_eq!(answer["name"], "s");
    assert_eq!(
        answer["probabilities"][1],
        json!({"value":1,"label":"high","probability":0.75})
    );
    assert_eq!(
        adapter::usage([20, 7, 3, 2]),
        json!({"input_tokens":20,
        "input_tokens_details":{"cached_tokens":7,"cache_write_tokens":0},"output_tokens":3,
        "output_tokens_details":{"reasoning_tokens":2},"total_tokens":23})
    );
}

#[test]
fn interned_messages_replaces_large_urls_and_preserves_exact_json_size() {
    let large_url = format!("data:image/png;base64,{}", "A".repeat(4096));
    let short_url = "data:image/gif;base64,AA==";
    let body = json!({
        "model": "local",
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Inspect"},
                {"type": "input_image", "image_url": large_url},
                {"type": "input_image", "image_url": short_url}
            ]
        }],
        "questions": [{
            "type": "predicate",
            "instructions": [
                {"type": "input_text", "text": "Compare"},
                {"type": "input_image", "image_url": large_url}
            ]
        }]
    });
    let (state, questions) = adapter::parse(body).unwrap();
    let labels = ["A".to_owned(), "B".to_owned()];

    let mut image_cache = crate::server::request::DecisionImageCache::new();
    let empty_assets = Map::new();
    let interned_assets = intern_assets(&empty_assets, &mut image_cache);
    let interned_state = intern_prompt_content(&state, &mut image_cache);
    let interned_instructions = intern_prompt_content(&questions[0].instructions, &mut image_cache);
    let (compact, expanded_bytes) = interned_messages(
        &interned_state,
        &questions[0],
        &interned_instructions,
        &labels,
        &interned_assets,
        &image_cache,
        &mut HashSet::new(),
        1024 * 1024,
    )
    .unwrap();
    let compact_bytes = request::json_encoded_len(&compact);
    assert!(
        compact_bytes < 1024,
        "expected compact interned messages (<1024 B), got {compact_bytes}"
    );
    let resolved = messages(
        &state,
        &questions[0],
        &labels,
        &Map::new(),
        &mut HashSet::new(),
        1024 * 1024,
    )
    .unwrap();
    assert_eq!(expanded_bytes, request::json_encoded_len(&resolved));
    let state_key = compact[1]["content"][1]["image_url"]["url"]
        .as_str()
        .unwrap();
    let instr_key = compact[3]["content"][1]["image_url"]["url"]
        .as_str()
        .unwrap();
    assert_eq!(state_key, instr_key);
    assert_eq!(image_cache.resolve(state_key), Some(large_url.as_str()));
}
