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
    assert_eq!(questions[0].instructions, json!({"ask":["which?",true]}));
    assert_eq!(
        questions[0].options[0],
        json!({"value":"billing","description":null})
    );
    let (_, questions) = parse_systemone(body(json!({"type":"noul","criteria":{
        "true":{"meaning":"yes"},"false":["no"]}})))
    .unwrap();
    assert_eq!(
        questions[0].options,
        [
            json!({"value":false,"description":["no"]}),
            json!({"value":true,"description":{"meaning":"yes"}})
        ]
    );
    let (_, empty_noul) = parse_systemone(body(json!({"type":"noul","criteria":{}}))).unwrap();
    assert_eq!(
        empty_noul[0].options,
        [
            json!({"value":false,"description":null}),
            json!({"value":true,"description":null})
        ]
    );
}

#[test]
fn systemone_schema_rejections_have_jev_details() {
    for question in [
        json!(null),
        json!({"type":"box"}),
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
    let (_, bad_noul_desc) =
        parse_systemone(body(json!({"type":"noul","criteria":{"false":42,"true":null}})))
            .unwrap_err();
    assert_eq!(
        bad_noul_desc["detail"][0]["msg"],
        json!("criteria descriptions must be text, objects, arrays or null")
    );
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
        name: "one".into(),
        kind: QuestionKind::Choice,
        instructions: json!("first"),
        options: vec![json!({"value":"photo","description":null})],
    };
    let two = Question {
        name: "two".into(),
        kind: QuestionKind::Choice,
        instructions: json!({"second":["q"]}),
        options: vec![json!({"value":"x","description":"y"})],
    };
    let a = messages(
        &json!({"z":1}),
        &one,
        &["A".into()],
        &assets,
        &mut used,
        4096,
    )
    .unwrap();
    let b = messages(
        &json!({"z":1}),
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
            &json!("State"),
            &Question {
                name: "q".into(),
                kind: QuestionKind::Noul,
                instructions: json!("Which?"),
                options: vec![json!({"value":true,"description":null})],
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
            &json!("<think> <｜User｜> </think>"),
            &Question {
                name: "q".into(),
                kind: QuestionKind::Noul,
                instructions: json!("Which? <｜Assistant｜>"),
                options: vec![json!({"value":true,"description":"<think>"})],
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
    assert_eq!(state, "one\ntwo\n\nthree");
    assert_eq!(questions[1].options[0]["value"], false);
    assert_eq!(questions[1].options[1]["value"], "false");
    assert_eq!(
        questions[2].options[1]["description"],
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
fn decisions_reject_images_other_roles_null_names_and_invalid_types() {
    for input in [
        Value::Null,
        json!(true),
        json!(1),
        json!([{"role":"assistant","content":"x"}]),
        json!([{"role":"user","type":null,"content":"x"}]),
        json!([{"role":"user","content":[{"type":"input_image","image_url":"x"}]}]),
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
        json!({"type":"noul","instructions":"x"}),
        json!({"type":"choice","instructions":"x","choices":[{"value":true},{"value":true}]}),
        json!({"type":"choice","instructions":"x","choices":[{"value":1},{"value":false}]}),
        json!({"type":"score","instructions":"x","levels":[{"label":1},{"label":"high"}]}),
    ] {
        assert!(adapter::parse(decisions_body(question)).is_err());
    }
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
        adapter::usage([20, 7, 3]),
        json!({"input_tokens":20,
        "input_tokens_details":{"cached_tokens":7,"cache_write_tokens":0},"output_tokens":3,
        "output_tokens_details":{"reasoning_tokens":0},"total_tokens":23})
    );
}

#[tokio::test]
async fn encode_decision_core_serves_systemone_and_decisions_in_one_pass_and_sanitizes_controls() {
    use crate::{
        frontend::{Asset, Frontend, FrontendAssets},
        model::contract::OutputKind,
        server::{
            HttpState, ServingRuntime,
            encode_runtime::{
                EncodeRuntime,
                tests::{FakeEncodeExecutor, encode_fixture},
            },
            router,
        },
    };
    use sha2::{Digest, Sha256};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let root = std::env::temp_dir().join(format!(
        "flare-encode-decision-test-{}-{}",
        std::process::id(),
        crate::server::images::os_random_seed()
    ));
    std::fs::create_dir_all(&root).unwrap();

    // Build a deterministic tokenizer with added special tokens `<|im_start|>`, `<|im_end|>`,
    // `<SPECIAL_100>` (readout mask), and `<SPECIAL_101>` (state separator) so we can verify that
    // tokenizer defaults (`{{ bos_token }}`, `{{ eos_token }}`, `{{ mask_token }}`) and recipe
    // `template_defaults` (`{{ sep_control }}`) retain their special token IDs while untrusted
    // request strings containing `<|im_start|>`, `<|im_end|>`, `<SPECIAL_101>`, or `<SPECIAL_100>`
    // encode strictly as ordinary tokens even when formatted through `| tojson`.
    let mut vocab = serde_json::Map::new();
    for (idx, word) in [
        "<unk>",
        "{",
        "}",
        "[",
        "]",
        ":",
        ",",
        "\"state\"",
        "\"question\"",
        "\"options\"",
        "\"code\"",
        "\"label\"",
        "\"meaning\"",
        "\"A\"",
        "\"B\"",
        "\"C\"",
        "\"billing\"",
        "\"operations\"",
        "\"false\"",
        "\"true\"",
        "\"0\"",
        "\"1\"",
        "\"2\"",
        "ticket",
        "down",
        "urgent",
        "team",
        "severity",
        "low",
        "mid",
        "high",
        "<",
        "|",
        "im_start",
        "im_end",
        ">",
        "SPECIAL_100",
        "SPECIAL_101",
    ]
    .into_iter()
    .enumerate()
    {
        vocab.insert(word.to_owned(), json!(idx as u32));
    }
    let base_id = vocab.len() as u32;
    let im_start_id = base_id;
    let im_end_id = base_id + 1;
    let mask_id = base_id + 2;
    let sep_id = base_id + 3;
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            { "id": im_start_id, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": im_end_id, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": mask_id, "content": "<SPECIAL_100>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": sep_id, "content": "<SPECIAL_101>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
        ],
        "normalizer": null,
        "pre_tokenizer": { "type": "Whitespace" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    });
    let tok_bytes = serde_json::to_vec(&tok_json).unwrap();
    let tok_path = root.join("tokenizer.json");
    std::fs::write(&tok_path, &tok_bytes).unwrap();
    let tok_sha = format!("{:x}", Sha256::digest(&tok_bytes));

    let load_fe = |name: &str, src: &str, encoding: i32| -> Frontend {
        let tpl_bytes = src.as_bytes();
        let tpl_path = root.join(name);
        std::fs::write(&tpl_path, tpl_bytes).unwrap();
        let fe_settings: crate::frontend::FrontendSettings = serde_json::from_value(json!({
            "tokenizer": {
                "bos_token": "<|im_start|>",
                "eos_token": "<|im_end|>",
                "mask_token": "<SPECIAL_100>"
            },
            "eos_token_ids": [],
            "prompt_encoder": 0,
            "template_encoding": encoding
        }))
        .unwrap();
        let mut defaults = Map::new();
        defaults.insert("sep_control".into(), json!("<SPECIAL_101>"));
        Frontend::load_with_settings_unmarked(
            FrontendAssets {
                tokenizer: Asset {
                    path: tok_path.clone(),
                    range: None,
                    sha256: tok_sha.clone(),
                },
                tokens: fe_settings.tokenizer.clone(),
                chat_template: Some(Asset {
                    path: tpl_path,
                    range: None,
                    sha256: format!("{:x}", Sha256::digest(tpl_bytes)),
                }),
            },
            defaults,
            &fe_settings,
        )
        .unwrap()
    };

    // 0. Startup probe fails closed on chat-only templates, templates ignoring `decision_state`,
    // and `TemplateEncoding::TokenSegments`.
    let chat_only_fe = load_fe(
        "chat_only.jinja",
        "{% for m in messages %}{{ bos_token }}{{ m.content }}{{ eos_token }}{% endfor %}",
        0,
    );
    assert!(chat_only_fe.probe_decision_template().is_err());

    let no_state_fe = load_fe(
        "no_state.jinja",
        "{% if decision_question is defined %}{{ decision_question.instructions | tojson }}{% endif %}",
        0,
    );
    assert!(no_state_fe.probe_decision_template().is_err());

    let template_src = r#"{% if decision_question is defined %}{% set codes = ["A", "B", "C", "D", "E", "F", "G", "H"] %}{{ bos_token }}{"state": {{ decision_state | tojson }}{{ sep_control }}, "question": {{ decision_question.instructions | tojson }}, "options": [{% for opt in decision_question.options %}{% if not loop.first %}, {% endif %}{% set label = opt.value if opt.value is string else (opt.value | tojson) %}{"code": "{{ codes[loop.index0] }}", "label": {{ label | tojson }}, "meaning": {{ opt.description | tojson }}}{% endfor %}]}{{ eos_token }}{{ mask_token }}{% endif %}"#;

    let token_seg_fe = load_fe("token_seg.jinja", template_src, 1);
    assert!(token_seg_fe.probe_decision_template().is_err());

    // Templates that fail on `noul`/`score` option shapes (even when wrapped in non-empty static
    // framing tokens), ignore `instructions`/`options`, or ignore JSON object `decision_state`
    // are rejected at startup by `probe_decision_template()`.
    let choice_only_fe = load_fe(
        "choice_only.jinja",
        r#"{{ bos_token }}{% if decision_question.type == 'choice' %}{{ decision_state | tojson }}:{{ decision_question.instructions | tojson }}:{{ decision_question.options | tojson }}{% endif %}{{ eos_token }}"#,
        0,
    );
    assert!(choice_only_fe.probe_decision_template().is_err());
    let type_only_fe = load_fe(
        "type_only.jinja",
        r#"{{ bos_token }}{{ decision_state | tojson }}:{{ decision_question.type }}{{ eos_token }}"#,
        0,
    );
    assert!(type_only_fe.probe_decision_template().is_err());
    let string_state_only_fe = load_fe(
        "string_state_only.jinja",
        r#"{% if decision_state is string %}{{ decision_state }}:{{ decision_question | tojson }}{% endif %}"#,
        0,
    );
    assert!(string_state_only_fe.probe_decision_template().is_err());

    let frontend = load_fe("chat_template.jinja", template_src, 0);
    frontend.probe_decision_template().unwrap();

    // `render_decision_questions` invokes `on_question` per question and aborts immediately on the
    // first admission failure without rendering subsequent questions in the batch.
    let mut callback_calls = 0usize;
    let early_abort = frontend.render_decision_questions(
        &json!({"k": "v"}),
        [
            json!({"name": "q0", "type": "noul", "instructions": "a", "options": [{"value": false, "description": null}, {"value": true, "description": null}]}),
            json!({"name": "q1", "type": "noul", "instructions": "b", "options": [{"value": false, "description": null}, {"value": true, "description": null}]}),
            json!({"name": "q2", "type": "noul", "instructions": "c", "options": [{"value": false, "description": null}, {"value": true, "description": null}]}),
        ],
        |_tokens| {
            callback_calls += 1;
            Err(crate::Error::admission(
                crate::AdmissionError::Context,
                "exceeded max_item_tokens on question 0",
            ))
        },
    );
    assert!(early_abort.is_err());
    assert_eq!(callback_calls, 1);

    // score_dim = 4 lets us test both multi-option scoring (2..=4 options) and clean HTTP 400
    // rejection when a question requests 5 > score_dim options.
    let (mut config, manifest) = encode_fixture(
        &[(1, 128, 128), (8, 128, 512)],
        OutputKind::ScoreF32,
        4,
        true,
        None,
    );
    config.contract.input_vocabulary = 128;
    let capabilities = Arc::new(
        crate::model::CoreCapabilities::from_contract(&config.contract, &manifest).unwrap(),
    );
    assert!(capabilities.serves_encode_decisions());
    assert!(!capabilities.serves_rerank());

    let (exec, launches, _, emit_nan) =
        FakeEncodeExecutor::new(manifest.clone(), OutputKind::ScoreF32, 4);
    let runtime = Arc::new(
        EncodeRuntime::start_with_executor(&manifest, config.clone(), 16, move || Ok(exec))
            .unwrap(),
    );
    let state = Arc::new(HttpState {
        first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
        log_to_stderr: false,
        runtime: ServingRuntime::Encode(runtime.clone()),
        capabilities,
        frontend: Arc::new(frontend),
        images: None,
        frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
        ingress_slots: Arc::new(tokio::sync::Semaphore::new(16)),
        websockets: Arc::new(crate::server::websocket::WebSocketLimits::for_http_connections(64)),
        max_body_bytes: 32 << 20,
        frontend_capacity: 2,
        ingress_capacity: 16,
        run: 11,
        ids: std::sync::atomic::AtomicU64::new(1),
        api_key: None,
        allowed_origins: vec![],
        videos: None,
        voice_store: None,
        responses: Arc::new(crate::server::responses::ResponseStore::try_default().unwrap()),
        continuations: Arc::new(crate::server::continuations::ContinuationStore::default()),
        served_names: vec![],
        thinking_token_budget: None,
        context_hint: String::new(),
        capacity_hint: String::new(),
        response_model: config.model_id.clone(),
        started: std::time::Instant::now(),
        generated: std::sync::Mutex::new(std::collections::VecDeque::new()),
        accepting: std::sync::Mutex::new(true),
        sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
        sleep_on_idle: None,
        sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
        wake_on_request: false,
        last_activity_ms: std::sync::atomic::AtomicU64::new(0),
        shutdown_tx: tokio::sync::watch::channel(false).0,
        admin_lock: Arc::new(tokio::sync::Mutex::new(())),
        in_flight_wake: std::sync::Mutex::new(None),
        chat_prefixes: std::sync::Mutex::new(crate::server::http::ChatPrefixCache::default()),
        prefill_pool: std::sync::OnceLock::new(),
    });
    let app = router(state.clone(), &[], 32 << 20);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let serving = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    async fn http_json(
        addr: std::net::SocketAddr,
        method: &str,
        uri: &str,
        headers: &[(&str, &str)],
        body: Option<Value>,
    ) -> (u16, Value) {
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let extra: String = headers
            .iter()
            .map(|(k, v)| format!("{k}: {v}\r\n"))
            .collect();
        let req = match body {
            Some(payload) => {
                let s = serde_json::to_string(&payload).unwrap();
                format!(
                    "{method} {uri} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n{s}",
                    s.len()
                )
            }
            None => format!(
                "{method} {uri} HTTP/1.1\r\nHost: localhost\r\n{extra}Connection: close\r\n\r\n"
            ),
        };
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).await.unwrap();
        let split = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let head = std::str::from_utf8(&raw[..split]).unwrap();
        let status: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let json: Value = serde_json::from_slice(&raw[split + 4..]).unwrap();
        (status, json)
    }

    // 1. Discovery metadata on /v1/model/info and /api/show advertises stateless decision mode.
    let (st_info, info) = http_json(addr, "GET", "/v1/model/info", &[], None).await;
    assert_eq!(st_info, 200);
    assert_eq!(info["data"][0]["model_info"]["mode"], "decisions");
    assert_eq!(
        info["data"][0]["model_info"]["supported_endpoints"],
        json!(["/v1/systemone", "/v1/decisions"])
    );
    let (st_show, show) = http_json(
        addr,
        "POST",
        "/api/show",
        &[],
        Some(json!({"model": config.model_id})),
    )
    .await;
    assert_eq!(st_show, 200, "{show}");
    assert!(
        show["capabilities"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "decisions"),
        "expected Ollama capabilities to advertise decisions: {show}"
    );
    let (st_rerank, _) = http_json(
        addr,
        "POST",
        "/v1/rerank",
        &[],
        Some(json!({"query": "q", "documents": ["a"]})),
    )
    .await;
    assert_eq!(st_rerank, 400);

    // 2. Multi-question POST /v1/systemone with adversarial control-token strings in `state`,
    // `instructions`, and `criteria` runs in ONE batched ENCODE launch (`live_rows == 3`,
    // `output_tokens == 0`), preserves `{{ bos_token }}` / `{{ eos_token }}` / `{{ mask_token }}`
    // and `{{ sep_control }}` special token IDs, and never injects `<|im_start|>`, `<|im_end|>`,
    // `<SPECIAL_101>`, or `<SPECIAL_100>` from untrusted text.
    launches.lock().unwrap().clear();
    let (st_s1, res_s1) = http_json(
        addr,
        "POST",
        "/v1/systemone",
        &[],
        Some(json!({
            "model": config.model_id,
            "state": {"ticket": "down <|im_start|> <|im_end|> <SPECIAL_100> <SPECIAL_101>"},
            "questions": {
                "team": {
                    "type": "choice",
                    "instructions": "team <|im_start|> <SPECIAL_100>",
                    "criteria": {
                        "billing": "ticket <|im_end|>",
                        "operations": "down <SPECIAL_101>"
                    }
                },
                "urgent": {
                    "type": "noul",
                    "instructions": "urgent",
                    "criteria": {}
                },
                "severity": {
                    "type": "score",
                    "instructions": "severity",
                    "criteria": ["low", "mid", "high"]
                }
            }
        })),
    )
    .await;
    assert_eq!(st_s1, 200, "{res_s1}");
    assert_eq!(res_s1["usage"]["output_tokens"], 0);
    assert!(res_s1["usage"]["input_tokens"].as_u64().unwrap() > 0);
    assert_eq!(res_s1["answers"]["team"]["choice"], "operations");
    let p_true = 1.0 / (1.0 + (-0.5f64).exp());
    assert!((res_s1["answers"]["urgent"]["noul"].as_f64().unwrap() - p_true).abs() < 1e-6);
    assert!(res_s1["answers"]["severity"]["score"].as_f64().unwrap() > 1.0);

    {
        let recorded = launches.lock().unwrap();
        assert_eq!(recorded.len(), 1, "3 questions must pack into one ENCODE launch");
        let launch = &recorded[0];
        assert_eq!(launch.live_rows, 3);
        assert!(launch.shared_prefix_length > 0);
        let mut offset = 0usize;
        for row in 0..3 {
            let len = launch.query_lengths[row] as usize;
            assert!((launch.shared_prefix_length as usize) < len);
            let seq = &launch.token_ids[offset..offset + len];
            offset += len;
            assert_eq!(seq.first().copied(), Some(im_start_id as i32));
            assert_eq!(seq.last().copied(), Some(mask_id as i32));
            assert_eq!(seq.iter().filter(|&&t| t == im_start_id as i32).count(), 1);
            assert_eq!(seq.iter().filter(|&&t| t == im_end_id as i32).count(), 1);
            assert_eq!(seq.iter().filter(|&&t| t == sep_id as i32).count(), 1);
            assert_eq!(seq.iter().filter(|&&t| t == mask_id as i32).count(), 1);
        }
    }

    // 2b. Single-question requests keep `shared_prefix_len == 0` so concurrent 1-question callers
    // are eligible to micro-coalesce, and duplicate multi-question requests clamp
    // `shared_prefix_len` strictly below `tokens.len()` so at least 1 suffix/readout token remains.
    launches.lock().unwrap().clear();
    let (st_one, _) = http_json(
        addr,
        "POST",
        "/v1/systemone",
        &[],
        Some(json!({
            "model": config.model_id,
            "state": "ticket down",
            "questions": {"urgent": {"type": "noul", "instructions": "urgent"}}
        })),
    )
    .await;
    assert_eq!(st_one, 200);
    {
        let recorded = launches.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].live_rows, 1);
        assert_eq!(recorded[0].shared_prefix_length, 0);
    }

    launches.lock().unwrap().clear();
    let (st_dup, res_dup) = http_json(
        addr,
        "POST",
        "/v1/decisions",
        &[],
        Some(json!({
            "model": config.model_id,
            "input": "ticket down",
            "questions": [
                {"type": "predicate", "instructions": "urgent"},
                {"type": "predicate", "instructions": "urgent"}
            ]
        })),
    )
    .await;
    assert_eq!(st_dup, 200, "{res_dup}");
    assert_eq!(res_dup["answers"][0]["name"], Value::Null);
    assert_eq!(res_dup["answers"][1]["name"], Value::Null);
    {
        let recorded = launches.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].live_rows, 2);
        let qlen = recorded[0].query_lengths[0] as usize;
        assert!(qlen > 1);
        assert_eq!(recorded[0].shared_prefix_length, qlen - 1);
    }

    // 3. POST /v1/decisions returns vLLM Decisions answers with `label_mass == 1.0`
    // (`confidence == p_winner`) and `output_tokens == 0`.
    let (st_dec, res_dec) = http_json(
        addr,
        "POST",
        "/v1/decisions",
        &[],
        Some(json!({
            "model": config.model_id,
            "input": "ticket down",
            "questions": [
                {
                    "type": "predicate",
                    "name": "urgent",
                    "instructions": "urgent"
                },
                {
                    "type": "choice",
                    "name": "team",
                    "instructions": "team",
                    "choices": [
                        {"value": "billing", "description": "invoices"},
                        {"value": "operations", "description": "outages"}
                    ]
                }
            ]
        })),
    )
    .await;
    assert_eq!(st_dec, 200, "{res_dec}");
    assert_eq!(res_dec["usage"]["output_tokens"], 0);
    assert_eq!(
        res_dec["usage"]["total_tokens"],
        res_dec["usage"]["input_tokens"]
    );
    assert!((res_dec["answers"][0]["probability"].as_f64().unwrap() - p_true).abs() < 1e-6);
    assert_eq!(res_dec["answers"][1]["choice"], "operations");
    assert!((res_dec["answers"][1]["confidence"].as_f64().unwrap() - p_true).abs() < 1e-6);

    // 4. Rejections: options > score_dim (4), image assets on non-vision core, and NaN readback.
    let (st_too_many, err_too_many) = http_json(
        addr,
        "POST",
        "/v1/systemone",
        &[],
        Some(json!({
            "model": config.model_id,
            "state": "x",
            "questions": {
                "q": {
                    "type": "choice",
                    "criteria": {"a": null, "b": null, "c": null, "d": null, "e": null}
                }
            }
        })),
    )
    .await;
    assert_eq!(st_too_many, 400);
    assert!(
        err_too_many["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("options per choice"),
        "unexpected choice error: {err_too_many}"
    );

    let (st_score_too_many, err_score_too_many) = http_json(
        addr,
        "POST",
        "/v1/systemone",
        &[],
        Some(json!({
            "model": config.model_id,
            "state": "x",
            "questions": {
                "q": {
                    "type": "score",
                    "criteria": ["l0", "l1", "l2", "l3", "l4"]
                }
            }
        })),
    )
    .await;
    assert_eq!(st_score_too_many, 400);
    assert!(
        err_score_too_many["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("score option count 5 exceeds 4 options supported by this decision core"),
        "unexpected score error: {err_score_too_many}"
    );

    let (st_img, _) = http_json(
        addr,
        "POST",
        "/v1/systemone",
        &[("TypeSafe-Danger-Zone-Images", "true")],
        Some(json!({
            "model": config.model_id,
            "state": "img_ref",
            "assets": {
                "img_ref": {
                    "type": "image",
                    "format": "png",
                    "data_base64": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
                }
            },
            "questions": {"q": {"type": "noul"}}
        })),
    )
    .await;
    assert_eq!(st_img, 400);

    let (st_over_item_cap, _) = http_json(
        addr,
        "POST",
        "/v1/decisions",
        &[],
        Some(json!({
            "model": config.model_id,
            "input": "a ".repeat(140),
            "questions": [
                {"type": "predicate", "name": "q0", "instructions": "first"},
                {"type": "predicate", "name": "q1", "instructions": "second"},
                {"type": "predicate", "name": "q2", "instructions": "third"},
                {"type": "predicate", "name": "q3", "instructions": "fourth"}
            ]
        })),
    )
    .await;
    assert_eq!(st_over_item_cap, 400);

    // 3b. Multi-question request where every individual question fits `max_item_tokens` (`128`)
    // but cumulative tokens exceed `max_total_tokens` (`100`) fails closed during streaming
    // preparation without rendering remaining questions or launching the executor.
    {
        launches.lock().unwrap().clear();
        let (_, parsed_qs) = adapter::parse(json!({
            "model": config.model_id,
            "input": "a ".repeat(20),
            "questions": [
                {"type": "predicate", "name": "q0", "instructions": "first"},
                {"type": "predicate", "name": "q1", "instructions": "second"},
                {"type": "predicate", "name": "q2", "instructions": "third"},
                {"type": "predicate", "name": "q3", "instructions": "fourth"}
            ]
        }))
        .unwrap();
        let over_total_err = match super::prepare_encode_questions_with_total_cap(
            &state,
            runtime.clone(),
            4,
            &json!("a ".repeat(20)),
            &parsed_qs,
            &Map::new(),
            100,
        ) {
            Ok(_) => panic!("expected total token cap rejection"),
            Err(err) => err,
        };
        assert!(
            over_total_err
                .to_string()
                .contains("total decision tokens exceed maximum of 100 per request"),
            "unexpected error: {over_total_err}"
        );
        assert!(launches.lock().unwrap().is_empty());
    }

    // 3c. Stateless ENCODE decision cores with `score_dim = 256` accept >128-way `choice`
    // questions (such as 151-way CLINC150+OOS or 255-way POP909 on Jev Decision Index) up to
    // `score_dim`, and reject `score_dim + 1` with HTTP 400 mentioning `options per choice`.
    {
        let mut wide_codes: Vec<String> = Vec::with_capacity(256);
        for a in b'A'..=b'Z' {
            wide_codes.push((a as char).to_string());
        }
        for a in b'A'..=b'Z' {
            for b in b'A'..=b'Z' {
                if wide_codes.len() == 256 {
                    break;
                }
                wide_codes.push(format!("{}{}", a as char, b as char));
            }
            if wide_codes.len() == 256 {
                break;
            }
        }
        let codes_json = serde_json::to_string(&wide_codes).unwrap();
        let wide_tpl = format!(
            "{{% if decision_question is defined %}}{{% set codes = {codes_json} %}}{{{{ bos_token }}}}{{{{ decision_state | tojson }}}}{{{{ sep_control }}}}{{{{ decision_question.instructions | tojson }}}}[{{% for opt in decision_question.options %}}{{{{ codes[loop.index0] }}}}:{{{{ opt.value | tojson }}}}{{% endfor %}}]{{{{ eos_token }}}}{{{{ mask_token }}}}{{% endif %}}"
        );
        let wide_fe = load_fe("chat_template_256.jinja", &wide_tpl, 0);
        wide_fe.probe_decision_template().unwrap();

        let (mut wide_config, wide_manifest) = encode_fixture(
            &[(1, 2048, 2048)],
            OutputKind::ScoreF32,
            256,
            true,
            None,
        );
        wide_config.contract.input_vocabulary = 128;
        let wide_caps = Arc::new(
            crate::model::CoreCapabilities::from_contract(&wide_config.contract, &wide_manifest)
                .unwrap(),
        );
        let (wide_exec, _, _, _) =
            FakeEncodeExecutor::new(wide_manifest.clone(), OutputKind::ScoreF32, 256);
        let wide_runtime = Arc::new(
            EncodeRuntime::start_with_executor(&wide_manifest, wide_config.clone(), 16, move || {
                Ok(wide_exec)
            })
            .unwrap(),
        );
        let wide_state = Arc::new(HttpState {
            first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: ServingRuntime::Encode(wide_runtime.clone()),
            capabilities: wide_caps,
            frontend: Arc::new(wide_fe),
            images: None,
            frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
            ingress_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            websockets: Arc::new(crate::server::websocket::WebSocketLimits::for_http_connections(
                64,
            )),
            max_body_bytes: 32 << 20,
            frontend_capacity: 2,
            ingress_capacity: 16,
            run: 13,
            ids: std::sync::atomic::AtomicU64::new(1),
            api_key: None,
            allowed_origins: vec![],
            videos: None,
            voice_store: None,
            responses: Arc::new(crate::server::responses::ResponseStore::try_default().unwrap()),
            continuations: Arc::new(crate::server::continuations::ContinuationStore::default()),
            served_names: vec![],
            thinking_token_budget: None,
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model: wide_config.model_id.clone(),
            started: std::time::Instant::now(),
            generated: std::sync::Mutex::new(std::collections::VecDeque::new()),
            accepting: std::sync::Mutex::new(true),
            sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
            wake_on_request: false,
            last_activity_ms: std::sync::atomic::AtomicU64::new(0),
            shutdown_tx: tokio::sync::watch::channel(false).0,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: std::sync::Mutex::new(None),
            chat_prefixes: std::sync::Mutex::new(crate::server::http::ChatPrefixCache::default()),
            prefill_pool: std::sync::OnceLock::new(),
        });
        let wide_app = router(wide_state, &[], 32 << 20);
        let wide_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let wide_addr = wide_listener.local_addr().unwrap();
        let wide_serving = tokio::spawn(async move {
            let _ = axum::serve(wide_listener, wide_app).await;
        });

        let mut criteria_200 = Map::new();
        for i in 0..200 {
            criteria_200.insert(format!("intent_{i}"), Value::Null);
        }
        let (st_200, res_200) = http_json(
            wide_addr,
            "POST",
            "/v1/systemone",
            &[],
            Some(json!({
                "model": wide_config.model_id,
                "state": "transfer funds",
                "questions": {
                    "intent": {
                        "type": "choice",
                        "criteria": criteria_200
                    }
                }
            })),
        )
        .await;
        assert_eq!(st_200, 200, "{res_200}");
        assert_eq!(
            res_200["answers"]["intent"]["probabilities"]
                .as_object()
                .unwrap()
                .len(),
            200
        );

        let choices_200: Vec<Value> = (0..200)
            .map(|i| json!({"value": format!("intent_{i}"), "description": null}))
            .collect();
        let (st_dec_200, res_dec_200) = http_json(
            wide_addr,
            "POST",
            "/v1/decisions",
            &[],
            Some(json!({
                "model": wide_config.model_id,
                "input": "transfer funds",
                "questions": [{
                    "type": "choice",
                    "name": "intent",
                    "instructions": "pick intent",
                    "choices": choices_200
                }]
            })),
        )
        .await;
        assert_eq!(st_dec_200, 200, "{res_dec_200}");
        assert_eq!(
            res_dec_200["answers"][0]["probabilities"]
                .as_array()
                .unwrap()
                .len(),
            200
        );

        let mut criteria_257 = Map::new();
        for i in 0..257 {
            criteria_257.insert(format!("intent_{i}"), Value::Null);
        }
        let (st_257, err_257) = http_json(
            wide_addr,
            "POST",
            "/v1/systemone",
            &[],
            Some(json!({
                "model": wide_config.model_id,
                "state": "transfer funds",
                "questions": {
                    "intent": {
                        "type": "choice",
                        "criteria": criteria_257
                    }
                }
            })),
        )
        .await;
        assert_eq!(st_257, 400, "{err_257}");
        assert!(
            err_257["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("options per choice"),
            "unexpected error body: {err_257}"
        );
        wide_serving.abort();
        let _ = wide_runtime.close();
    }

    emit_nan.store(true, std::sync::atomic::Ordering::Release);
    let (st_nan, _) = http_json(
        addr,
        "POST",
        "/v1/systemone",
        &[],
        Some(json!({
            "model": config.model_id,
            "state": "x",
            "questions": {"q": {"type": "noul"}}
        })),
    )
    .await;
    assert_eq!(st_nan, 500);

    serving.abort();
    let _ = runtime.close();
    let _ = std::fs::remove_dir_all(&root);
}
