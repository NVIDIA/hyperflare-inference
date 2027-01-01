/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! OpenAI Decisions wire adapter; execution and normalization stay in the scorer.

use super::*;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Decisions {
    #[serde(rename = "model")]
    _model: String,
    input: Value,
    questions: Vec<Decision>,
    safety_identifier: Option<String>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
enum Decision {
    Predicate {
        #[serde(rename = "name")]
        _name: Option<String>,
        instructions: Value,
    },
    Choice {
        #[serde(rename = "name")]
        _name: Option<String>,
        instructions: Value,
        choices: Vec<Choice>,
    },
    Score {
        #[serde(rename = "name")]
        _name: Option<String>,
        instructions: Value,
        levels: Vec<Level>,
    },
    Box {
        #[serde(rename = "name")]
        _name: Option<String>,
        instructions: Value,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Choice {
    value: Value,
    description: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Level {
    label: String,
    description: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InputMessage {
    role: String,
    #[serde(rename = "type")]
    _kind: Option<String>,
    content: Value,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum InputPart {
    InputText {
        text: String,
    },
    InputImage {
        image_url: String,
        #[serde(default)]
        detail: Option<String>,
    },
}

fn validate_image_part(image_url: String, detail: Option<String>) -> Result<ContentPart> {
    if let Some(detail) = detail.as_deref()
        && detail != "auto"
    {
        return Err("decision input_image detail only supports \"auto\" or null".into());
    }
    let trimmed = image_url.trim();
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Err(
            "decision input_image requires a base64 PNG, JPEG, WebP, or GIF data URL; remote URLs are not supported"
                .into(),
        );
    }
    if crate::server::request::parse_image_data_url(trimmed).is_none() {
        return Err(
            "decision input_image requires a base64 PNG, JPEG, WebP, or GIF data URL".into(),
        );
    }
    Ok(ContentPart::Image(trimmed.to_owned()))
}

fn push_text(parts: &mut Vec<ContentPart>, value: &str) {
    if let Some(ContentPart::Text(previous)) = parts.last_mut() {
        previous.push_str(value);
    } else {
        parts.push(ContentPart::Text(value.to_owned()));
    }
}

fn parse_parts(raw_parts: Vec<Value>) -> Result<Vec<ContentPart>> {
    let mut parts = Vec::new();
    for (index, raw) in raw_parts.into_iter().enumerate() {
        let part: InputPart =
            serde_json::from_value(raw).map_err(|error| Error::from(error.to_string()))?;
        if index != 0 {
            push_text(&mut parts, "\n");
        }
        match part {
            InputPart::InputText { text } => push_text(&mut parts, &text),
            InputPart::InputImage { image_url, detail } => {
                parts.push(validate_image_part(image_url, detail)?);
            }
        }
    }
    Ok(parts)
}

fn finalize_parts(parts: Vec<ContentPart>) -> PromptContent {
    if parts
        .iter()
        .any(|part| matches!(part, ContentPart::Image(_)))
    {
        PromptContent::Parts(parts)
    } else {
        let mut combined = String::new();
        for part in parts {
            if let ContentPart::Text(text) = part {
                combined.push_str(&text);
            }
        }
        PromptContent::Json(json!(combined))
    }
}

fn parse_instructions(value: Value) -> Result<PromptContent> {
    match value {
        Value::String(text) => Ok(PromptContent::Json(json!(text))),
        Value::Array(parts) => {
            if parts.is_empty() {
                return Err(
                    "question instructions must be a string or a nonempty array of input_text or input_image parts"
                        .into(),
                );
            }
            Ok(finalize_parts(parse_parts(parts)?))
        }
        _ => Err(
            "question instructions must be a string or a nonempty array of input_text or input_image parts"
                .into(),
        ),
    }
}

pub(super) fn parse(body: Value) -> Result<(PromptContent, Vec<Question>)> {
    if body["questions"].as_array().is_some_and(|questions| {
        questions
            .iter()
            .any(|question| question.get("name").is_some_and(|name| !name.is_string()))
    }) {
        return Err("question name must be a string when supplied".into());
    }
    let body: Decisions =
        serde_json::from_value(body).map_err(|error| Error::from(error.to_string()))?;
    if body
        .safety_identifier
        .as_ref()
        .is_some_and(|value| value.chars().count() > 128)
    {
        return Err("safety_identifier accepts at most 128 characters".into());
    }
    if !(1..=64).contains(&body.questions.len()) {
        return Err("provide 1 through 64 decision questions".into());
    }
    let input = match body.input {
        Value::String(text) => PromptContent::Json(json!(text)),
        Value::Array(messages) => {
            let mut parts = Vec::new();
            for (msg_index, value) in messages.into_iter().enumerate() {
                if value.get("type").is_some_and(|kind| kind != "message") {
                    return Err("decision input type must be message".into());
                }
                let message: InputMessage = serde_json::from_value(value)
                    .map_err(|error| Error::from(error.to_string()))?;
                if message.role != "user" {
                    return Err("decision input supports only user messages".into());
                }
                if msg_index != 0 {
                    push_text(&mut parts, "\n\n");
                }
                match message.content {
                    Value::String(text) => push_text(&mut parts, &text),
                    Value::Array(raw_parts) => {
                        for part in parse_parts(raw_parts)? {
                            match part {
                                ContentPart::Text(text) => push_text(&mut parts, &text),
                                ContentPart::Image(url) => parts.push(ContentPart::Image(url)),
                            }
                        }
                    }
                    _ => {
                        return Err(
                            "decision message content must be text or input_text/input_image parts"
                                .into(),
                        );
                    }
                }
            }
            finalize_parts(parts)
        }
        _ => return Err("decision input must be text or user messages".into()),
    };
    let mut questions = Vec::new();
    for question in body.questions {
        let (instructions, kind) = match question {
            Decision::Predicate { instructions, .. } => (
                parse_instructions(instructions)?,
                QuestionKind::Options(vec![
                    json!({"value":false,"description":null}),
                    json!({"value":true,"description":null}),
                ]),
            ),
            Decision::Choice {
                instructions,
                choices,
                ..
            } => {
                if !(2..=128).contains(&choices.len()) {
                    return Err("choice requires 2 through 128 choices".into());
                }
                for (index, choice) in choices.iter().enumerate() {
                    if !matches!(choice.value, Value::String(_) | Value::Bool(_))
                        || choices[..index]
                            .iter()
                            .any(|other| other.value == choice.value)
                    {
                        return Err("choice values must be distinct strings or booleans".into());
                    }
                }
                let options = choices
                    .into_iter()
                    .map(|choice| json!({"value":choice.value,"description":choice.description}))
                    .collect();
                (parse_instructions(instructions)?, QuestionKind::Options(options))
            }
            Decision::Score {
                instructions,
                levels,
                ..
            } => {
                if !(2..=10).contains(&levels.len()) {
                    return Err("score requires 2 through 10 levels".into());
                }
                (
                    parse_instructions(instructions)?,
                    QuestionKind::Options(
                        levels
                            .into_iter()
                            .enumerate()
                            .map(|(index, level)| {
                                let description = match level.description {
                                    Some(description) => {
                                        json!({"label":level.label,"description":description})
                                    }
                                    None => json!(level.label),
                                };
                                json!({"value":index,"description":description})
                            })
                            .collect(),
                    ),
                )
            }
            Decision::Box { instructions, .. } => {
                let parsed = parse_instructions(instructions)?;
                if !input.has_images() && !parsed.has_images() {
                    return Err("box questions require at least one image".into());
                }
                (parsed, QuestionKind::Box)
            }
        };
        questions.push(Question { instructions, kind });
    }
    Ok((input, questions))
}

pub(super) fn answer(question: &Value, probabilities: &[f64], mass: f64) -> Value {
    let winner = mode(probabilities);
    let name = &question["name"];
    match question["type"].as_str().unwrap() {
        "predicate" => json!({
            "type": "predicate",
            "name": name,
            "probability": probabilities[1],
        }),
        "choice" => {
            let choices = question["choices"].as_array().unwrap();
            let mut values = Vec::new();
            for (choice, probability) in choices.iter().zip(probabilities) {
                values.push(json!({
                    "value": choice["value"],
                    "probability": probability,
                }));
            }
            json!({
                "type": "choice",
                "name": name,
                "choice": choices[winner]["value"],
                "probabilities": values,
                "confidence": probabilities[winner] * mass,
            })
        }
        "score" => {
            let levels = question["levels"].as_array().unwrap();
            let mut values = Vec::new();
            for (index, (level, probability)) in levels.iter().zip(probabilities).enumerate() {
                values.push(json!({
                    "value": index,
                    "label": level["label"],
                    "probability": probability,
                }));
            }
            let score: f64 = probabilities
                .iter()
                .enumerate()
                .map(|(index, value)| index as f64 * value)
                .sum();
            json!({
                "type": "score",
                "name": name,
                "score": score,
                "probabilities": values,
                "confidence": probabilities[winner] * mass,
            })
        }
        _ => unreachable!(),
    }
}

pub(super) fn usage(tokens: [u64; 4]) -> Value {
    json!({
        "input_tokens": tokens[0],
        "input_tokens_details": {
            "cached_tokens": tokens[1],
            "cache_write_tokens": 0,
        },
        "output_tokens": tokens[2],
        "output_tokens_details": {
            "reasoning_tokens": tokens[3],
        },
        "total_tokens": tokens[0] + tokens[2],
    })
}
