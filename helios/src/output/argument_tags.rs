/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! GLM think envelopes and raw-string/JSON argument tags from the chat template.

use crate::{
    Result,
    output::tagged::{Candidate, RawArguments, ToolDialect, parameter_value, strict_nonstring_raw},
};
use serde_json::Value;
use std::collections::HashSet;

#[cfg(test)]
use crate::output::tagged::{OutputConfig, TaggedOutput};

/// The argument tags that `ArgumentTags::parse` reads. They are markers of the parser that
/// `ToolDialect` does not carry; `OutputPipeline::declared_markers` lists them.
pub(crate) const ARGUMENT_MARKERS: [&str; 4] =
    ["<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"];

pub struct ArgumentTags;
impl ArgumentTags {
    /// True when `rest` begins a well-formed `<arg_key>...</arg_key><arg_value>` pair.
    fn starts_next_argument(rest: &str) -> bool {
        let Some(after_open) = rest.strip_prefix("<arg_key>") else {
            return false;
        };
        let Some(key_end) = after_open.find('<') else {
            return false;
        };
        key_end > 0
            && after_open[key_end..].starts_with("</arg_key>")
            && after_open[key_end + "</arg_key>".len()..]
                .trim_start()
                .starts_with("<arg_value>")
    }

    /// Split a GLM argument value at its closing `</arg_value>` tag. For closed
    /// non-strict calls, track nested `<arg_value>...</arg_value>` pairs and skip
    /// literal `</arg_value>` occurrences inside the value when a later
    /// `</arg_value>` cleanly ends the call or precedes the next `<arg_key>` pair,
    /// without swallowing a subsequent malformed argument that opens `<arg_value>`
    /// or a nested `<tool_call>`. Unclosed EOS recovery and strict calls stop at
    /// the first `</arg_value>`.
    fn split_arg_value_end(value: &str, strict: bool, eos: bool) -> Option<(&str, &str)> {
        const ARG_VALUE_OPEN: &str = "<arg_value>";
        const ARG_VALUE_CLOSE: &str = "</arg_value>";
        if strict || eos {
            return value.split_once(ARG_VALUE_CLOSE);
        }
        let mut first = None;
        let mut prev = 0usize;
        let mut inner_opens = 0usize;
        let mut skipped_outer_close = false;
        for (at, _) in value.match_indices(ARG_VALUE_CLOSE) {
            let segment = &value[prev..at];
            let opens = segment.matches(ARG_VALUE_OPEN).count();
            if skipped_outer_close && opens > 0 {
                return first;
            }
            inner_opens += opens;
            prev = at + ARG_VALUE_CLOSE.len();
            let after = &value[prev..];
            let is_first = first.is_none();
            if is_first {
                first = Some((&value[..at], after));
            }
            let next = after.trim_start();
            if next.starts_with(Self::OPEN) {
                return first;
            }
            // A literal opener cannot extend the scan into the next argument,
            // and a later opener cannot absorb a malformed argument before a valid one.
            if Self::starts_next_argument(next) {
                return if is_first || inner_opens == 0 {
                    Some((&value[..at], after))
                } else {
                    first
                };
            }
            if inner_opens == 0 && next.is_empty() {
                return Some((&value[..at], after));
            }
            if inner_opens > 0 {
                inner_opens -= 1;
            } else {
                skipped_outer_close = true;
            }
        }
        first
    }

    fn parse_body(body: &str, tools: &[Value], eos: bool) -> Result<Candidate> {
        let body = body.trim();
        let split = body.find("<arg_key>").unwrap_or(body.len());
        let name = body[..split].trim();
        let mut rest = &body[split..];
        let (name, function) = crate::output::resolve_tool(tools, name);
        let strict = function.is_some_and(|f| f["strict"].as_bool() == Some(true));
        let malformed = |message: &str| -> Result<Candidate> {
            if strict || eos {
                Err(message.into())
            } else {
                Ok(Candidate::RawContent)
            }
        };
        if name.is_empty() {
            return malformed("tool function name is empty");
        }
        if eos && name.chars().any(|c| c == '<' || c == '>' || c.is_whitespace()) {
            return Err("incomplete GLM tool call".into());
        }
        if eos && strict {
            return Err("incomplete strict GLM tool call".into());
        }
        if eos && rest.trim().is_empty() {
            return Err("incomplete GLM tool call".into());
        }
        let parameters = function.and_then(|function| function.get("parameters"));
        let mut work = super::tagged::SchemaWork::new(parameters);
        let mut arguments = RawArguments::new();
        // Borrow keys from the body instead of searching all prior arguments.
        let mut keys = HashSet::new();
        while !rest.trim().is_empty() {
            let Some(key) = rest.trim_start().strip_prefix("<arg_key>") else {
                return malformed("GLM tool call requires an argument key");
            };
            let Some((key, tail)) = key.split_once("</arg_key>") else {
                return malformed("unterminated GLM argument key");
            };
            if key.is_empty() || key.contains('<') || !keys.insert(key) {
                return malformed("GLM argument names must be nonempty and unique");
            }
            let Some(value) = tail.trim_start().strip_prefix("<arg_value>") else {
                return malformed("GLM argument requires a value tag");
            };
            work.reset_budget();
            let schema = parameters.and_then(|p| super::tagged::lookup_property(p, key, &mut work));
            let Ok(container) =
                super::tagged::container_parameter(value, schema.filter(|_| strict), &mut work)
            else {
                return Ok(Candidate::InJsonString);
            };
            if let Some((parsed, remaining)) = container
                && let Some(next) = remaining.strip_prefix("</arg_value>")
            {
                arguments.insert(key.to_owned(), parsed);
                rest = next;
                continue;
            }
            let Some((value, tail)) = Self::split_arg_value_end(value, strict, eos) else {
                return Ok(Candidate::IncompleteValue);
            };
            if let Some(raw_json) =
                strict_nonstring_raw(value, schema.filter(|_| strict), &mut work)
            {
                arguments.insert(key.to_owned(), raw_json);
            } else {
                arguments
                    .insert_value(key.to_owned(), &parameter_value(value, schema, &mut work)?)?;
            }
            rest = tail;
        }
        Ok(Candidate::Complete(vec![(
            name.to_owned(),
            arguments.to_json_string()?,
        )]))
    }
}
impl ToolDialect for ArgumentTags {
    type State = ();
    const NAME: &'static str = "GLM";
    const TRIM_NEWLINES: bool = false;
    const OPEN: &'static str = "<tool_call>";
    const CLOSE: &'static str = "</tool_call>";
    const RAW_CONTENT_FALLBACK: bool = true;

    fn parse(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        match Self::parse_body(body, tools, false)? {
            Candidate::Complete(calls) => Ok(calls),
            Candidate::InJsonString => Err("incomplete JSON argument".into()),
            Candidate::IncompleteValue => Err("unterminated GLM argument value".into()),
            Candidate::RawContent => Err("malformed GLM tool call".into()),
        }
    }
    fn parse_candidate(body: &str, tools: &[Value]) -> Result<Candidate> {
        Self::parse_body(body, tools, false)
    }
    fn scan_value_end(tail: &str) -> std::result::Result<usize, usize> {
        const CLOSE: &str = "</arg_value>";
        match tail.find(CLOSE) {
            Some(at) => Ok(at + CLOSE.len()),
            None => Err(tail.len() - super::tagged::partial_marker(tail, &[CLOSE])),
        }
    }
    fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        match Self::parse_body(body, tools, true)? {
            Candidate::Complete(calls) => Ok(calls),
            Candidate::InJsonString | Candidate::IncompleteValue | Candidate::RawContent => {
                Err("incomplete GLM tool call".into())
            }
        }
    }
    fn starts_call(text: &str) -> Option<bool> {
        // Calls continue with the function name and an argument key or closing tag;
        // quoted tags followed by prose remain text.
        let text = text.strip_prefix(Self::OPEN).unwrap_or(text).trim_start();
        if text.is_empty() {
            return None;
        }
        let end = text.find(|c: char| c == '<' || c == '>' || c.is_whitespace())?;
        if end == 0 {
            return Some(false);
        }
        let next = text[end..].trim_start();
        if ["<arg_key>", "</tool_call>"]
            .iter()
            .any(|tag| next.starts_with(tag))
        {
            Some(true)
        } else if ["<arg_key>", "</tool_call>"]
            .iter()
            .any(|tag| tag.starts_with(next))
        {
            None
        } else {
            Some(false)
        }
    }
}

#[cfg(test)]
type ArgumentTagOutput = TaggedOutput<ArgumentTags>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        output::{Input, ModelOutput, Termination},
        server::output::Accumulator,
    };
    use serde_json::json;

    fn config() -> OutputConfig {
        OutputConfig {
            structured: false,
            start: crate::output::tagged::OutputStart::Reasoning,
            tools: vec![json!({"type":"function", "function": {
            "name":"run", "parameters":{"type":"object", "properties":{
                "text":{"type":"string"}, "count":{"type":"integer"}, "enabled":{"type":"boolean"},
                "items":{"type":"array"}, "options":{"type":"object"}, "empty":{"type":"null"}
            }}}})],
        }
    }

    #[test]
    fn declared_markers_are_the_tags_the_parser_reads() {
        let [key, key_end, value, value_end] = ARGUMENT_MARKERS;
        let parsed = ArgumentTags::parse(
            &format!("run{key}text{key_end}{value}hello{value_end}"),
            &config().tools,
        )
        .unwrap();
        assert_eq!(
            parsed,
            [("run".to_owned(), r#"{"text":"hello"}"#.to_owned())]
        );
        let syntax = serde_json::from_str::<crate::model::PreparedContract>(include_str!(
            "../../tests/support/contracts/glm53.json"
        ))
        .unwrap()
        .frontend;
        let declared = crate::output::OutputPipeline::declared_markers(&syntax);
        assert!(
            ARGUMENT_MARKERS.iter().all(|tag| declared.contains(tag)),
            "{declared:?}"
        );
    }

    #[test]
    fn split_streams_preserve_reasoning_and_decode_typed_tool_arguments() {
        let text = "\nreason α\n</think>\nAnswer\n<tool_call>run<arg_key>text</arg_key><arg_value>\nhello α\n</arg_value><arg_key>count</arg_key><arg_value>2</arg_value><arg_key>enabled</arg_key><arg_value>true</arg_value><arg_key>items</arg_key><arg_value>[1,2]</arg_value><arg_key>options</arg_key><arg_value>{\"x\":1}</arg_value><arg_key>empty</arg_key><arg_value>null</arg_value></tool_call><tool_call>run</tool_call>\nend";
        for boundary in text
            .char_indices()
            .map(|(index, _)| index)
            .chain([text.len()])
        {
            let mut parser = ArgumentTagOutput::new(config());
            let mut output = Accumulator::new("test".into());
            output
                .apply(parser.push(Input::Text(&text[..boundary])).unwrap())
                .unwrap();
            output
                .apply(parser.push(Input::Text(&text[boundary..])).unwrap())
                .unwrap();
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["reasoning_content"], "\nreason α\n");
            assert_eq!(message["content"], "\nAnswer\n\nend");
            let calls = message["tool_calls"].as_array().unwrap();
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[0]["function"]["name"], "run");
            let arguments: Value =
                serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(
                arguments,
                json!({"text":"\nhello α\n", "count":2, "enabled":true, "items":[1,2], "options":{"x":1}, "empty":null})
            );
            assert_eq!(calls[1]["function"]["arguments"], "{}");
        }
    }

    #[test]
    fn malformed_calls_fail() {
        for body in [
            "",
            "run<arg_key></arg_key><arg_value>x</arg_value>",
            "run<arg_key>text</arg_key><arg_value>a</arg_value><arg_key>text</arg_key><arg_value>b</arg_value>",
            "run<arg_key>text</arg_key><arg_value>a</arg_value><arg_key></arg_key><arg_value>b</arg_value>",
            "run<arg_key>text</arg_key><arg_value>a</arg_value><arg_key>bad<arg_value>b</arg_value>",
            "run<arg_key>text</arg_key><arg_value>a</arg_value>GARBAGE<arg_value>b</arg_value>",
            "run<arg_key>text</arg_key><arg_value>unfinished",
            "run<arg_key>x</arg_key>text",
        ] {
            assert!(
                ArgumentTags::parse(body, &config().tools).is_err(),
                "{body}"
            );
        }
    }

    #[test]
    fn invalid_type_declarations_fail_unless_a_valid_branch_matches() {
        let tools = vec![json!({"type":"function", "function": {
        "name":"run", "parameters":{"type":"object", "properties":{
            "bad":{"type":42}, "union":{"anyOf":[{"type":42}]},
            "mixed":{"oneOf":[{"type":42},{"type":"integer"}]}
        }}}})];
        let call = |key: &str, value: &str| {
            ArgumentTags::parse(
                &format!("run<arg_key>{key}</arg_key><arg_value>{value}</arg_value>"),
                &tools,
            )
        };
        for (key, value) in [("bad", "123"), ("union", "123"), ("mixed", "two")] {
            assert!(call(key, value).is_err(), "{key}={value}");
        }
        assert_eq!(call("mixed", "123").unwrap()[0].1, "{\"mixed\":123}");
    }

    #[test]
    fn non_strict_schema_errors_do_not_become_content() {
        let mut cfg = config();
        cfg.tools[0]["function"]["parameters"]["properties"]["bad"] = json!({"type": 42});
        let mut parser = ArgumentTagOutput::new(cfg);
        let error = parser
            .push(Input::Text(
                "</think><tool_call>run<arg_key>bad</arg_key><arg_value>123</arg_value></tool_call>",
            ))
            .unwrap_err();
        assert!(
            error.to_string().contains("invalid tool parameter type declaration"),
            "{error}"
        );
    }

    #[test]
    fn mismatched_argument_types_retain_generated_values_without_coercion() {
        let tools = vec![json!({"type":"function", "function": {
        "name":"run", "parameters":{"type":"object", "properties":{
            "count":{"type":"integer"}, "enabled":{"type":"boolean"},
            "items":{"type":"array"}, "choice":{"anyOf":[{"type":"integer"},{"type":"null"}]},
            "listed":{"anyOf":[{"type":"object"},{"type":"string"}]}
        }}}})];
        let text = "</think><tool_call>run<arg_key>enabled</arg_key><arg_value>\"true\"</arg_value><arg_key>count</arg_key><arg_value>two</arg_value><arg_key>items</arg_key><arg_value>2.5</arg_value><arg_key>choice</arg_key><arg_value>false</arg_value><arg_key>listed</arg_key><arg_value>3</arg_value></tool_call>";
        for split in text.char_indices().map(|(at, _)| at) {
            let mut parser = ArgumentTagOutput::new(OutputConfig {
                tools: tools.clone(),
                ..config()
            });
            let mut output = Accumulator::new("test".into());
            for part in [&text[..split], &text[split..]] {
                output
                    .apply(parser.push(Input::Text(part)).unwrap())
                    .unwrap();
            }
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            let arguments: Value = serde_json::from_str(
                message["tool_calls"][0]["function"]["arguments"]
                    .as_str()
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(
                arguments,
                json!({"enabled":"true", "count":"two", "items":2.5, "choice":false, "listed":"3"}),
                "split {split}"
            );
        }
    }

    #[test]
    fn prose_tool_tag_mentions_remain_answer_text() {
        let call = "<tool_call>run<arg_key>text</arg_key><arg_value>x</arg_value></tool_call>";
        for (text, content, calls) in [
            (
                "</think>The `<tool_call>` tag wraps calls. END".to_owned(),
                "The `<tool_call>` tag wraps calls. END",
                0,
            ),
            (
                "</think>Write <tool_call> or `<tool_call>run` literally.".to_owned(),
                "Write <tool_call> or `<tool_call>run` literally.",
                0,
            ),
            (
                format!("</think>Quote `<tool_call>` here.\n{call}"),
                "Quote `<tool_call>` here.\n",
                1,
            ),
        ] {
            for split in text.char_indices().map(|(at, _)| at) {
                let mut parser = ArgumentTagOutput::new(config());
                let mut output = Accumulator::new("test".into());
                for part in [&text[..split], &text[split..]] {
                    output
                        .apply(parser.push(Input::Text(part)).unwrap())
                        .unwrap();
                }
                output
                    .apply(parser.finish(Termination::Eos).unwrap())
                    .unwrap();
                assert_eq!(parser.consumed_bytes(), text.len(), "{text:?} split {split}");
                output.finish().unwrap();
                let message = output.message();
                assert_eq!(message["content"], content, "{text:?} at {split}");
                let tools = message["tool_calls"]
                    .as_array()
                    .map_or(&[][..], Vec::as_slice);
                assert_eq!(tools.len(), calls, "{text:?} at {split}");
                if let Some(tool) = tools.first() {
                    assert_eq!(tool["function"]["name"], "run");
                    assert_eq!(tool["function"]["arguments"], "{\"text\":\"x\"}");
                }
            }
        }
    }

    #[test]
    fn truncation_and_structured_output_keep_protocol_semantics() {
        let mut parser = ArgumentTagOutput::new(config());
        parser
            .push(Input::Text("</think><tool_call>run<arg_key>text</arg_key>"))
            .unwrap();
        assert!(parser.finish(Termination::OutputLimit).unwrap().is_empty());
        let mut parser = ArgumentTagOutput::new(OutputConfig {
            structured: true,
            start: crate::output::tagged::OutputStart::Content,
            ..config()
        });
        assert_eq!(
            parser
                .push(Input::Text("<think>{\"x\":1}</think>"))
                .unwrap(),
            vec![crate::output::Event::Content(
                "<think>{\"x\":1}</think>".into()
            )]
        );
    }

    #[test]
    fn structured_output_rejects_malformed_non_strict_calls() {
        let mut parser = ArgumentTagOutput::new(OutputConfig {
            structured: true,
            ..config()
        });
        let prefix = "</think><tool_call>run<arg_key>text</arg_key>";
        assert!(parser.push(Input::Text(prefix)).unwrap().is_empty());
        assert_eq!(parser.consumed_bytes(), prefix.len());
        assert!(parser.push(Input::Text("bad</tool_call>{}")).is_err());
        assert!(parser.content_spans().is_empty());
    }

    fn implicit_reasoning_end() -> crate::model::contract::ReasoningParser {
        crate::model::contract::ReasoningParser {
            kind: crate::model::contract::ReasoningParserKind::ThinkTags,
            open: "<think>".into(),
            close: "</think>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec!["<tool_call>".into()],
        }
    }

    #[test]
    fn split_tool_opener_keeps_the_reasoning_watermark_monotonic() {
        let mut parser = ArgumentTagOutput::new(config())
            .with_reasoning(Some(&implicit_reasoning_end()), &[]);
        let start = "Need to run.".len();
        for part in ["Need to run.<tool_", "call>run", "<arg_key>"] {
            parser.push(Input::Text(part)).unwrap();
            assert_eq!(parser.consumed_bytes(), start, "{part}");
        }
        let raw = "<tool_call>run<arg_key>text</arg_key>bad</tool_call>";
        let end = start + raw.len();
        assert_eq!(
            parser
                .push(Input::Text("text</arg_key>bad</tool_call>"))
                .unwrap(),
            [crate::output::Event::Content(raw.into())]
        );
        assert_eq!(parser.content_spans(), [Some(start..end)]);
        assert_eq!(parser.consumed_bytes(), end);
    }

    #[test]
    fn unclosed_eos_calls_recover_complete_arguments_across_every_utf8_split() {
        let cases: &[(&str, crate::output::tagged::OutputStart, Option<&str>, Option<&str>, &[(&str, Value)])] = &[
            (
                "\nreason α\n</think><tool_call>run<arg_key>text</arg_key><arg_value>\nhello α\n</arg_value><arg_key>count</arg_key><arg_value>2</arg_value><arg_key>enabled</arg_key><arg_value>true</arg_value><arg_key>items</arg_key><arg_value>[1,2]</arg_value><arg_key>options</arg_key><arg_value>{\"x\":1}</arg_value><arg_key>empty</arg_key><arg_value>null</arg_value>",
                crate::output::tagged::OutputStart::Reasoning,
                Some("\nreason α\n"),
                None,
                &[(
                    "run",
                    json!({"text":"\nhello α\n", "count":2, "enabled":true, "items":[1,2], "options":{"x":1}, "empty":null}),
                )],
            ),
            (
                "</think>\nChecking.\n<tool_call>run\n<arg_key>text</arg_key>\n<arg_value></arg_value>\n",
                crate::output::tagged::OutputStart::Reasoning,
                None,
                Some("\nChecking.\n"),
                &[("run", json!({"text":""}))],
            ),
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value>literal <arg_key>k</arg_key> value</arg_value>",
                crate::output::tagged::OutputStart::Reasoning,
                None,
                None,
                &[("run", json!({"text":"literal <arg_key>k</arg_key> value"}))],
            ),
            (
                "</think><tool_call>undeclared_fn<arg_key>count</arg_key><arg_value>7</arg_value>",
                crate::output::tagged::OutputStart::Reasoning,
                None,
                None,
                &[("undeclared_fn", json!({"count":"7"}))],
            ),
            (
                "</think>First.\n<tool_call>run<arg_key>count</arg_key><arg_value>1</arg_value></tool_call>\nSecond.\n<tool_call>run<arg_key>count</arg_key><arg_value>2</arg_value>",
                crate::output::tagged::OutputStart::Reasoning,
                None,
                Some("First.\n\nSecond.\n"),
                &[
                    ("run", json!({"count":1})),
                    ("run", json!({"count":2})),
                ],
            ),
            (
                "run<arg_key>text</arg_key><arg_value>prefilled</arg_value>\n",
                crate::output::tagged::OutputStart::ToolBody,
                None,
                None,
                &[("run", json!({"text":"prefilled"}))],
            ),
        ];
        for &(text, start, reasoning, content, expected_calls) in cases {
            for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
                let mut parser = ArgumentTagOutput::new(OutputConfig { start, ..config() });
                let mut output = Accumulator::new("eos".into());
                for part in [&text[..split], &text[split..]] {
                    output
                        .apply(parser.push(Input::Text(part)).unwrap())
                        .unwrap();
                }
                output
                    .apply(parser.finish(Termination::Eos).unwrap())
                    .unwrap();
                assert_eq!(parser.consumed_bytes(), text.len(), "{text:?} split {split}");
                output.finish().unwrap();
                let message = output.message();
                assert_eq!(
                    message.get("reasoning_content").and_then(Value::as_str),
                    reasoning,
                    "{text:?} split {split}"
                );
                assert_eq!(
                    message.get("content").and_then(Value::as_str),
                    content,
                    "{text:?} split {split}"
                );
                let calls = message["tool_calls"].as_array().unwrap();
                assert_eq!(calls.len(), expected_calls.len(), "{text:?} split {split}");
                for (index, ((name, expected_args), call)) in
                    expected_calls.iter().zip(calls.iter()).enumerate()
                {
                    assert_eq!(call["function"]["name"], *name, "{text:?} split {split}");
                    let args: Value =
                        serde_json::from_str(call["function"]["arguments"].as_str().unwrap())
                            .unwrap();
                    assert_eq!(&args, expected_args, "{text:?} split {split} call {index}");
                }
            }
        }
        // Implicit reasoning end when `<tool_call>` is declared as a terminal marker.
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(crate::model::contract::ToolParser {
            kind: crate::model::contract::ToolParserKind::GlmArgumentTags,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        syntax.reasoning = Some(implicit_reasoning_end());
        let implicit = "Need to run.<tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value>";
        for split in implicit.char_indices().map(|(at, _)| at) {
            let mut parser = crate::output::OutputPipeline::new(crate::output::OutputConfig {
                syntax: syntax.clone(),
                control_tokens: vec![],
                content: config(),
                structured_allows_tools: false,
            });
            let mut output = Accumulator::new("implicit".into());
            for part in [&implicit[..split], &implicit[split..]] {
                output
                    .apply(parser.push(Input::Text(part)).unwrap())
                    .unwrap();
            }
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["reasoning_content"], "Need to run.", "split {split}");
            assert_eq!(message["tool_calls"][0]["function"]["name"], "run");
            assert_eq!(
                message["tool_calls"][0]["function"]["arguments"],
                r#"{"text":"ok"}"#
            );
        }
        // Undecided opener during implicit reasoning end still errors and never fabricates.
        let mut parser = crate::output::OutputPipeline::new(crate::output::OutputConfig {
            syntax,
            control_tokens: vec![],
            content: config(),
            structured_allows_tools: false,
        });
        parser
            .push(Input::Text("Need to run.<tool_call>run"))
            .unwrap();
        assert!(parser.finish(Termination::Eos).is_err());
    }

    #[test]
    fn unclosed_eos_calls_reject_incomplete_truncated_strict_and_undecided_inputs() {
        for incomplete in [
            "</think><tool_call>",
            "</think><tool_call>   ",
            "</think><tool_call>run",
            "</think><tool_call>run   ",
            "</think><tool_call>run<arg",
            "</think><tool_call>run</tool",
            "</think>Write <tool_call>run",
            "</think><tool_call>run<arg_key>text</arg_key>",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>unfinished",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value></tool",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value>trailing",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value><arg_key>count",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value><arg_key>count</arg_key><arg_value>2",
            "</think><tool_call>run<arg_key></arg_key><arg_value>a</arg_value>",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>a</arg_value><arg_key>text</arg_key><arg_value>b</arg_value>",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>a</arg_value><tool_call>run<arg_key>text</arg_key><arg_value>b</arg_value>",
        ] {
            for split in incomplete.char_indices().map(|(at, _)| at) {
                let mut parser = ArgumentTagOutput::new(config());
                let pushed = parser
                    .push(Input::Text(&incomplete[..split]))
                    .and_then(|_| parser.push(Input::Text(&incomplete[split..])));
                assert!(
                    pushed.is_err() || parser.finish(Termination::Eos).is_err(),
                    "{incomplete:?} at split {split}"
                );
            }
        }
        // OutputStart::ToolBody rejects bare or malformed function names at EOS.
        for body in [
            "run",
            "run<arg",
            "bad name<arg_key>text</arg_key><arg_value>x</arg_value>",
            "bad<name<arg_key>text</arg_key><arg_value>x</arg_value>",
            "bad>name<arg_key>text</arg_key><arg_value>x</arg_value>",
        ] {
            let mut parser = ArgumentTagOutput::new(OutputConfig {
                start: crate::output::tagged::OutputStart::ToolBody,
                ..config()
            });
            parser.push(Input::Text(body)).unwrap();
            assert!(parser.finish(Termination::Eos).is_err(), "{body:?}");
        }
        // Strict tools still require explicit `</tool_call>` at EOS while non-strict siblings recover.
        let mixed_tools = vec![
            json!({"type":"function", "function": {
                "name":"strict_run", "strict":true,
                "parameters":{"type":"object", "additionalProperties":false, "required":["text"],
                    "properties":{"text":{"type":"string"}}}
            }}),
            json!({"type":"function", "function": {
                "name":"loose_run",
                "parameters":{"type":"object", "properties":{"text":{"type":"string"}}}
            }}),
        ];
        let mut strict_parser = ArgumentTagOutput::new(OutputConfig {
            tools: mixed_tools.clone(),
            ..config()
        });
        strict_parser
            .push(Input::Text(
                "</think><tool_call>strict_run<arg_key>text</arg_key><arg_value>ok</arg_value>",
            ))
            .unwrap();
        assert!(strict_parser.finish(Termination::Eos).is_err());

        let mut loose_parser = ArgumentTagOutput::new(OutputConfig {
            tools: mixed_tools,
            ..config()
        });
        loose_parser
            .push(Input::Text(
                "</think><tool_call>loose_run<arg_key>text</arg_key><arg_value>ok</arg_value>",
            ))
            .unwrap();
        let events = loose_parser.finish(Termination::Eos).unwrap();
        assert_eq!(
            events,
            vec![
                crate::output::Event::ToolBegin {
                    index: 0,
                    name: "loose_run".into(),
                    id: None,
                },
                crate::output::Event::ToolArguments {
                    index: 0,
                    text: r#"{"text":"ok"}"#.into(),
                },
                crate::output::Event::ToolEnd { index: 0 },
            ]
        );
        // Non-EOS termination causes always omit unclosed calls, even when arguments are closed.
        for cause in [
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::Cancelled,
            Termination::ExecutionError,
        ] {
            let mut parser = ArgumentTagOutput::new(config());
            parser
                .push(Input::Text(
                    "</think><tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value>",
                ))
                .unwrap();
            assert!(parser.finish(cause).unwrap().is_empty(), "{cause:?}");
        }
    }

    #[test]
    fn starts_call_is_prefix_monotonic_and_never_confirms_bare_names() {
        const TOKENS: [&str; 10] = [
            "run",
            " ",
            "\n",
            "<arg_key>",
            "</tool_call>",
            "<arg",
            "</tool",
            "<",
            ">",
            "α",
        ];
        // Exhaustively check all 1..=3 token sequences after `<tool_call>` at every
        // UTF-8 prefix/extension boundary pair.
        let mut samples = Vec::new();
        for &a in &TOKENS {
            samples.push(format!("<tool_call>{a}"));
            for &b in &TOKENS {
                samples.push(format!("<tool_call>{a}{b}"));
                for &c in &TOKENS {
                    samples.push(format!("<tool_call>{a}{b}{c}"));
                }
            }
        }
        let (mut saw_true, mut saw_false, mut saw_none) = (false, false, false);
        for full in &samples {
            let mut prev: Option<bool> = None;
            for (at, _) in full.char_indices().chain([(full.len(), '\0')]) {
                if at < ArgumentTags::OPEN.len() {
                    continue;
                }
                let prefix = &full[..at];
                let decision = ArgumentTags::starts_call(prefix);
                match decision {
                    Some(true) => saw_true = true,
                    Some(false) => saw_false = true,
                    None => saw_none = true,
                }
                if let Some(settled) = prev {
                    assert_eq!(
                        decision,
                        Some(settled),
                        "non-monotonic starts_call transition on {full:?} at {at} ({prefix:?})"
                    );
                }
                if !prefix.contains("<arg_key>") && !prefix.contains("</tool_call>") {
                    assert_ne!(
                        decision,
                        Some(true),
                        "confirmed without delimiter on {prefix:?}"
                    );
                }
                prev = prev.or(decision);
            }
        }
        assert!(saw_true && saw_false && saw_none);
    }

    #[test]
    fn unconstrained_and_union_schemas_preserve_json_values() {
        let tools = [json!({
            "type": "function",
            "function": {
                "name": "apply_filters",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filters": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "column": {"type": "string"},
                                    "value": {}
                                }
                            }
                        },
                        "any_val": {},
                        "described": {"description": "Any value"},
                        "str_or_any": {"anyOf": [{"type": "string"}, {}]},
                        "str_or_arr": {"anyOf": [{"type": "string"}, {"type": "array"}]},
                        "type_list": {"type": ["string", "array"]},
                        "all_str": {"allOf": [{"description": "text"}, {"type": "string"}]},
                        "str_enum": {"enum": ["1", "2"]},
                        "str_const": {"const": "1"},
                        "plain": {}
                    },
                    "additionalProperties": true
                }
            }
        })];
        let body = concat!(
            "apply_filters",
            "<arg_key>filters</arg_key><arg_value>[{\"column\":\"name\",\"value\":[\"user_input\"]}]</arg_value>",
            "<arg_key>any_val</arg_key><arg_value>[\"user_input\"]</arg_value>",
            "<arg_key>described</arg_key><arg_value>{\"k\":1}</arg_value>",
            "<arg_key>str_or_any</arg_key><arg_value>[1,2]</arg_value>",
            "<arg_key>str_or_arr</arg_key><arg_value>[\"a\"]</arg_value>",
            "<arg_key>type_list</arg_key><arg_value>[\"b\"]</arg_value>",
            "<arg_key>all_str</arg_key><arg_value>[1,2]</arg_value>",
            "<arg_key>str_enum</arg_key><arg_value>1</arg_value>",
            "<arg_key>str_const</arg_key><arg_value>1</arg_value>",
            "<arg_key>plain</arg_key><arg_value>plain text</arg_value>",
            "<arg_key>extra</arg_key><arg_value>[\"from_additional\"]</arg_value>"
        );
        let calls = ArgumentTags::parse(body, &tools).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].1).unwrap(),
            json!({
                "filters": [{"column": "name", "value": ["user_input"]}],
                "any_val": ["user_input"],
                "described": {"k": 1},
                "str_or_any": [1, 2],
                "str_or_arr": ["a"],
                "type_list": ["b"],
                "all_str": "[1,2]",
                "str_enum": "1",
                "str_const": "1",
                "plain": "plain text",
                "extra": ["from_additional"]
            })
        );
    }

    #[test]
    fn literal_closing_tool_tag_inside_argument_values_parses_across_every_split() {
        let cases: &[(&str, &[(&str, Value)])] = &[
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value>grep </tool_call> pattern</arg_value></tool_call>",
                &[("run", json!({"text": "grep </tool_call> pattern"}))],
            ),
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value></tool_call></arg_value></tool_call>",
                &[("run", json!({"text": "</tool_call>"}))],
            ),
            (
                r#"</think><tool_call>run<arg_key>text</arg_key><arg_value>match "</tool_call>" and '</tool_call>'</arg_value></tool_call>"#,
                &[(
                    "run",
                    json!({"text": r#"match "</tool_call>" and '</tool_call>'"#}),
                )],
            ),
            (
                r#"</think><tool_call>run<arg_key>count</arg_key><arg_value>3</arg_value><arg_key>options</arg_key><arg_value>{"end":"</tool_call>"}</arg_value><arg_key>text</arg_key><arg_value>after </tool_call> end</arg_value></tool_call>"#,
                &[(
                    "run",
                    json!({"count": 3, "options": {"end": "</tool_call>"}, "text": "after </tool_call> end"}),
                )],
            ),
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value>a</tool_call>b</arg_value></tool_call><tool_call>run<arg_key>count</arg_key><arg_value>2</arg_value></tool_call>",
                &[
                    ("run", json!({"text": "a</tool_call>b"})),
                    ("run", json!({"count": 2})),
                ],
            ),
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value>a</tool_call>b</arg_value>",
                &[("run", json!({"text": "a</tool_call>b"}))],
            ),
        ];
        for &(text, expected_calls) in cases {
            for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
                let mut parser = ArgumentTagOutput::new(config());
                let mut output = Accumulator::new("literal-close".into());
                for part in [&text[..split], &text[split..]] {
                    output
                        .apply(parser.push(Input::Text(part)).unwrap())
                        .unwrap();
                }
                output
                    .apply(parser.finish(Termination::Eos).unwrap())
                    .unwrap();
                assert_eq!(parser.consumed_bytes(), text.len(), "{text:?} split {split}");
                output.finish().unwrap();
                let message = output.message();
                let calls = message["tool_calls"].as_array().unwrap();
                assert_eq!(calls.len(), expected_calls.len(), "{text:?} split {split}");
                for ((name, expected_args), call) in expected_calls.iter().zip(calls.iter()) {
                    assert_eq!(call["function"]["name"], *name, "{text:?} split {split}");
                    let args: Value =
                        serde_json::from_str(call["function"]["arguments"].as_str().unwrap())
                            .unwrap();
                    assert_eq!(&args, expected_args, "{text:?} split {split}");
                }
            }
        }

        // Unterminated `<arg_value>` followed by `</tool_call>` and EOS still fails.
        let unterminated = "</think><tool_call>run<arg_key>text</arg_key><arg_value>unfinished</tool_call>";
        for split in unterminated.char_indices().map(|(at, _)| at) {
            let mut parser = ArgumentTagOutput::new(config());
            let pushed = parser
                .push(Input::Text(&unterminated[..split]))
                .and_then(|_| parser.push(Input::Text(&unterminated[split..])));
            assert!(
                pushed.is_err() || parser.finish(Termination::Eos).is_err(),
                "{unterminated:?} split {split}"
            );
        }

        // Strict tool with literal `</tool_call>` succeeds when closed, fails when outer `</tool_call>` is missing at EOS.
        let strict_tools = vec![json!({"type":"function", "function": {
            "name":"strict_run", "strict":true,
            "parameters":{"type":"object", "additionalProperties":false, "required":["text"],
                "properties":{"text":{"type":"string"}}}
        }})];
        let strict_closed =
            "</think><tool_call>strict_run<arg_key>text</arg_key><arg_value>a</tool_call>b</arg_value></tool_call>";
        let mut parser = ArgumentTagOutput::new(OutputConfig {
            tools: strict_tools.clone(),
            ..config()
        });
        let mut output = Accumulator::new("strict-closed".into());
        output
            .apply(parser.push(Input::Text(strict_closed)).unwrap())
            .unwrap();
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        assert_eq!(
            output.message()["tool_calls"][0]["function"]["arguments"],
            r#"{"text":"a</tool_call>b"}"#
        );

        let mut parser = ArgumentTagOutput::new(OutputConfig {
            tools: strict_tools,
            ..config()
        });
        parser
            .push(Input::Text(
                "</think><tool_call>strict_run<arg_key>text</arg_key><arg_value>a</tool_call>b</arg_value>",
            ))
            .unwrap();
        assert!(parser.finish(Termination::Eos).is_err());

        // Single-character streaming handles literal `</tool_call>` inside `<arg_value>`.
        let single_char_case =
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>grep </tool_call> α</arg_value></tool_call>";
        let mut parser = ArgumentTagOutput::new(config());
        let mut output = Accumulator::new("char-by-char".into());
        let mut char_buf = [0u8; 4];
        for ch in single_char_case.chars() {
            let s = ch.encode_utf8(&mut char_buf);
            output.apply(parser.push(Input::Text(s)).unwrap()).unwrap();
        }
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        assert_eq!(
            output.message()["tool_calls"][0]["function"]["arguments"],
            r#"{"text":"grep </tool_call> α"}"#
        );

        // Non-EOS termination omits an incomplete call buffered past an inner `</tool_call>`.
        for cause in [
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::Cancelled,
            Termination::ExecutionError,
        ] {
            let mut parser = ArgumentTagOutput::new(config());
            parser
                .push(Input::Text(
                    "</think><tool_call>run<arg_key>text</arg_key><arg_value>grep </tool_call> cut",
                ))
                .unwrap();
            assert!(parser.finish(cause).unwrap().is_empty(), "{cause:?}");
        }

        // Many literal `</tool_call>` markers inside one `<arg_value>` scan linearly without quadratic reparsing.
        let repeated = "</tool_call>".repeat(40_000);
        let large = format!(
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>{repeated}</arg_value></tool_call>"
        );
        let mut parser = ArgumentTagOutput::new(config());
        let mut output = Accumulator::new("linear-scan".into());
        for chunk in large.as_bytes().chunks(4096) {
            let s = std::str::from_utf8(chunk).unwrap();
            output.apply(parser.push(Input::Text(s)).unwrap()).unwrap();
        }
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        let args: Value = serde_json::from_str(
            output.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(args["text"].as_str().unwrap(), repeated);
    }

    #[test]
    fn local_schema_refs_guide_scalar_and_strict_glm_arguments() {
        let tools = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "run",
                    "parameters": {
                        "$defs": {
                            "Zip": {"type": "string"},
                            "AliasZip": {"$ref": "#/$defs/Zip"},
                            "Count": {"type": "integer"},
                            "Loop": {"$ref": "#/$defs/Loop"}
                        },
                        "type": "object",
                        "properties": {
                            "zip": {"$ref": "#/$defs/Zip"},
                            "alias": {"$ref": "#/$defs/AliasZip"},
                            "count": {"anyOf": [{"$ref": "#/$defs/Count"}, {"type": "null"}]},
                            "loop": {"$ref": "#/$defs/Loop"}
                        }
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "strict_run",
                    "strict": true,
                    "parameters": {
                        "$defs": {
                            "BigInt": {"type": "integer"},
                            "Payload": {
                                "type": "object",
                                "additionalProperties": false,
                                "required": ["text"],
                                "properties": {"text": {"type": "string"}}
                            }
                        },
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["big", "payload"],
                        "properties": {
                            "big": {"$ref": "#/$defs/BigInt"},
                            "payload": {"anyOf": [{"$ref": "#/$defs/Payload"}, {"type": "null"}]}
                        }
                    }
                }
            }),
        ];

        let parsed = ArgumentTags::parse(
            "run<arg_key>zip</arg_key><arg_value>12345</arg_value>\
<arg_key>alias</arg_key><arg_value>true</arg_value>\
<arg_key>count</arg_key><arg_value>42</arg_value>\
<arg_key>loop</arg_key><arg_value>99</arg_value>",
            &tools,
        )
        .unwrap();
        let args: Value = serde_json::from_str(&parsed[0].1).unwrap();
        assert_eq!(
            args,
            json!({"zip": "12345", "alias": "true", "count": 42, "loop": 99})
        );

        let mut parser = ArgumentTagOutput::new(OutputConfig { tools, ..config() });
        let mut output = Accumulator::new("glm-strict-ref".into());
        output
            .apply(
                parser
                    .push(Input::Text(
                        "</think><tool_call>strict_run\
<arg_key>big</arg_key><arg_value>123456789012345678901234567890</arg_value>\
<arg_key>payload</arg_key><arg_value>{\"text\":\"a</arg_value>b</tool_call>c\"}</arg_value>\
</tool_call>",
                    ))
                    .unwrap(),
            )
            .unwrap();
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        assert_eq!(
            output.message()["tool_calls"][0]["function"]["arguments"],
            r#"{"big":123456789012345678901234567890,"payload":{"text":"a</arg_value>b</tool_call>c"}}"#
        );

        // Parameter-order independence: a budget-exhausting parameter placed first does not
        // poison subsequent non-strict, undeclared, or strict parameters.
        let exhaust_branches: Vec<Value> = (0..(crate::output::tagged::MAX_SCHEMA_WORK + 64))
            .map(|_| json!({"type": "string"}))
            .collect();
        let order_tools = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "order_run",
                    "parameters": {
                        "$defs": {
                            "Zip": {"type": "string"},
                            "Count": {"type": "integer"}
                        },
                        "type": "object",
                        "properties": {
                            "exhaust": {"anyOf": exhaust_branches.clone()},
                            "zip": {"$ref": "#/$defs/Zip"},
                            "count": {"anyOf": [{"$ref": "#/$defs/Count"}, {"type": "null"}]}
                        }
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "strict_order_run",
                    "strict": true,
                    "parameters": {
                        "$defs": {
                            "BigInt": {"type": "integer"},
                            "Payload": {
                                "type": "object",
                                "additionalProperties": false,
                                "required": ["text"],
                                "properties": {"text": {"type": "string"}}
                            }
                        },
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["exhaust", "big", "payload"],
                        "properties": {
                            "exhaust": {"anyOf": exhaust_branches},
                            "big": {"$ref": "#/$defs/BigInt"},
                            "payload": {"anyOf": [{"$ref": "#/$defs/Payload"}, {"type": "null"}]}
                        }
                    }
                }
            }),
        ];
        let ordered = ArgumentTags::parse(
            "order_run<arg_key>exhaust</arg_key><arg_value>999</arg_value>\
<arg_key>zip</arg_key><arg_value>12345</arg_value>\
<arg_key>count</arg_key><arg_value>42</arg_value>\
<arg_key>extra</arg_key><arg_value>77</arg_value>",
            &order_tools,
        )
        .unwrap();
        let ordered_args: Value = serde_json::from_str(&ordered[0].1).unwrap();
        assert_eq!(
            ordered_args,
            json!({"exhaust": 999, "zip": "12345", "count": 42, "extra": "77"})
        );

        let mut strict_parser = ArgumentTagOutput::new(OutputConfig {
            tools: order_tools,
            ..config()
        });
        let mut strict_output = Accumulator::new("glm-strict-isolated-budget".into());
        strict_output
            .apply(
                strict_parser
                    .push(Input::Text(
                        "</think><tool_call>strict_order_run\
<arg_key>exhaust</arg_key><arg_value>42</arg_value>\
<arg_key>big</arg_key><arg_value>123456789012345678901234567890</arg_value>\
<arg_key>payload</arg_key><arg_value>{\"text\":\"a</arg_value>b</tool_call>c\"}</arg_value>\
</tool_call>",
                    ))
                    .unwrap(),
            )
            .unwrap();
        strict_output
            .apply(strict_parser.finish(Termination::Eos).unwrap())
            .unwrap();
        strict_output.finish().unwrap();
        assert_eq!(
            strict_output.message()["tool_calls"][0]["function"]["arguments"],
            r#"{"exhaust":42,"big":123456789012345678901234567890,"payload":{"text":"a</arg_value>b</tool_call>c"}}"#
        );
    }

    #[test]
    fn non_strict_malformed_closed_calls_degrade_to_content_and_keep_streaming() {
        let cases: &[(&str, &str, &[(&str, Value)])] = &[
            (
                "</think>Before.<tool_call>run<arg_key>text</arg_key>missing value tag</tool_call>After.",
                "Before.<tool_call>run<arg_key>text</arg_key>missing value tag</tool_call>After.",
                &[],
            ),
            (
                "</think>Intro.<tool_call>run<arg_key>text</arg_key></tool_call><tool_call>run<arg_key>count</arg_key><arg_value>7</arg_value></tool_call>Tail.",
                "Intro.<tool_call>run<arg_key>text</arg_key></tool_call>Tail.",
                &[("run", json!({"count": 7}))],
            ),
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value>a</arg_value><arg_key>text</arg_key><arg_value>b</arg_value></tool_call>ok",
                "<tool_call>run<arg_key>text</arg_key><arg_value>a</arg_value><arg_key>text</arg_key><arg_value>b</arg_value></tool_call>ok",
                &[],
            ),
            // Valid 1st argument followed by malformed 2nd argument opening `<arg_value>` must
            // degrade rather than swallowing the malformed 2nd argument into argument 1.
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value>a</arg_value><arg_key></arg_key><arg_value>b</arg_value></tool_call>ok",
                "<tool_call>run<arg_key>text</arg_key><arg_value>a</arg_value><arg_key></arg_key><arg_value>b</arg_value></tool_call>ok",
                &[],
            ),
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value>a</arg_value><arg_key>bad<arg_value>b</arg_value></tool_call>ok",
                "<tool_call>run<arg_key>text</arg_key><arg_value>a</arg_value><arg_key>bad<arg_value>b</arg_value></tool_call>ok",
                &[],
            ),
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value>a</arg_value>GARBAGE<arg_value>b</arg_value></tool_call>ok",
                "<tool_call>run<arg_key>text</arg_key><arg_value>a</arg_value>GARBAGE<arg_value>b</arg_value></tool_call>ok",
                &[],
            ),
        ];
        for &(text, expected_content, expected_calls) in cases {
            for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
                let mut parser = ArgumentTagOutput::new(config());
                let mut output = Accumulator::new("fallback".into());
                let mut composer = String::new();
                for part in [&text[..split], &text[split..]] {
                    composer.push_str(part);
                    let events = parser.push(Input::Text(part)).unwrap();
                    let mut spans = parser.content_spans().into_iter();
                    for event in &events {
                        if let crate::output::Event::Content(fragment) = event {
                            let range = spans.next().flatten().expect("content span missing");
                            assert_eq!(&composer[range], fragment, "{text:?} split {split}");
                        }
                    }
                    output.apply(events).unwrap();
                }
                output
                    .apply(parser.finish(Termination::Eos).unwrap())
                    .unwrap();
                assert_eq!(parser.consumed_bytes(), text.len(), "{text:?} split {split}");
                output.finish().unwrap();
                let message = output.message();
                assert_eq!(
                    message["content"].as_str(),
                    Some(expected_content),
                    "{text:?} split {split}"
                );
                let actual_calls = message
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                assert_eq!(
                    actual_calls.len(),
                    expected_calls.len(),
                    "{text:?} split {split}"
                );
                for ((name, expected_args), call) in expected_calls.iter().zip(actual_calls.iter())
                {
                    assert_eq!(call["function"]["name"], *name);
                    let args: Value =
                        serde_json::from_str(call["function"]["arguments"].as_str().unwrap())
                            .unwrap();
                    assert_eq!(&args, expected_args);
                }
            }
        }

        // Strict tools still fail closed on malformed closed envelopes.
        let strict_tools = vec![json!({"type":"function", "function": {
            "name":"strict_run", "strict":true,
            "parameters":{"type":"object", "additionalProperties":false, "required":["text"],
                "properties":{"text":{"type":"string"}}}
        }})];
        let mut strict_parser = ArgumentTagOutput::new(OutputConfig {
            tools: strict_tools,
            ..config()
        });
        let strict_err = strict_parser
            .push(Input::Text(
                "</think><tool_call>strict_run<arg_key>text</arg_key>missing value tag</tool_call>",
            ))
            .unwrap_err();
        assert!(
            strict_err.to_string().contains("GLM argument requires a value tag"),
            "{strict_err}"
        );

        // Finishing while still inside Mode::Tool (OutputLimit / UserStop) advances consumed_bytes().
        for cause in [Termination::OutputLimit, Termination::UserStop] {
            let truncated = "</think><tool_call>run<arg_key>text</arg_key><arg_value>partial";
            let mut parser = ArgumentTagOutput::new(config());
            let _ = parser.push(Input::Text(truncated)).unwrap();
            assert!(parser.consumed_bytes() < truncated.len());
            assert!(parser.finish(cause).unwrap().is_empty());
            assert_eq!(parser.consumed_bytes(), truncated.len(), "{cause:?}");
            assert!(parser.finish(Termination::Eos).unwrap().is_empty());
        }
    }

    #[test]
    fn repeated_incomplete_keys_stay_in_one_value() {
        let repeated = "</arg_value><arg_key>".repeat(45_000);
        let body = format!("run<arg_key>text</arg_key><arg_value>{repeated}</arg_value>");
        let calls = ArgumentTags::parse(&body, &config().tools).unwrap();
        let args: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(args, json!({"text": repeated}));
    }

    #[test]
    fn unmatched_openers_do_not_rescan_later_arguments() {
        use std::fmt::Write;

        let mut body = String::from("run");
        for i in 0..15_000 {
            write!(
                body,
                "<arg_key>a{i}</arg_key><arg_value><arg_value></arg_value>"
            )
            .unwrap();
        }
        let calls = ArgumentTags::parse(&body, &config().tools).unwrap();
        let args: Value = serde_json::from_str(&calls[0].1).unwrap();
        let args = args.as_object().unwrap();
        assert_eq!(args.len(), 15_000);
        for i in 0..15_000 {
            assert_eq!(args[&format!("a{i}")], "<arg_value>");
        }
    }

    #[test]
    fn malformed_keys_after_unmatched_opener_degrade_in_linear_time() {
        use std::fmt::Write;

        let raw = "<tool_call>run<arg_key>a</arg_key><arg_value>literal <arg_value></arg_value><arg_key></arg_key><arg_value>bad</arg_value><arg_key>b</arg_key><arg_value>2</arg_value></tool_call>";
        let text = format!("</think>{raw}");
        let mut parser = ArgumentTagOutput::new(config());
        let events = parser.push(Input::Text(&text)).unwrap();
        assert_eq!(events, [crate::output::Event::Content(raw.into())]);
        assert!(parser.finish(Termination::Eos).unwrap().is_empty());

        let mut body = String::from("run<arg_key>a</arg_key><arg_value><arg_value></arg_value>");
        for i in 0..15_000 {
            write!(
                body,
                "<arg_key>x{i}<y</arg_key><arg_value><arg_value></arg_value>"
            )
            .unwrap();
        }
        assert!(matches!(
            ArgumentTags::parse_candidate(&body, &config().tools).unwrap(),
            Candidate::RawContent
        ));
    }

    #[test]
    fn non_strict_literal_arg_value_close_tag_inside_payload_parses_across_splits() {
        let cases: &[(&str, Value)] = &[
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value>before </arg_value> after</arg_value></tool_call>",
                json!({"text": "before </arg_value> after"}),
            ),
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value>literal </arg_value></arg_value><arg_key>count</arg_key><arg_value>3</arg_value></tool_call>",
                json!({"text": "literal </arg_value>", "count": 3}),
            ),
            (
                "\u{3b1}</think><tool_call>run<arg_key>open_tag</arg_key><arg_value>The opener is <arg_value></arg_value><arg_key>close_tag</arg_key><arg_value>The closer is </arg_value></arg_value></tool_call>",
                json!({"open_tag": "The opener is <arg_value>", "close_tag": "The closer is </arg_value>"}),
            ),
            (
                "\u{3b1}</think><tool_call>run<arg_key>text</arg_key><arg_value>snippet </arg_value> <arg_key>fake prose</arg_value><arg_key>count</arg_key><arg_value>3</arg_value></tool_call>",
                json!({"text": "snippet </arg_value> <arg_key>fake prose", "count": 3}),
            ),
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value>snippet </arg_value> <arg_key>fake</arg_key> prose</arg_value><arg_key>count</arg_key><arg_value>3</arg_value></tool_call>",
                json!({"text": "snippet </arg_value> <arg_key>fake</arg_key> prose", "count": 3}),
            ),
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value>balanced <arg_value>foo</arg_value> here</arg_value></tool_call>",
                json!({"text": "balanced <arg_value>foo</arg_value> here"}),
            ),
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value>one <arg_value>a</arg_value> two <arg_value>b</arg_value></arg_value><arg_key>count</arg_key><arg_value>2</arg_value></tool_call>",
                json!({"text": "one <arg_value>a</arg_value> two <arg_value>b</arg_value>", "count": 2}),
            ),
        ];
        for &(text, ref expected_args) in cases {
            for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
                let mut parser = ArgumentTagOutput::new(config());
                let mut output = Accumulator::new("literal-arg-close".into());
                for part in [&text[..split], &text[split..]] {
                    output
                        .apply(parser.push(Input::Text(part)).unwrap())
                        .unwrap();
                }
                output
                    .apply(parser.finish(Termination::Eos).unwrap())
                    .unwrap();
                assert_eq!(parser.consumed_bytes(), text.len(), "{text:?} split {split}");
                output.finish().unwrap();
                let message = output.message();
                let calls = message["tool_calls"].as_array().unwrap();
                assert_eq!(calls.len(), 1, "{text:?} split {split}");
                assert_eq!(calls[0]["function"]["name"], "run");
                let args: Value =
                    serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap())
                        .unwrap();
                assert_eq!(&args, expected_args, "{text:?} split {split}");
            }
        }
    }
}
