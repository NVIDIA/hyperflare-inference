/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Namespace-delimited invocations with recursively typed XML arguments.

use crate::Result;
use serde_json::{Map, Value};
use std::collections::HashSet;

const NAMESPACE: &str = "]<]minimax[>[";
const ELEMENT: &str = "]<]minimax[>[<";
const INVOKE: &str = "]<]minimax[>[<invoke name=";
const INVOKE_END: &str = "]<]minimax[>[</invoke>";

enum Element {
    Text(String),
    Children(Vec<(String, Element)>),
}

fn element(text: &str, depth: usize) -> Option<(String, Element, &str)> {
    if depth > 128 {
        return None;
    }
    let (name, mut rest) = text.strip_prefix(ELEMENT)?.split_once('>')?;
    if name.trim().is_empty() || name.starts_with('/') {
        return None;
    }
    let close = format!("{NAMESPACE}</{name}>");
    let mut children = Vec::new();
    let mut body = String::new();
    loop {
        let at = rest.find(NAMESPACE)?;
        body.push_str(&rest[..at]);
        rest = &rest[at..];
        if let Some(tail) = rest.strip_prefix(&close) {
            rest = tail;
            break;
        }
        let (child_name, child, tail) = element(rest, depth + 1)?;
        children.push((child_name, child));
        rest = tail;
    }
    let value = if children.is_empty() {
        Element::Text(body)
    } else {
        if !body.trim().is_empty() {
            let mut key = "$text".to_owned();
            while children.iter().any(|(name, _)| name == &key) {
                key.insert(0, '$');
            }
            children.push((key, Element::Text(body)));
        }
        Element::Children(children)
    };
    Some((name.to_owned(), value, rest))
}

fn container<'a>(
    schema: &'a Value,
    root: Option<&'a Value>,
    depth: usize,
    budget: &mut usize,
) -> Option<(&'static str, &'a Value, bool)> {
    if *budget == 0 || depth >= super::tagged::MAX_SCHEMA_DEPTH {
        return None;
    }
    *budget -= 1;
    for kind in ["array", "object"] {
        if schema["type"].as_str() == Some(kind)
            || schema["type"]
                .as_array()
                .is_some_and(|types| types.iter().any(|v| v == kind))
        {
            return Some((kind, schema, false));
        }
    }
    if let Some(ty) = schema.get("type") {
        if ty.is_string() || ty.is_array() {
            return None;
        }
    } else {
        if schema.get("items").is_some() || schema.get("prefixItems").is_some() {
            return Some(("array", schema, false));
        }
        if schema.get("properties").is_some() || schema.get("additionalProperties").is_some() {
            return Some(("object", schema, false));
        }
    }
    if let Some(target) = super::tagged::ref_target(schema, root)
        && let Some((kind, found, narrowed)) = container(target, root, depth + 1, budget)
    {
        let narrow_here = narrowed && schema.get("allOf").is_none();
        return Some((kind, if narrow_here { found } else { schema }, narrow_here));
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(choices) = schema[key].as_array() {
            for choice in choices {
                if *budget == 0 {
                    return None;
                }
                if let Some((kind, found, _)) = container(choice, root, depth + 1, budget) {
                    return Some((kind, found, true));
                }
            }
        }
    }
    if let Some(choices) = schema["allOf"].as_array() {
        for choice in choices {
            if *budget == 0 {
                return None;
            }
            if let Some((kind, found, narrowed)) = container(choice, root, depth + 1, budget) {
                let narrow_here = narrowed && choices.len() == 1 && schema.get("$ref").is_none();
                return Some((kind, if narrow_here { found } else { schema }, narrow_here));
            }
        }
    }
    None
}

fn convert(
    value: Element,
    schema: Option<&Value>,
    root: Option<&Value>,
    budget: &mut usize,
) -> Value {
    let schema = schema.filter(|s| s.is_object() || s.as_bool() == Some(true));
    let shape = schema.and_then(|s| container(s, root, 0, budget));
    match value {
        Element::Text(text) => {
            use super::tagged::{TypeMask, schema_type_mask};

            let mask = if *budget == 0 {
                TypeMask::ALL
            } else {
                schema.map_or(TypeMask::STR, |s| schema_type_mask(s, root, budget))
            };
            if text.trim().is_empty() && mask & TypeMask::STR == 0 {
                match shape {
                    Some(("array", _, _)) => return Value::Array(Vec::new()),
                    Some(("object", _, _)) => return Value::Object(Map::new()),
                    _ => {}
                }
            }
            super::chatml::scalar_parameter_value_with_mask(&text, mask)
        }
        Element::Children(children) => match shape {
            Some(("array", array_schema, _)) => Value::Array(
                children
                    .into_iter()
                    .enumerate()
                    .map(|(index, (_, value))| {
                        convert(
                            value,
                            super::tagged::lookup_array_item(array_schema, root, index, budget),
                            root,
                            budget,
                        )
                    })
                    .collect(),
            ),
            _ => object(children, shape.map(|(_, schema, _)| schema), root, budget),
        },
    }
}

fn object(
    elements: Vec<(String, Element)>,
    schema: Option<&Value>,
    root: Option<&Value>,
    budget: &mut usize,
) -> Value {
    let mut fields = Map::new();
    let mut repeated = HashSet::new();
    for (name, element) in elements {
        let property = schema.and_then(|s| super::tagged::lookup_property(s, root, &name, budget));
        let value = convert(element, property, root, budget);
        if let Some(previous) = fields.get_mut(&name) {
            if repeated.insert(name.clone()) {
                *previous = Value::Array(vec![std::mem::take(previous), value]);
            } else {
                previous.as_array_mut().unwrap().push(value);
            }
        } else {
            fields.insert(name, value);
        }
    }
    Value::Object(fields)
}

pub struct MiniMaxXml;
impl MiniMaxXml {
    fn parse_body(
        body: &str,
        tools: &[Value],
        allow_unclosed_invoke: bool,
    ) -> Result<Vec<(String, String)>> {
        let mut rest = body.trim();
        let mut calls = Vec::new();
        while !rest.is_empty() {
            let invoke = rest
                .strip_prefix(INVOKE)
                .ok_or("XML tool call requires an invoke tag")?;
            let (name, tail) = invoke
                .split_once('>')
                .ok_or("unterminated XML function name")?;
            let name = name.trim().trim_matches(['\'', '"']);
            if name.is_empty() {
                return Err("tool function name is empty".into());
            }
            let function = tools
                .iter()
                .filter_map(|tool| tool.get("function"))
                .find(|function| function.get("name").and_then(Value::as_str) == Some(name));
            let strict = function.is_some_and(|f| f["strict"].as_bool() == Some(true));
            let schema = function.and_then(|tool| tool.get("parameters"));
            let (mut parameters, next, closed) = match tail.split_once(INVOKE_END) {
                Some((parameters, next)) => (parameters, next, true),
                None if allow_unclosed_invoke && !strict => (tail, "", false),
                None => return Err("unterminated XML invocation".into()),
            };
            let mut values = Vec::new();
            while let Some((name, value, tail)) = element(parameters.trim_start(), 1) {
                values.push((name, value));
                parameters = tail;
            }
            if !closed && (values.is_empty() || !parameters.trim().is_empty()) {
                return Err("unterminated XML invocation".into());
            }
            let mut budget = super::tagged::MAX_SCHEMA_WORK;
            calls.push((
                name.to_owned(),
                object(values, schema, schema, &mut budget).to_string(),
            ));
            rest = next.trim_start();
        }
        if allow_unclosed_invoke && calls.is_empty() {
            return Err("XML tool call requires an invoke tag".into());
        }
        Ok(calls)
    }
}
impl super::tagged::ToolDialect for MiniMaxXml {
    const NAME: &'static str = "namespace XML";
    const TRIM_NEWLINES: bool = false;
    const OPEN: &'static str = "]<]minimax[>[<tool_call>";
    const CLOSE: &'static str = "]<]minimax[>[</tool_call>";
    const FUNCTION: Option<(&'static str, &'static str)> = Some((INVOKE, INVOKE_END));

    fn parse(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        Self::parse_body(body, tools, false)
    }
    fn parse_candidate(body: &str, tools: &[Value]) -> Result<super::tagged::Candidate> {
        Self::parse_body(body, tools, true).map(super::tagged::Candidate::Complete)
    }
    fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        Self::parse_body(body, tools, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::tagged::ToolDialect;
    use serde_json::json;

    fn parse(parameters: &str, schema: Value) -> Value {
        let body = format!("{INVOKE}'lookup'>{parameters}{INVOKE_END}");
        let tools = [json!({"function":{"name":"lookup","parameters":schema}})];
        serde_json::from_str(&MiniMaxXml::parse(&body, &tools).unwrap()[0].1).unwrap()
    }

    #[test]
    fn nested_arrays_objects_empty_containers_and_repeated_fields() {
        let args = parse(
            &format!(
                "{ELEMENT}items>{ELEMENT}item>{ELEMENT}n>007{NAMESPACE}</n>{NAMESPACE}</item>{NAMESPACE}</items>\
             {ELEMENT}empty>{NAMESPACE}</empty>{ELEMENT}tag>one{NAMESPACE}</tag>\
             {ELEMENT}tag>two{NAMESPACE}</tag>{ELEMENT}tag>three{NAMESPACE}</tag>"
            ),
            json!({"properties":{
                "items":{"type":"array","items":{"type":"object","properties":{"n":{"type":"integer"}}}},
                "empty":{"anyOf":[{"type":"array"},{"type":"null"}]}
            }}),
        );
        assert_eq!(
            args,
            json!({"items":[{"n":7}],"empty":[],"tag":["one","two","three"]})
        );
    }

    #[test]
    fn mixed_text_keeps_literal_markup_and_does_not_overwrite_children() {
        let args = parse(
            &format!(
                "{ELEMENT}data>before<b>literal</b>{ELEMENT}$text>child{NAMESPACE}</$text>after{NAMESPACE}</data>"
            ),
            json!({}),
        );
        assert_eq!(
            args,
            json!({"data":{"$text":"child","$$text":"before<b>literal</b>after"}})
        );
    }

    #[test]
    fn incomplete_parameter_retains_completed_arguments_without_partial_emission() {
        let args = parse(
            &format!("{ELEMENT}a>1{NAMESPACE}</a>{ELEMENT}b>broken"),
            json!({}),
        );
        assert_eq!(args, json!({"a":"1"}));
        let nested = format!(
            "{}{}",
            format!("{ELEMENT}x>").repeat(129),
            format!("{NAMESPACE}</x>").repeat(129)
        );
        assert!(element(&nested, 1).is_none());
    }

    #[test]
    fn function_name_quotes_undeclared_and_empty_calls() {
        for name in ["lookup", "'lookup'", "\"lookup\""] {
            let body = format!("{INVOKE}{name}>{INVOKE_END}");
            assert_eq!(
                MiniMaxXml::parse(&body, &[json!({"function":{"name":"lookup"}})]).unwrap(),
                vec![("lookup".into(), "{}".into())]
            );
            assert_eq!(
                MiniMaxXml::parse(&body, &[]).unwrap(),
                vec![("lookup".into(), "{}".into())]
            );
        }
        let body = format!("{INVOKE}search>{ELEMENT}n>3{NAMESPACE}</n>{INVOKE_END}");
        let tools = [
            json!({"function":{"name":"lookup","parameters":{"properties":{"n":{"type":"integer"}}}}}),
        ];
        assert_eq!(
            MiniMaxXml::parse(&body, &tools).unwrap(),
            vec![("search".into(), "{\"n\":\"3\"}".into())]
        );
        for name in ["", "''", "\"\""] {
            let body = format!("{INVOKE}{name}>{INVOKE_END}");
            assert!(MiniMaxXml::parse(&body, &tools).is_err());
        }
    }

    #[test]
    fn unclosed_minimax_invocations_recover_complete_elements_at_eos_or_tool_close() {
        use crate::output::{
            Input, ModelOutput, Termination,
            tagged::{OutputConfig, OutputStart, TaggedOutput},
        };
        use crate::server::output::Accumulator;

        let tools = vec![json!({"function":{"name":"lookup","parameters":{"properties":{
            "n":{"type":"integer"},
            "items":{"type":"array","items":{"type":"string"}}
        }}}})];
        let open = MiniMaxXml::OPEN;
        let close = MiniMaxXml::CLOSE;
        for (text, content, expected_calls) in [
            (
                format!("{open}\n{INVOKE}'lookup'>{ELEMENT}n>3{NAMESPACE}</n>\n"),
                None,
                vec![("lookup", json!({"n":3}))],
            ),
            (
                format!("{open}{INVOKE}'lookup'>{ELEMENT}items>{ELEMENT}item>café{NAMESPACE}</item>{NAMESPACE}</items>"),
                None,
                vec![("lookup", json!({"items":["café"]}))],
            ),
            (
                format!("{open}{INVOKE}'lookup'>{ELEMENT}n>3{NAMESPACE}</n>{close}Done."),
                Some("Done."),
                vec![("lookup", json!({"n":3}))],
            ),
            (
                format!("{open}{INVOKE}'lookup'>{ELEMENT}n>1{NAMESPACE}</n>{INVOKE_END}\n{INVOKE}'search'>{ELEMENT}q>7{NAMESPACE}</q>"),
                None,
                vec![("lookup", json!({"n":1})), ("search", json!({"q":"7"}))],
            ),
        ] {
            for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
                let mut parser = TaggedOutput::<MiniMaxXml>::new(OutputConfig {
                    structured: false,
                    start: OutputStart::Content,
                    tools: tools.clone(),
                });
                let mut output = Accumulator::new("minimax-eos".into());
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
                assert_eq!(
                    message.get("content").and_then(Value::as_str),
                    content,
                    "{text:?} split {split}"
                );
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
        for invalid in [
            open.to_owned(),
            format!("{open}{close}"),
            format!("{open}{INVOKE}'lookup'>"),
            format!("{open}{INVOKE}'lookup'>{close}"),
            format!("{open}{INVOKE}'lookup'>{ELEMENT}n>3"),
            format!("{open}{INVOKE}'lookup'>{ELEMENT}n>3{NAMESPACE}</n>{ELEMENT}b>broken"),
            format!("{open}{INVOKE}'lookup'>{ELEMENT}n>3{NAMESPACE}</n>{NAMESPACE}</inv"),
            format!("{open}{INVOKE}'lookup'>{ELEMENT}n>1{NAMESPACE}</n>{INVOKE}'search'>{ELEMENT}q>2{NAMESPACE}</q>"),
        ] {
            let mut parser = TaggedOutput::<MiniMaxXml>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            let pushed = parser.push(Input::Text(&invalid));
            assert!(
                pushed.is_err() || parser.finish(Termination::Eos).is_err(),
                "{invalid:?}"
            );
        }
        // Strict tool requires explicit `</invoke>`.
        let mut strict_parser = TaggedOutput::<MiniMaxXml>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: vec![json!({"function":{"name":"lookup","strict":true,"parameters":{
                "type":"object","additionalProperties":false,"required":["n"],
                "properties":{"n":{"type":"integer"}}
            }}})],
        });
        strict_parser
            .push(Input::Text(&format!(
                "{open}{INVOKE}'lookup'>{ELEMENT}n>3{NAMESPACE}</n>"
            )))
            .unwrap();
        assert!(strict_parser.finish(Termination::Eos).is_err());

        // Non-EOS termination causes always omit unclosed calls.
        for cause in [
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::Cancelled,
            Termination::ExecutionError,
        ] {
            let mut parser = TaggedOutput::<MiniMaxXml>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            parser
                .push(Input::Text(&format!(
                    "{open}{INVOKE}'lookup'>{ELEMENT}n>3{NAMESPACE}</n>"
                )))
                .unwrap();
            assert!(parser.finish(cause).unwrap().is_empty(), "{cause:?}");
        }
    }

    #[test]
    fn unconstrained_and_typeless_container_schemas_preserve_json_values() {
        let args = parse(
            &format!(
                "{ELEMENT}value>[\"user_input\"]{NAMESPACE}</value>\
                 {ELEMENT}plain>hello{NAMESPACE}</plain>\
                 {ELEMENT}empty_list>{NAMESPACE}</empty_list>"
            ),
            json!({
                "properties": {
                    "value": {},
                    "plain": {},
                    "empty_list": {"items": {"type": "integer"}}
                }
            }),
        );
        assert_eq!(
            args,
            json!({"value": ["user_input"], "plain": "hello", "empty_list": []})
        );
    }

    #[test]
    fn plain_closing_tool_tag_in_element_text_parses_without_matching_namespaced_closer() {
        use crate::output::{
            Input, ModelOutput, Termination,
            tagged::{OutputConfig, OutputStart, TaggedOutput},
        };
        use crate::server::output::Accumulator;

        let open = MiniMaxXml::OPEN;
        let close = MiniMaxXml::CLOSE;
        let text = format!(
            "{open}{INVOKE}'lookup'>{ELEMENT}q>grep </tool_call> pattern{NAMESPACE}</q>{INVOKE_END}{close}"
        );
        let tools = vec![json!({"function":{"name":"lookup","parameters":{"properties":{
            "q":{"type":"string"}
        }}}})];
        for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
            let mut parser = TaggedOutput::<MiniMaxXml>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            let mut output = Accumulator::new("minimax-plain-close".into());
            for part in [&text[..split], &text[split..]] {
                output
                    .apply(parser.push(Input::Text(part)).unwrap())
                    .unwrap();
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
            assert_eq!(args, json!({"q": "grep </tool_call> pattern"}), "split {split}");
        }
    }

    #[test]
    fn local_schema_refs_guide_arrays_objects_and_scalars() {
        let args = parse(
            &format!(
                "{ELEMENT}zip>12345{NAMESPACE}</zip>\
                 {ELEMENT}ids>{ELEMENT}item>1{NAMESPACE}</item>{ELEMENT}item>2{NAMESPACE}</item>{NAMESPACE}</ids>\
                 {ELEMENT}empty>{NAMESPACE}</empty>\
                 {ELEMENT}meta>{ELEMENT}count>007{NAMESPACE}</count>{ELEMENT}code>009{NAMESPACE}</code>{NAMESPACE}</meta>\
                 {ELEMENT}merged>{ELEMENT}a>001{NAMESPACE}</a>{ELEMENT}b>002{NAMESPACE}</b>{NAMESPACE}</merged>\
                 {ELEMENT}allof_arr>{ELEMENT}item>010{NAMESPACE}</item>{ELEMENT}item>020{NAMESPACE}</item>{NAMESPACE}</allof_arr>\
                 {ELEMENT}ref_allof>{ELEMENT}a>003{NAMESPACE}</a>{ELEMENT}count>004{NAMESPACE}</count>{NAMESPACE}</ref_allof>\
                 {ELEMENT}str_narrow>{NAMESPACE}</str_narrow>"
            ),
            json!({
                "$defs": {
                    "Zip": {"type": "string"},
                    "Ids": {"type": "array", "items": {"type": "integer"}},
                    "IntItems": {"items": {"type": "integer"}},
                    "Base": {
                        "type": "object",
                        "properties": {"a": {"type": "integer"}}
                    },
                    "Extra": {
                        "type": "object",
                        "properties": {"b": {"type": "string"}}
                    },
                    "Meta": {
                        "type": "object",
                        "properties": {
                            "count": {"type": "integer"},
                            "code": {"$ref": "#/$defs/Zip"}
                        }
                    }
                },
                "properties": {
                    "zip": {"$ref": "#/$defs/Zip"},
                    "ids": {"$ref": "#/$defs/Ids"},
                    "empty": {"anyOf": [{"$ref": "#/$defs/Ids"}, {"type": "null"}]},
                    "meta": {"anyOf": [{"$ref": "#/$defs/Meta"}, {"type": "null"}]},
                    "merged": {"allOf": [{"$ref": "#/$defs/Base"}, {"$ref": "#/$defs/Extra"}]},
                    "allof_arr": {"allOf": [{"type": "array"}, {"$ref": "#/$defs/IntItems"}]},
                    "ref_allof": {
                        "$ref": "#/$defs/Base",
                        "allOf": [{"properties": {"count": {"type": "integer"}}}]
                    },
                    "str_narrow": {"type": "string", "$ref": "#/$defs/Ids"}
                }
            }),
        );
        assert_eq!(
            args,
            json!({
                "zip": "12345",
                "ids": [1, 2],
                "empty": [],
                "meta": {"count": 7, "code": "009"},
                "merged": {"a": 1, "b": "002"},
                "allof_arr": [10, 20],
                "ref_allof": {"a": 3, "count": 4},
                "str_narrow": ""
            })
        );

        // Root self-reference (`"#"`) resolves recursively, and exponential diamond `$ref` DAGs
        // stay bounded within the schema work budget (including non-container leaves so
        // `container()` genuinely exhausts the budget).
        let recursive = parse(
            &format!(
                "{ELEMENT}val>001{NAMESPACE}</val>{ELEMENT}child>{ELEMENT}val>002{NAMESPACE}</val>{NAMESPACE}</child>"
            ),
            json!({
                "type": "object",
                "properties": {
                    "val": {"type": "integer"},
                    "child": {"$ref": "#"}
                }
            }),
        );
        assert_eq!(recursive, json!({"val": 1, "child": {"val": 2}}));

        let mut defs = serde_json::Map::new();
        for i in 0..32 {
            let next = format!("#/$defs/n{}", i + 1);
            defs.insert(
                format!("n{i}"),
                json!({"anyOf": [{"$ref": next}, {"$ref": next}]}),
            );
        }
        defs.insert("n32".into(), json!({"type": "string"}));
        let dag_schema = json!({"$defs": defs, "properties": {"x": {"$ref": "#/$defs/n0"}}});
        let mut budget = crate::output::tagged::MAX_SCHEMA_WORK;
        assert_eq!(
            container(
                &dag_schema["properties"]["x"],
                Some(&dag_schema),
                0,
                &mut budget
            ),
            None
        );
        assert_eq!(budget, 0);
        let dag = parse(&format!("{ELEMENT}x>123{NAMESPACE}</x>"), dag_schema);
        assert_eq!(dag, json!({"x": 123}));
    }
}
