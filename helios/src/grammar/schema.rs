/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use llguidance::api::TopLevelGrammar;
use serde_json::Value;

pub(super) fn grammar(mut schema: Value) -> TopLevelGrammar {
    lower_patterns(&mut schema);
    TopLevelGrammar::from_json_schema(schema)
}

// Only descend through schema keywords. Objects in const, enum and annotations are data.
fn lower_patterns(schema: &mut Value) {
    let Value::Object(object) = schema else {
        return;
    };
    for (key, value) in object {
        match (key.as_str(), value) {
            ("pattern", Value::String(pattern)) => {
                if let Some(lowered) = decimal_pattern(pattern) {
                    *pattern = lowered;
                }
            }
            ("$defs" | "definitions" | "properties" | "patternProperties", Value::Object(map)) => {
                map.values_mut().for_each(lower_patterns);
            }
            ("anyOf" | "oneOf" | "allOf" | "prefixItems" | "items", Value::Array(items)) => {
                items.iter_mut().for_each(lower_patterns);
            }
            ("items" | "additionalItems" | "additionalProperties", child) => lower_patterns(child),
            _ => {}
        }
    }
}

// Recognize complete patterns from Pydantic's GenerateJsonSchema.decimal_schema.
// For anchored decimals, excluding strings made only of signs and dots requires
// an ASCII digit on at least one side of the point. Emitting `[0-9]` directly
// preserves JSON Schema's ASCII digit class for both JSON subgrammars and raw
// parameter lexers without invoking regex_to_lark before anchor handling.
pub(super) fn decimal_pattern(pattern: &str) -> Option<String> {
    let body = pattern.strip_prefix(r"^(?!^[-+.]*$)[+-]?0*")?;
    if body == r"\d*\.?\d*$" {
        return Some(r"^[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)$".into());
    }
    if let Some(places) = body.strip_prefix(r"\d*\.?\d{0,") {
        let places = bound(places.strip_suffix("}0*$")?)?;
        return Some(if places == 0 {
            r"^[+-]?(?:[0-9]+\.?0*|\.0+)$".into()
        } else {
            format!(r"^[+-]?(?:[0-9]+(?:\.[0-9]{{0,{places}}})?|\.[0-9]{{1,{places}}})0*$")
        });
    }

    // In both max_digits forms the integer alternative can match an empty
    // prefix and only the fractional alternative ends in '$'. JSON Schema
    // searches rather than full-matches, so only the leading exclusion binds.
    let (whole, rest) = body
        .strip_prefix(r"(?:\d{0,")?
        .split_once(r"}|(?=[\d.]{1,")?;
    let (width, fraction) = rest.split_once("}0*$)")?;
    let max_digits = bound(width)?.checked_sub(1)?;
    let integer_places = if fraction == r"\d*\.\d*0*$)" {
        max_digits
    } else {
        let (repeated, places) = fraction
            .strip_prefix(r"\d{0,")?
            .strip_suffix("}0*$)")?
            .split_once(r"}\.\d{0,")?;
        if repeated != whole {
            return None;
        }
        max_digits.saturating_sub(bound(places)?)
    };
    (bound(whole)? == integer_places).then(|| r"[^-+.]".into())
}

fn bound(text: &str) -> Option<u64> {
    if text.starts_with('+') || (text.starts_with('0') && text.len() > 1) {
        return None;
    }
    text.parse().ok()
}
