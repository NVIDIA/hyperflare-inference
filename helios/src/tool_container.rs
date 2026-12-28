// SPDX-License-Identifier: Apache-2.0

//! Direct container declarations on DeepSeek tool parameters.
use serde_json::Value;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Container {
    Array,
    Object,
}

impl Container {
    pub(crate) fn declared(schema: &Value) -> Option<Self> {
        match schema.get("type")?.as_str()? {
            "array" => Some(Self::Array),
            "object" => Some(Self::Object),
            _ => None,
        }
    }

    pub(crate) fn accepts(self, value: &Value) -> bool {
        match self {
            Self::Array => value.is_array(),
            Self::Object => value.is_object(),
        }
    }

    /// Only for replay. Recover a missing final object brace before an array
    /// close, or a missing terminal `}]`. Never complete newly generated calls.
    pub(crate) fn history(self, text: &str) -> Option<Value> {
        let text = text.trim_end_matches([' ', '\n', '\r', '\t']);
        let value = match serde_json::from_str(text) {
            Ok(value) => value,
            Err(error) if matches!(self, Self::Array) => {
                let fixed = if let Some(prefix) = text.strip_suffix(']') {
                    format!("{prefix}}}]")
                } else if error.is_eof() && text.ends_with('}') {
                    format!("{text}}}]")
                } else {
                    return None;
                };
                let array: Value = serde_json::from_str(&fixed).ok()?;
                if !array.as_array()?.last()?.is_object() {
                    return None;
                }
                array
            }
            Err(_) => return None,
        };
        self.accepts(&value).then_some(value)
    }
}
