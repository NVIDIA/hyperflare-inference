/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use super::jinja::{CompiledTemplate, Error};

pub(super) fn compile(source: &str) -> Result<CompiledTemplate, Error> {
    let compiled = CompiledTemplate::compile(source)?;
    if compiled.annotation_spans().is_empty() {
        return Err(Error {
            message: "chat template requires message-boundary mark annotations".into(),
            offset: 0,
        });
    }
    Ok(compiled)
}

pub(super) fn compile_unmarked(source: &str) -> Result<CompiledTemplate, Error> {
    CompiledTemplate::compile(source)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kimi3_fixture() -> String {
        std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/templates/kimi3/chat_template.jinja"
        ))
        .expect("Kimi K3 template fixture")
    }

    #[test]
    fn unannotated_templates_are_rejected() {
        let kimi3 = kimi3_fixture();
        for annotated in [
            crate::template_fixtures::template("qwen38", "chat_template"),
            crate::template_fixtures::template("step5", "chat_template"),
            kimi3.clone(),
        ] {
            let compiled = compile(&annotated).unwrap();
            assert!(!compiled.annotation_spans().is_empty());
            let mut raw = annotated.to_owned();
            for span in compiled.annotation_spans().iter().rev() {
                raw.replace_range(span.clone(), "");
            }
            let error = compile(&raw).err().expect("unannotated template must fail");
            assert_eq!(
                error.message,
                "chat template requires message-boundary mark annotations"
            );
            assert_eq!(error.offset, 0);
        }
        let (_, kimi_unannotated) = kimi3.split_once("#}\n").unwrap();
        let kimi_unannotated = kimi_unannotated.replace("{%- mark ns.segments | length -%}", "");
        assert_eq!(
            compile(&kimi_unannotated)
                .err()
                .expect("headerless unannotated Kimi template must fail")
                .message,
            "chat template requires message-boundary mark annotations"
        );
        assert_eq!(
            compile("{{ messages }}")
                .err()
                .expect("plain template must fail")
                .message,
            "chat template requires message-boundary mark annotations"
        );
        assert!(compile_unmarked("{{ messages }}").is_ok());
    }
}
