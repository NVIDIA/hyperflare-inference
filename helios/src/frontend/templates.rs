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

    #[test]
    fn test_support_chat_template_cli_helpers_validate_arguments_and_report_paths() {
        use std::ffi::OsString;
        use std::path::{Path, PathBuf};

        let parse = |args: &[&str]| {
            super::super::test_support::parse_chat_template_arg(
                args.iter().map(OsString::from),
            )
        };
        assert_eq!(
            parse(&["snap", "fixture", "--chat-template", "tpl.jinja"]).unwrap(),
            (
                vec![OsString::from("snap"), OsString::from("fixture")],
                Some(PathBuf::from("tpl.jinja"))
            )
        );
        assert_eq!(
            parse(&["--chat-template=tpl.jinja", "snap"]).unwrap(),
            (vec![OsString::from("snap")], Some(PathBuf::from("tpl.jinja")))
        );
        for invalid in [
            &["--chat-template"][..],
            &["--chat-template", ""][..],
            &["--chat-template", "--other"][..],
            &["--chat-template="][..],
        ] {
            assert_eq!(
                parse(invalid).unwrap_err(),
                "--chat-template requires a path",
                "{invalid:?}"
            );
        }
        assert_eq!(
            parse(&["--chat-template", "a", "--chat-template=b"]).unwrap_err(),
            "--chat-template may be specified at most once"
        );

        let fixture_path = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/templates/kimi3/chat_template.jinja"
        ));
        let bytes = std::fs::read(&fixture_path).unwrap();
        let snapshot = super::super::Asset {
            path: fixture_path,
            range: None,
            sha256: format!("{:x}", <sha2::Sha256 as sha2::Digest>::digest(&bytes)),
        };
        let missing = Path::new("nonexistent-chat-template-for-test.jinja");
        let error = super::super::test_support::chat_template_asset(snapshot, Some(missing))
            .err()
            .expect("missing override file must fail");
        assert!(
            error.contains("nonexistent-chat-template-for-test.jinja"),
            "missing path in error: {error}"
        );
    }
}
