/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Rewrite custom tool Lark grammars so their right frontier consumes the
//! closing wire delimiter instead of leaving a greedy terminal open past it.

use super::strict::{ParameterClose, forbidden_text_expr, grammar_err};
use crate::Result;
use llguidance::derivre::{RegexAst, RegexBuilder};
use std::collections::{HashMap, HashSet};

pub(super) fn rewrite_custom_lark_with_close(
    source: &str,
    close_delimiter: ParameterClose<'_>,
    forbidden_substrings: &[&str],
) -> Result<String> {
    let ast = LarkParser::new(source)?.parse_grammar()?;
    let forbid_expr = forbidden_text_expr(close_delimiter, forbidden_substrings);
    let (lower, upper) = fresh_prefixes(source);
    Rewriter::new(ast, close_delimiter, forbid_expr, lower, upper).rewrite()
}

fn fresh_prefixes(source: &str) -> (String, String) {
    let mut suffix = String::new();
    let mut counter = 0usize;
    loop {
        let lower = format!("flare_close{suffix}");
        let upper = format!("FLARE_CLOSE{suffix}");
        if !source.contains(&lower) && !source.contains(&upper) {
            return (lower, upper);
        }
        counter += 1;
        suffix = counter.to_string();
    }
}

#[derive(Clone, Debug)]
struct GrammarAst {
    imports: Vec<ImportStmt>,
    ignores: Vec<Expansions>,
    declares: Vec<String>,
    rules: Vec<RuleDef>,
    terminals: Vec<TerminalDef>,
}

#[derive(Clone, Debug)]
struct ImportStmt {
    path: String,
    alias: Option<String>,
    names: Option<Vec<String>>,
}

#[derive(Clone, Debug)]
struct RuleDef {
    name: String,
    modifiers: String,
    priority: Option<String>,
    expansions: Expansions,
}

#[derive(Clone, Debug)]
struct TerminalDef {
    name: String,
    priority: Option<String>,
    expansions: Expansions,
}

#[derive(Clone, Debug)]
struct Expansions(Vec<Alias>);

#[derive(Clone, Debug)]
struct Alias {
    conjuncts: Vec<Expansion>,
    alias: Option<String>,
}

#[derive(Clone, Debug)]
struct Expansion(Vec<Expr>);

#[derive(Clone, Debug)]
struct Expr {
    atom: Atom,
    op: Option<char>,
    range: Option<QuantRange>,
}

#[derive(Clone, Copy, Debug)]
struct QuantRange {
    min: u32,
    max: Option<u32>,
}

#[derive(Clone, Debug)]
enum Atom {
    Group(Expansions),
    Maybe(Expansions),
    Value(Value),
    Not(Box<Atom>),
}

#[derive(Clone, Debug)]
enum Value {
    LiteralString {
        raw: String,
        decoded: String,
    },
    LiteralRegex {
        raw: String,
        pattern: String,
        flags: String,
    },
    LiteralRange {
        start_raw: String,
        end_raw: String,
    },
    Name(String),
}

#[derive(Clone, Debug, PartialEq)]
enum TokKind {
    Rule(String),
    Token(String),
    Number(String),
    StringLit {
        raw: String,
        decoded: String,
    },
    RegexLit {
        raw: String,
        pattern: String,
        flags: String,
    },
    Op(char),
    Tilde,
    VBar,
    And,
    Arrow,
    Colon,
    DoubleColon,
    Dot,
    DotDot,
    Comma,
    Equals,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Newline,
    KwIgnore,
    KwImport,
    KwOverride,
    KwDeclare,
    KwJson,
    KwRegex,
    KwLLGuidance,
    KwIf,
    KwLark,
    GrammarRef(String),
    SpecialToken(String),
    Underscore,
    EOF,
}

#[derive(Clone, Debug)]
struct Tok {
    kind: TokKind,
    line: usize,
    col: usize,
    start: usize,
    end: usize,
}

struct Lexer<'a> {
    source: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
    col: usize,
}

impl<'a> Lexer<'a> {
    fn new(source: &'a str) -> Self {
        Self {
            source,
            bytes: source.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    fn advance_byte(&mut self) {
        let b = self.bytes[self.pos];
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
    }

    fn lex(mut self) -> Result<Vec<Tok>> {
        let mut tokens = Vec::new();
        while self.pos < self.bytes.len() {
            let start = self.pos;
            let line = self.line;
            let col = self.col;
            let b = self.bytes[self.pos];
            let kind = match b {
                b' ' | b'\t' => {
                    while self.pos < self.bytes.len()
                        && matches!(self.bytes[self.pos], b' ' | b'\t')
                    {
                        self.advance_byte();
                    }
                    continue;
                }
                b'\n' | b'\r' => {
                    let mut consumed = false;
                    while self.pos < self.bytes.len() {
                        if self.bytes[self.pos] == b'\r' {
                            if self.pos + 1 < self.bytes.len()
                                && self.bytes[self.pos + 1] == b'\n'
                            {
                                self.advance_byte();
                                self.advance_byte();
                                consumed = true;
                            } else {
                                return Err(self.error(line, col, "unexpected carriage return"));
                            }
                        } else if self.bytes[self.pos] == b'\n' {
                            self.advance_byte();
                            consumed = true;
                        } else {
                            break;
                        }
                        while self.pos < self.bytes.len()
                            && matches!(self.bytes[self.pos], b' ' | b'\t')
                        {
                            self.advance_byte();
                        }
                        if self.pos < self.bytes.len()
                            && matches!(self.bytes[self.pos], b'\n' | b'\r')
                        {
                            continue;
                        }
                        break;
                    }
                    if !consumed {
                        return Err(self.error(line, col, "unexpected carriage return"));
                    }
                    TokKind::Newline
                }
                b'/' => {
                    if self.pos + 1 < self.bytes.len() && self.bytes[self.pos + 1] == b'/' {
                        self.advance_byte();
                        self.advance_byte();
                        while self.pos < self.bytes.len() && self.bytes[self.pos] != b'\n' {
                            self.advance_byte();
                        }
                        continue;
                    }
                    self.lex_regex(line, col)?
                }
                b'#' => {
                    while self.pos < self.bytes.len() && self.bytes[self.pos] != b'\n' {
                        self.advance_byte();
                    }
                    continue;
                }
                b'"' => self.lex_string(line, col)?,
                b'%' => self.lex_directive(line, col)?,
                b'@' => self.lex_grammar_ref(line, col)?,
                b'<' => self.lex_special_token(line, col)?,
                b'(' => {
                    self.advance_byte();
                    TokKind::LParen
                }
                b')' => {
                    self.advance_byte();
                    TokKind::RParen
                }
                b'{' => {
                    self.advance_byte();
                    TokKind::LBrace
                }
                b'}' => {
                    self.advance_byte();
                    TokKind::RBrace
                }
                b'[' => {
                    self.advance_byte();
                    TokKind::LBracket
                }
                b']' => {
                    self.advance_byte();
                    TokKind::RBracket
                }
                b'~' => {
                    self.advance_byte();
                    TokKind::Tilde
                }
                b'|' => {
                    self.advance_byte();
                    TokKind::VBar
                }
                b'&' => {
                    self.advance_byte();
                    TokKind::And
                }
                b',' => {
                    self.advance_byte();
                    TokKind::Comma
                }
                b'=' => {
                    self.advance_byte();
                    TokKind::Equals
                }
                b':' => {
                    self.advance_byte();
                    if self.pos < self.bytes.len() && self.bytes[self.pos] == b':' {
                        self.advance_byte();
                        TokKind::DoubleColon
                    } else {
                        TokKind::Colon
                    }
                }
                b'.' => {
                    self.advance_byte();
                    if self.pos < self.bytes.len() && self.bytes[self.pos] == b'.' {
                        self.advance_byte();
                        TokKind::DotDot
                    } else {
                        TokKind::Dot
                    }
                }
                b'-' => {
                    if self.pos + 1 < self.bytes.len() && self.bytes[self.pos + 1] == b'>' {
                        self.advance_byte();
                        self.advance_byte();
                        TokKind::Arrow
                    } else if self.pos + 1 < self.bytes.len()
                        && self.bytes[self.pos + 1].is_ascii_digit()
                    {
                        self.lex_number(line, col)?
                    } else {
                        return Err(self.error(line, col, "unexpected '-'"));
                    }
                }
                b'+' => {
                    if self.pos + 1 < self.bytes.len()
                        && self.bytes[self.pos + 1].is_ascii_digit()
                    {
                        self.lex_number(line, col)?
                    } else {
                        self.advance_byte();
                        TokKind::Op('+')
                    }
                }
                b'*' => {
                    self.advance_byte();
                    TokKind::Op('*')
                }
                b'0'..=b'9' => self.lex_number(line, col)?,
                b'!' | b'?' | b'_' | b'a'..=b'z' | b'A'..=b'Z' => self.lex_name(line, col)?,
                _ => {
                    return Err(self.error(
                        line,
                        col,
                        format!("unexpected character {:?}", char::from_u32(b as u32)),
                    ));
                }
            };
            tokens.push(Tok {
                kind,
                line,
                col,
                start,
                end: self.pos,
            });
        }
        tokens.push(Tok {
            kind: TokKind::EOF,
            line: self.line,
            col: self.col,
            start: self.pos,
            end: self.pos,
        });
        Ok(tokens)
    }

    fn error(&self, line: usize, col: usize, message: impl Into<String>) -> crate::Error {
        grammar_err(format!(
            "custom tool Lark syntax error at line {line} column {col}: {}",
            message.into()
        ))
    }

    fn lex_name(&mut self, line: usize, col: usize) -> Result<TokKind> {
        if let Some(end) = self.rule_name_end() {
            let raw = self.source[self.pos..end].to_owned();
            self.pos = end;
            self.col += raw.len();
            return Ok(TokKind::Rule(raw));
        }
        if let Some(end) = self.token_name_end() {
            let raw = self.source[self.pos..end].to_owned();
            self.pos = end;
            self.col += raw.len();
            return Ok(TokKind::Token(raw));
        }
        match self.bytes[self.pos] {
            b'?' => {
                self.advance_byte();
                Ok(TokKind::Op('?'))
            }
            b'_' => {
                self.advance_byte();
                Ok(TokKind::Underscore)
            }
            b'!' => Err(self.error(line, col, "unexpected '!'")),
            _ => Err(self.error(line, col, "unexpected name character")),
        }
    }

    fn rule_name_end(&self) -> Option<usize> {
        let bytes = self.bytes;
        let mut i = self.pos;
        if bytes.get(i) == Some(&b'!') {
            i += 1;
        }
        if matches!(bytes.get(i), Some(b'_' | b'?')) {
            i += 1;
        }
        if !bytes.get(i).is_some_and(|b| b.is_ascii_lowercase()) {
            return None;
        }
        i += 1;
        while bytes
            .get(i)
            .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'-'))
        {
            i += 1;
        }
        Some(i)
    }

    fn token_name_end(&self) -> Option<usize> {
        let bytes = self.bytes;
        let mut i = self.pos;
        if bytes.get(i) == Some(&b'_') {
            i += 1;
        }
        if !bytes.get(i).is_some_and(|b| b.is_ascii_uppercase()) {
            return None;
        }
        i += 1;
        while bytes
            .get(i)
            .is_some_and(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || matches!(b, b'_' | b'-'))
        {
            i += 1;
        }
        Some(i)
    }

    fn lex_number(&mut self, line: usize, col: usize) -> Result<TokKind> {
        let start = self.pos;
        if matches!(self.bytes[self.pos], b'+' | b'-') {
            self.advance_byte();
        }
        if !self
            .bytes
            .get(self.pos)
            .is_some_and(|b| b.is_ascii_digit())
        {
            return Err(self.error(line, col, "expected number"));
        }
        while self
            .bytes
            .get(self.pos)
            .is_some_and(|b| b.is_ascii_digit())
        {
            self.advance_byte();
        }
        if self.bytes.get(self.pos) == Some(&b'.')
            && self.bytes.get(self.pos + 1) != Some(&b'.')
        {
            self.advance_byte();
            while self
                .bytes
                .get(self.pos)
                .is_some_and(|b| b.is_ascii_digit())
            {
                self.advance_byte();
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            let mut look = self.pos + 1;
            if matches!(self.bytes.get(look), Some(b'+' | b'-')) {
                look += 1;
            }
            if self.bytes.get(look).is_some_and(|b| b.is_ascii_digit()) {
                self.advance_byte();
                if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                    self.advance_byte();
                }
                while self
                    .bytes
                    .get(self.pos)
                    .is_some_and(|b| b.is_ascii_digit())
                {
                    self.advance_byte();
                }
            }
        }
        Ok(TokKind::Number(self.source[start..self.pos].to_owned()))
    }

    fn lex_string(&mut self, line: usize, col: usize) -> Result<TokKind> {
        let start = self.pos;
        self.advance_byte();
        loop {
            let Some(&b) = self.bytes.get(self.pos) else {
                return Err(self.error(line, col, "unterminated string literal"));
            };
            match b {
                b'\\' => {
                    self.advance_byte();
                    if self.pos >= self.bytes.len() {
                        return Err(self.error(line, col, "unterminated string escape"));
                    }
                    self.advance_byte();
                }
                b'"' => {
                    self.advance_byte();
                    break;
                }
                b'\n' | b'\r' => {
                    return Err(self.error(line, col, "newline in string literal"));
                }
                _ => self.advance_byte(),
            }
        }
        if self.bytes.get(self.pos) == Some(&b'i') {
            self.advance_byte();
        }
        let raw = self.source[start..self.pos].to_owned();
        let decoded = decode_lark_string(&raw).map_err(|error| self.error(line, col, error))?;
        Ok(TokKind::StringLit { raw, decoded })
    }

    fn lex_regex(&mut self, line: usize, col: usize) -> Result<TokKind> {
        let start = self.pos;
        self.advance_byte();
        let pattern_start = self.pos;
        let mut in_class = false;
        let mut class_has_content = false;
        let pattern_end = loop {
            let Some(&b) = self.bytes.get(self.pos) else {
                return Err(self.error(line, col, "unterminated regex literal"));
            };
            match b {
                b'\\' => {
                    self.advance_byte();
                    if self.pos >= self.bytes.len() {
                        return Err(self.error(line, col, "unterminated regex escape"));
                    }
                    self.advance_byte();
                    if in_class {
                        class_has_content = true;
                    }
                }
                b'[' if !in_class => {
                    self.advance_byte();
                    in_class = true;
                    class_has_content = false;
                    if self.bytes.get(self.pos) == Some(&b'^') {
                        self.advance_byte();
                    }
                }
                b']' if in_class => {
                    if !class_has_content {
                        self.advance_byte();
                        class_has_content = true;
                    } else {
                        self.advance_byte();
                        in_class = false;
                    }
                }
                b'/' if !in_class => {
                    let end = self.pos;
                    self.advance_byte();
                    break end;
                }
                _ => {
                    self.advance_byte();
                    if in_class {
                        class_has_content = true;
                    }
                }
            }
        };
        let flags_start = self.pos;
        while self
            .bytes
            .get(self.pos)
            .is_some_and(|b| matches!(b, b'i' | b'm' | b's' | b'l' | b'u' | b'x'))
        {
            self.advance_byte();
        }
        let flags = self.source[flags_start..self.pos].to_owned();
        if flags.contains('l') {
            return Err(self.error(line, col, "regex l-flag is not supported"));
        }
        let raw = self.source[start..self.pos].to_owned();
        let pattern = self.source[pattern_start..pattern_end].to_owned();
        Ok(TokKind::RegexLit {
            raw,
            pattern,
            flags,
        })
    }

    fn lex_directive(&mut self, line: usize, col: usize) -> Result<TokKind> {
        let start = self.pos;
        self.advance_byte();
        while self
            .bytes
            .get(self.pos)
            .is_some_and(|b| b.is_ascii_alphabetic())
        {
            self.advance_byte();
        }
        let word = &self.source[start..self.pos];
        let kind = match word {
            "%ignore" => TokKind::KwIgnore,
            "%import" => TokKind::KwImport,
            "%override" => TokKind::KwOverride,
            "%declare" => TokKind::KwDeclare,
            "%json" => TokKind::KwJson,
            "%regex" => TokKind::KwRegex,
            "%llguidance" => TokKind::KwLLGuidance,
            "%if" => TokKind::KwIf,
            "%lark" => TokKind::KwLark,
            _ => {
                return Err(self.error(line, col, format!("unsupported directive {word:?}")));
            }
        };
        Ok(kind)
    }

    fn lex_grammar_ref(&mut self, line: usize, col: usize) -> Result<TokKind> {
        let start = self.pos;
        self.advance_byte();
        let body = self.pos;
        while self.bytes.get(self.pos).is_some_and(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')
        }) {
            self.advance_byte();
        }
        if self.pos == body {
            return Err(self.error(line, col, "expected subgrammar name after '@'"));
        }
        Ok(TokKind::GrammarRef(self.source[start..self.pos].to_owned()))
    }

    fn lex_special_token(&mut self, line: usize, col: usize) -> Result<TokKind> {
        let start = self.pos;
        self.advance_byte();
        let body = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'>' {
                break;
            }
            if matches!(b, b'<' | b' ' | b'\t' | b'\n' | b'\r') {
                return Err(self.error(line, col, "invalid special token reference"));
            }
            self.advance_byte();
        }
        if self.bytes.get(self.pos) != Some(&b'>') || self.pos == body {
            return Err(self.error(line, col, "unterminated special token reference"));
        }
        self.advance_byte();
        Ok(TokKind::SpecialToken(self.source[start..self.pos].to_owned()))
    }
}

fn decode_lark_string(raw: &str) -> std::result::Result<String, String> {
    let quoted = if raw.ends_with('i') {
        &raw[..raw.len() - 1]
    } else {
        raw
    };
    if quoted.len() < 2 || !quoted.starts_with('"') || !quoted.ends_with('"') {
        return Err("invalid string literal".into());
    }
    let inner = &quoted[1..quoted.len() - 1];
    let mut rewritten = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('x') => {
                    let hi = chars.next().ok_or("truncated \\x escape")?;
                    let lo = chars.next().ok_or("truncated \\x escape")?;
                    if !hi.is_ascii_hexdigit() || !lo.is_ascii_hexdigit() {
                        return Err("invalid \\x escape".into());
                    }
                    rewritten.push_str("\\u00");
                    rewritten.push(hi);
                    rewritten.push(lo);
                }
                Some(other) => {
                    rewritten.push('\\');
                    rewritten.push(other);
                }
                None => return Err("truncated string escape".into()),
            }
        } else {
            rewritten.push(c);
        }
    }
    serde_json::from_str::<String>(&format!("\"{rewritten}\""))
        .map_err(|error| format!("invalid string literal: {error}"))
}

struct LarkParser {
    tokens: Vec<Tok>,
    pos: usize,
    source: String,
}

impl LarkParser {
    fn new(source: &str) -> Result<Self> {
        Ok(Self {
            tokens: Lexer::new(source).lex()?,
            pos: 0,
            source: source.to_owned(),
        })
    }

    fn parse_grammar(mut self) -> Result<GrammarAst> {
        let mut ast = GrammarAst {
            imports: Vec::new(),
            ignores: Vec::new(),
            declares: Vec::new(),
            rules: Vec::new(),
            terminals: Vec::new(),
        };
        while !self.at_eof() {
            while matches!(self.peek().kind, TokKind::Newline) {
                self.advance();
            }
            if self.at_eof() {
                break;
            }
            let tok = self.peek().clone();
            match tok.kind.clone() {
                TokKind::KwImport => {
                    ast.imports.push(self.parse_import()?);
                    self.finish_item()?;
                }
                TokKind::KwIgnore => {
                    let expansions = self.parse_ignore(tok.col)?;
                    ast.ignores.push(expansions);
                    self.finish_item()?;
                }
                TokKind::KwDeclare => {
                    ast.declares.push(self.parse_declare()?);
                    self.finish_item()?;
                }
                TokKind::KwJson | TokKind::KwLLGuidance | TokKind::KwOverride => {
                    return Err(self.error(
                        &tok,
                        "custom tool Lark grammars do not support %json, %llguidance, or %override directives",
                    ));
                }
                TokKind::KwRegex | TokKind::KwLark | TokKind::KwIf => {
                    return Err(self.error(&tok, "unsupported Lark directive"));
                }
                TokKind::Rule(raw) => {
                    ast.rules.push(self.parse_rule(raw, tok.col)?);
                    self.finish_item()?;
                }
                TokKind::Token(raw) => {
                    ast.terminals.push(self.parse_terminal(raw, tok.col)?);
                    self.finish_item()?;
                }
                _ => {
                    return Err(self.error(&tok, "expected a rule, token, or directive"));
                }
            }
        }
        Ok(ast)
    }

    fn peek(&self) -> &Tok {
        &self.tokens[self.pos]
    }

    fn peek_at(&self, offset: usize) -> Option<&Tok> {
        self.tokens.get(self.pos + offset)
    }

    fn advance(&mut self) -> Tok {
        let tok = self.tokens[self.pos].clone();
        self.pos += 1;
        tok
    }

    fn at_eof(&self) -> bool {
        matches!(self.peek().kind, TokKind::EOF)
    }

    fn error(&self, tok: &Tok, message: impl Into<String>) -> crate::Error {
        grammar_err(format!(
            "custom tool Lark syntax error at line {} column {}: {}",
            tok.line,
            tok.col,
            message.into()
        ))
    }

    fn error_here(&self, message: impl Into<String>) -> crate::Error {
        self.error(self.peek(), message)
    }

    fn finish_item(&self) -> Result<()> {
        match self.peek().kind {
            TokKind::Newline | TokKind::EOF => Ok(()),
            _ => Err(self.error_here("unexpected token after grammar item")),
        }
    }

    fn expect(&mut self, expected: TokKind) -> Result<Tok> {
        if self.peek().kind == expected {
            Ok(self.advance())
        } else {
            Err(self.error_here(format!("expected {expected:?}, found {:?}", self.peek().kind)))
        }
    }

    fn parse_name_raw(&mut self) -> Result<String> {
        match self.peek().kind.clone() {
            TokKind::Rule(raw) | TokKind::Token(raw) => {
                self.advance();
                Ok(raw)
            }
            _ => Err(self.error_here("expected a Lark name")),
        }
    }

    fn parse_import(&mut self) -> Result<ImportStmt> {
        self.expect(TokKind::KwImport)?;
        let path = self.parse_import_path()?;
        let mut alias = None;
        let mut names = None;
        if matches!(self.peek().kind, TokKind::Arrow) {
            self.advance();
            alias = Some(self.parse_name_raw()?);
        } else if matches!(self.peek().kind, TokKind::LParen) {
            self.advance();
            let mut list = Vec::new();
            list.push(self.parse_name_raw()?);
            while matches!(self.peek().kind, TokKind::Comma) {
                self.advance();
                list.push(self.parse_name_raw()?);
            }
            self.expect(TokKind::RParen)?;
            names = Some(list);
        }
        Ok(ImportStmt { path, alias, names })
    }

    fn parse_import_path(&mut self) -> Result<String> {
        let mut path = String::new();
        if matches!(self.peek().kind, TokKind::Dot) {
            self.advance();
            path.push('.');
        }
        path.push_str(&self.parse_name_raw()?);
        while matches!(self.peek().kind, TokKind::Dot) {
            self.advance();
            path.push('.');
            path.push_str(&self.parse_name_raw()?);
        }
        Ok(path)
    }

    fn parse_ignore(&mut self, def_col: usize) -> Result<Expansions> {
        self.expect(TokKind::KwIgnore)?;
        self.parse_expansions(def_col, false)
    }

    fn parse_declare(&mut self) -> Result<String> {
        let tok = self.expect(TokKind::KwDeclare)?;
        let mut end = tok.end;
        let mut count = 0usize;
        while !matches!(self.peek().kind, TokKind::Newline | TokKind::EOF) {
            let next = self.advance();
            end = next.end;
            count += 1;
        }
        if count == 0 {
            return Err(self.error(&tok, "%declare requires at least one name"));
        }
        let mut text = self.source_slice(tok.start, end).trim_end().to_owned();
        if text.is_empty() {
            text = "%declare".to_owned();
        }
        Ok(text)
    }

    fn source_slice(&self, start: usize, end: usize) -> &str {
        // Lexer slices are valid UTF-8 boundaries because tokens only split at ASCII delimiters.
        &self.source[start..end]
    }

    fn parse_rule(&mut self, raw: String, def_col: usize) -> Result<RuleDef> {
        self.advance();
        let mut rest = raw.as_str();
        let mut modifiers = String::new();
        if let Some(after) = rest.strip_prefix('!') {
            modifiers.push('!');
            rest = after;
        }
        if let Some(after) = rest.strip_prefix('?') {
            modifiers.push('?');
            rest = after;
        }
        let name = rest.to_owned();
        if matches!(self.peek().kind, TokKind::DoubleColon) {
            return Err(self.error_here("parametric rules using '::' are unsupported"));
        }
        if matches!(self.peek().kind, TokKind::LBrace) {
            return Err(self.error_here("parametric rule parameters are unsupported"));
        }
        let priority = self.parse_optional_priority()?;
        if matches!(self.peek().kind, TokKind::LBracket) {
            return Err(self.error_here("rule attributes such as stop/suffix/max_tokens are unsupported"));
        }
        self.expect(TokKind::Colon)?;
        let expansions = self.parse_expansions(def_col, false)?;
        Ok(RuleDef {
            name,
            modifiers,
            priority,
            expansions,
        })
    }

    fn parse_terminal(&mut self, name: String, def_col: usize) -> Result<TerminalDef> {
        self.advance();
        if matches!(self.peek().kind, TokKind::LBrace) {
            return Err(self.error_here("parametric terminal parameters are unsupported"));
        }
        let priority = self.parse_optional_priority()?;
        self.expect(TokKind::Colon)?;
        let expansions = self.parse_expansions(def_col, false)?;
        Ok(TerminalDef {
            name,
            priority,
            expansions,
        })
    }

    fn parse_optional_priority(&mut self) -> Result<Option<String>> {
        if matches!(self.peek().kind, TokKind::Dot) {
            self.advance();
            let number = match self.peek().kind.clone() {
                TokKind::Number(raw) => {
                    let tok = self.advance();
                    if raw.parse::<i32>().is_err() {
                        return Err(self.error(&tok, "priority must be a signed integer"));
                    }
                    raw
                }
                _ => return Err(self.error_here("expected priority integer after '.'")),
            };
            Ok(Some(number))
        } else {
            Ok(None)
        }
    }

    fn parse_expansions(&mut self, def_col: usize, in_group: bool) -> Result<Expansions> {
        let mut aliases = Vec::new();
        aliases.push(self.parse_alias(def_col, in_group)?);
        while self.match_vbar(in_group) {
            aliases.push(self.parse_alias(def_col, in_group)?);
        }
        Ok(Expansions(aliases))
    }

    fn match_vbar(&mut self, in_group: bool) -> bool {
        if matches!(self.peek().kind, TokKind::VBar) {
            self.advance();
            return true;
        }
        if !in_group && matches!(self.peek().kind, TokKind::Newline) {
            let mut idx = self.pos;
            while matches!(self.tokens[idx].kind, TokKind::Newline) {
                idx += 1;
            }
            if matches!(self.tokens[idx].kind, TokKind::VBar) {
                self.pos = idx;
                self.advance();
                return true;
            }
        }
        false
    }

    fn match_and(&mut self, in_group: bool, def_col: usize) -> bool {
        if matches!(self.peek().kind, TokKind::And) {
            self.advance();
            return true;
        }
        if matches!(self.peek().kind, TokKind::Newline) {
            let mut idx = self.pos;
            while matches!(self.tokens[idx].kind, TokKind::Newline) {
                idx += 1;
            }
            if matches!(self.tokens[idx].kind, TokKind::And)
                && (in_group || self.tokens[idx].col > def_col)
            {
                self.pos = idx;
                self.advance();
                return true;
            }
        }
        false
    }

    fn match_arrow(&mut self) -> bool {
        if matches!(self.peek().kind, TokKind::Arrow) {
            self.advance();
            return true;
        }
        if matches!(self.peek().kind, TokKind::Newline) {
            let mut idx = self.pos;
            while matches!(self.tokens[idx].kind, TokKind::Newline) {
                idx += 1;
            }
            if matches!(self.tokens[idx].kind, TokKind::Arrow) {
                self.pos = idx;
                self.advance();
                return true;
            }
        }
        false
    }

    fn parse_alias(&mut self, def_col: usize, in_group: bool) -> Result<Alias> {
        let mut conjuncts = Vec::new();
        conjuncts.push(self.parse_expansion(def_col, in_group)?);
        while self.match_and(in_group, def_col) {
            conjuncts.push(self.parse_expansion(def_col, in_group)?);
        }
        let alias = if self.match_arrow() {
            let tok = self.peek().clone();
            match tok.kind.clone() {
                TokKind::Rule(raw) => {
                    self.advance();
                    Some(raw)
                }
                _ => {
                    return Err(self.error(&tok, "expected lowercase alias name after '->'"));
                }
            }
        } else {
            None
        };
        if matches!(self.peek().kind, TokKind::KwIf) {
            return Err(self.error_here("parametric '%if' conditions are unsupported"));
        }
        Ok(Alias { conjuncts, alias })
    }

    fn parse_expansion(&mut self, def_col: usize, in_group: bool) -> Result<Expansion> {
        let mut exprs = Vec::new();
        loop {
            if matches!(self.peek().kind, TokKind::Newline) {
                if in_group {
                    while matches!(self.peek().kind, TokKind::Newline) {
                        self.advance();
                    }
                    continue;
                }
                let mut idx = self.pos;
                while matches!(self.tokens[idx].kind, TokKind::Newline) {
                    idx += 1;
                }
                let next = &self.tokens[idx];
                if matches!(next.kind, TokKind::VBar) {
                    break;
                }
                if matches!(next.kind, TokKind::EOF) {
                    break;
                }
                if next.col > def_col && !self.looks_like_definition(idx) {
                    self.pos = idx;
                    continue;
                }
                break;
            }
            match self.peek().kind {
                TokKind::EOF
                | TokKind::VBar
                | TokKind::Arrow
                | TokKind::RParen
                | TokKind::RBracket
                | TokKind::RBrace
                | TokKind::And
                | TokKind::KwIf
                | TokKind::Colon => break,
                _ => exprs.push(self.parse_expr(def_col, in_group)?),
            }
        }
        Ok(Expansion(exprs))
    }

    fn looks_like_definition(&self, idx: usize) -> bool {
        if !matches!(
            self.tokens[idx].kind,
            TokKind::Rule(_) | TokKind::Token(_)
        ) {
            return false;
        }
        matches!(
            self.tokens.get(idx + 1).map(|t| &t.kind),
            Some(TokKind::Colon | TokKind::Dot | TokKind::DoubleColon | TokKind::LBrace | TokKind::LBracket)
        )
    }

    fn parse_expr(&mut self, def_col: usize, in_group: bool) -> Result<Expr> {
        let atom = self.parse_atom(def_col, in_group)?;
        let mut op = None;
        let mut range = None;
        match self.peek().kind.clone() {
            TokKind::Op(c) => {
                self.advance();
                op = Some(c);
            }
            TokKind::Tilde
                if matches!(self.peek_at(1).map(|t| &t.kind), Some(TokKind::Number(_))) =>
            {
                self.advance();
                let min = self.parse_u32("range minimum")?;
                let max = if matches!(self.peek().kind, TokKind::DotDot) {
                    self.advance();
                    Some(self.parse_u32("range maximum")?)
                } else {
                    Some(min)
                };
                range = Some(QuantRange { min, max });
            }
            TokKind::LBrace => {
                self.advance();
                let min = if matches!(self.peek().kind, TokKind::Comma) {
                    0
                } else {
                    self.parse_u32("repeat minimum")?
                };
                let max = if matches!(self.peek().kind, TokKind::Comma) {
                    self.advance();
                    if matches!(self.peek().kind, TokKind::RBrace) {
                        None
                    } else {
                        Some(self.parse_u32("repeat maximum")?)
                    }
                } else {
                    Some(min)
                };
                self.expect(TokKind::RBrace)?;
                if let Some(upper) = max
                    && upper < min
                {
                    return Err(self.error_here("repeat maximum is less than minimum"));
                }
                range = Some(QuantRange { min, max });
            }
            _ => {}
        }
        Ok(Expr { atom, op, range })
    }

    fn parse_u32(&mut self, what: &str) -> Result<u32> {
        let tok = self.peek().clone();
        match tok.kind.clone() {
            TokKind::Number(raw) => {
                self.advance();
                raw.parse::<u32>()
                    .map_err(|_| self.error(&tok, format!("{what} must be a nonnegative integer")))
            }
            _ => Err(self.error(&tok, format!("expected {what} integer"))),
        }
    }

    fn parse_atom(&mut self, def_col: usize, _in_group: bool) -> Result<Atom> {
        let mut negated = false;
        if matches!(self.peek().kind, TokKind::Tilde) {
            self.advance();
            negated = true;
        }
        let atom = match self.peek().kind.clone() {
            TokKind::LParen => {
                self.advance();
                let expansions = self.parse_expansions(def_col, true)?;
                self.expect(TokKind::RParen)?;
                Atom::Group(expansions)
            }
            TokKind::LBracket => {
                self.advance();
                let expansions = self.parse_expansions(def_col, true)?;
                self.expect(TokKind::RBracket)?;
                Atom::Maybe(expansions)
            }
            TokKind::StringLit { raw, decoded } => {
                self.advance();
                if matches!(self.peek().kind, TokKind::DotDot) {
                    self.advance();
                    let tok = self.peek().clone();
                    match tok.kind.clone() {
                        TokKind::StringLit { raw: end_raw, .. } => {
                            if raw.ends_with('i') || end_raw.ends_with('i') {
                                return Err(self.error(&tok, "character ranges cannot carry flags"));
                            }
                            self.advance();
                            Atom::Value(Value::LiteralRange { start_raw: raw, end_raw })
                        }
                        _ => return Err(self.error(&tok, "expected end string of character range")),
                    }
                } else {
                    Atom::Value(Value::LiteralString { raw, decoded })
                }
            }
            TokKind::RegexLit {
                raw,
                pattern,
                flags,
            } => {
                self.advance();
                Atom::Value(Value::LiteralRegex {
                    raw,
                    pattern,
                    flags,
                })
            }
            TokKind::GrammarRef(raw) => {
                return Err(self.error_here(format!(
                    "subgrammar reference {raw:?} is unsupported in custom tool Lark grammars"
                )));
            }
            TokKind::SpecialToken(raw) => {
                return Err(self.error_here(format!(
                    "special token reference {raw:?} is unsupported in custom tool Lark grammars"
                )));
            }
            TokKind::KwJson | TokKind::KwRegex | TokKind::KwLark => {
                return Err(self.error_here("embedded %json/%regex/%lark values are unsupported"));
            }
            TokKind::Rule(raw) | TokKind::Token(raw) => {
                if matches!(self.peek_at(1).map(|t| &t.kind), Some(TokKind::DoubleColon)) {
                    return Err(self.error_here("parametric name::param references are unsupported"));
                }
                if matches!(self.peek_at(1).map(|t| &t.kind), Some(TokKind::LBrace))
                    && !matches!(
                        self.peek_at(2).map(|t| &t.kind),
                        Some(TokKind::Comma | TokKind::Number(_))
                    )
                {
                    return Err(self.error_here("template usage is unsupported"));
                }
                self.advance();
                Atom::Value(Value::Name(raw))
            }
            _ => return Err(self.error_here("expected expression atom")),
        };
        if negated {
            Ok(Atom::Not(Box::new(atom)))
        } else {
            Ok(atom)
        }
    }
}

fn regex_can_be_empty(pattern: &str, flags: &str) -> Result<bool> {
    let rx = if flags.is_empty() {
        pattern.to_owned()
    } else {
        format!("(?{flags}){pattern}")
    };
    let mut builder = RegexBuilder::new();
    let id = builder.mk_regex(&rx).map_err(|error| {
        grammar_err(format!("invalid regex literal /{pattern}/{flags}: {error}"))
    })?;
    Ok(builder.is_nullable(id))
}

struct Rewriter<'a> {
    ast: GrammarAst,
    close_delimiter: ParameterClose<'a>,
    forbid_expr: Option<String>,
    lower: String,
    upper: String,
    rule_names: HashSet<String>,
    terminal_names: HashSet<String>,
    imported_names: HashSet<String>,
    rewritten_rules: HashMap<String, RuleDef>,
    rule_order: Vec<String>,
    extra_terminals: Vec<TerminalDef>,
    hoist_cache: HashMap<String, String>,
    terminal_nullable: HashMap<String, bool>,
    terminal_needs_close_cache: HashMap<String, bool>,
    rule_nullable: HashMap<String, bool>,
    regex_nullable: HashMap<(String, String), bool>,
    close_terminal_cache: HashMap<String, String>,
    closed_rule_cache: HashMap<String, String>,
    generated_lines: Vec<String>,
    close_terminal_index: usize,
    u_start_name: String,
    skip_opt: Option<String>,
}

impl<'a> Rewriter<'a> {
    fn new(
        ast: GrammarAst,
        close_delimiter: ParameterClose<'a>,
        forbid_expr: Option<String>,
        lower: String,
        upper: String,
    ) -> Self {
        let u_start_name = format!("{lower}_u_start");
        Self {
            ast,
            close_delimiter,
            forbid_expr,
            lower,
            upper,
            rule_names: HashSet::new(),
            terminal_names: HashSet::new(),
            imported_names: HashSet::new(),
            rewritten_rules: HashMap::new(),
            rule_order: Vec::new(),
            extra_terminals: Vec::new(),
            hoist_cache: HashMap::new(),
            terminal_nullable: HashMap::new(),
            terminal_needs_close_cache: HashMap::new(),
            rule_nullable: HashMap::new(),
            regex_nullable: HashMap::new(),
            close_terminal_cache: HashMap::new(),
            closed_rule_cache: HashMap::new(),
            generated_lines: Vec::new(),
            close_terminal_index: 0,
            u_start_name,
            skip_opt: None,
        }
    }

    fn rewrite(mut self) -> Result<String> {
        self.collect_names()?;
        self.normalize_rules()?;
        self.compute_nullability()?;
        self.skip_opt = self.build_skip_opt();
        self.emit_empty_close();
        let start_name = self.u_start_name.clone();
        let closed_start = self.ensure_closed_rule(&start_name)?;
        self.generated_lines
            .push(format!("start: {closed_start}\n"));

        let mut out = String::new();
        self.emit_imports(&mut out)?;
        for declare in &self.ast.declares {
            out.push_str(declare);
            out.push('\n');
        }
        for ignore in &self.ast.ignores {
            out.push_str(&format!("%ignore {}\n", render_expansions(ignore)));
        }
        if let Some(forbid_expr) = &self.forbid_expr {
            out.push_str(&format!(
                "{}_NO_DELIM: /(?s:.*)/ & ~(/(?s:.*)/ ({forbid_expr}) /(?s:.*)/)\n",
                self.upper
            ));
        }
        for terminal in &self.ast.terminals {
            self.emit_terminal_def(&mut out, terminal);
        }
        for terminal in &self.extra_terminals {
            self.emit_terminal_def(&mut out, terminal);
        }
        for name in &self.rule_order {
            let rule = self.rewritten_rules.get(name).unwrap();
            out.push_str(&format!(
                "{}{}{}: {}\n",
                rule.modifiers,
                rule.name,
                rule.priority
                    .as_ref()
                    .map_or_else(String::new, |p| format!(".{p}")),
                render_expansions(&rule.expansions),
            ));
        }
        for line in &self.generated_lines {
            out.push_str(line);
        }
        Ok(out)
    }

    fn collect_names(&mut self) -> Result<()> {
        for rule in &self.ast.rules {
            if !self.rule_names.insert(rule.name.clone()) {
                return Err(grammar_err(format!(
                    "custom tool Lark grammar has duplicate rule {:?}",
                    rule.name
                )));
            }
        }
        if !self.rule_names.contains("start") {
            return Err(grammar_err(
                "custom tool Lark grammar requires a 'start' rule",
            ));
        }
        for terminal in &self.ast.terminals {
            if !self.terminal_names.insert(terminal.name.clone()) {
                return Err(grammar_err(format!(
                    "custom tool Lark grammar has duplicate terminal {:?}",
                    terminal.name
                )));
            }
        }
        for import in &self.ast.imports {
            let locals: Vec<String> = if let Some(names) = &import.names {
                names.clone()
            } else if let Some(alias) = &import.alias {
                vec![alias.clone()]
            } else {
                vec![import
                    .path
                    .rsplit('.')
                    .next()
                    .unwrap_or_default()
                    .to_owned()]
            };
            for local in locals {
                if !self.terminal_names.insert(local.clone()) {
                    return Err(grammar_err(format!(
                        "custom tool Lark grammar has duplicate terminal {:?}",
                        local
                    )));
                }
                self.imported_names.insert(local);
            }
        }
        Ok(())
    }

    fn normalize_rules(&mut self) -> Result<()> {
        let rules = self.ast.rules.clone();
        for rule in rules {
            let emitted_name = if rule.name == "start" {
                self.u_start_name.clone()
            } else {
                rule.name.clone()
            };
            let expansions = self.normalize_expansions(&rule.expansions)?;
            self.rewritten_rules.insert(
                emitted_name.clone(),
                RuleDef {
                    name: emitted_name.clone(),
                    modifiers: rule.modifiers,
                    priority: rule.priority,
                    expansions,
                },
            );
            self.rule_order.push(emitted_name);
        }
        Ok(())
    }

    fn normalize_expansions(&mut self, expansions: &Expansions) -> Result<Expansions> {
        let mut aliases = Vec::with_capacity(expansions.0.len());
        for alias in &expansions.0 {
            if alias.conjuncts.len() != 1 {
                return Err(grammar_err(
                    "conjunction '&' is only supported inside terminal definitions",
                ));
            }
            let mut conjuncts = Vec::with_capacity(alias.conjuncts.len());
            for expansion in &alias.conjuncts {
                conjuncts.push(self.normalize_expansion(expansion)?);
            }
            aliases.push(Alias {
                conjuncts,
                alias: alias.alias.clone(),
            });
        }
        Ok(Expansions(aliases))
    }

    fn normalize_expansion(&mut self, expansion: &Expansion) -> Result<Expansion> {
        let mut exprs = Vec::with_capacity(expansion.0.len());
        for expr in &expansion.0 {
            exprs.push(Expr {
                atom: self.normalize_atom(&expr.atom)?,
                op: expr.op,
                range: expr.range,
            });
        }
        Ok(Expansion(exprs))
    }

    fn normalize_atom(&mut self, atom: &Atom) -> Result<Atom> {
        match atom {
            Atom::Group(expansions) => {
                Ok(Atom::Group(self.normalize_expansions(expansions)?))
            }
            Atom::Maybe(expansions) => {
                Ok(Atom::Maybe(self.normalize_expansions(expansions)?))
            }
            Atom::Not(inner) => {
                let original = Atom::Not(inner.clone());
                let key = render_expr(&Expr {
                    atom: original.clone(),
                    op: None,
                    range: None,
                });
                let name = self.hoist_terminal(key, original);
                Ok(Atom::Value(Value::Name(name)))
            }
            Atom::Value(value) => match value {
                Value::Name(name) => {
                    if self.rule_names.contains(name) {
                        let renamed = if name == "start" {
                            self.u_start_name.clone()
                        } else {
                            name.clone()
                        };
                        Ok(Atom::Value(Value::Name(renamed)))
                    } else {
                        Ok(Atom::Value(Value::Name(name.clone())))
                    }
                }
                Value::LiteralString { raw, decoded } if decoded.is_empty() => {
                    Ok(Atom::Value(Value::LiteralString {
                        raw: raw.clone(),
                        decoded: decoded.clone(),
                    }))
                }
                other => {
                    let original = Atom::Value(other.clone());
                    let key = render_expr(&Expr {
                        atom: original.clone(),
                        op: None,
                        range: None,
                    });
                    let name = self.hoist_terminal(key, original);
                    Ok(Atom::Value(Value::Name(name)))
                }
            },
        }
    }

    fn hoist_terminal(&mut self, key: String, atom: Atom) -> String {
        if let Some(name) = self.hoist_cache.get(&key) {
            return name.clone();
        }
        let index = self.extra_terminals.len();
        let name = format!("{}_T_{index}", self.upper);
        let expansions = Expansions(vec![Alias {
            conjuncts: vec![Expansion(vec![Expr {
                atom,
                op: None,
                range: None,
            }])],
            alias: None,
        }]);
        self.extra_terminals.push(TerminalDef {
            name: name.clone(),
            priority: None,
            expansions,
        });
        self.hoist_cache.insert(key, name.clone());
        name
    }

    fn compute_nullability(&mut self) -> Result<()> {
        let mut terminal_defs: HashMap<String, Expansions> = HashMap::new();
        for terminal in &self.ast.terminals {
            terminal_defs.insert(terminal.name.clone(), terminal.expansions.clone());
        }
        for terminal in &self.extra_terminals {
            terminal_defs.insert(terminal.name.clone(), terminal.expansions.clone());
        }
        let mut memo: HashMap<String, bool> = HashMap::new();
        let mut visiting: HashSet<String> = HashSet::new();
        let mut names: Vec<String> = terminal_defs.keys().cloned().collect();
        names.sort();
        for name in names {
            let value = self.eval_terminal(
                &name,
                &terminal_defs,
                &mut memo,
                &mut visiting,
            )?;
            self.terminal_nullable.insert(name, value);
        }
        for imported in &self.imported_names {
            self.terminal_nullable.insert(imported.clone(), false);
        }

        let names: Vec<String> = self.rewritten_rules.keys().cloned().collect();
        for name in &names {
            self.rule_nullable.insert(name.clone(), false);
        }
        loop {
            let mut changed = false;
            for name in &names {
                let expansions = &self.rewritten_rules[name].expansions;
                let nullable = self.rule_expansions_nullable(expansions)?;
                if nullable && !self.rule_nullable[name] {
                    self.rule_nullable.insert(name.clone(), true);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        Ok(())
    }

    fn eval_terminal(
        &mut self,
        name: &str,
        defs: &HashMap<String, Expansions>,
        memo: &mut HashMap<String, bool>,
        visiting: &mut HashSet<String>,
    ) -> Result<bool> {
        if self.imported_names.contains(name) {
            return Ok(false);
        }
        if let Some(value) = memo.get(name) {
            return Ok(*value);
        }
        let Some(expansions) = defs.get(name) else {
            return Ok(false);
        };
        if !visiting.insert(name.to_owned()) {
            return Err(grammar_err(format!(
                "custom tool Lark grammar has a circular terminal reference to {name:?}"
            )));
        }
        let value = self.terminal_expansions_nullable(expansions, defs, memo, visiting)?;
        visiting.remove(name);
        memo.insert(name.to_owned(), value);
        Ok(value)
    }

    fn terminal_expansions_nullable(
        &mut self,
        expansions: &Expansions,
        defs: &HashMap<String, Expansions>,
        memo: &mut HashMap<String, bool>,
        visiting: &mut HashSet<String>,
    ) -> Result<bool> {
        for alias in &expansions.0 {
            let mut alias_nullable = true;
            for expansion in &alias.conjuncts {
                if !self
                    .terminal_expansion_nullable(expansion, defs, memo, visiting)?
                {
                    alias_nullable = false;
                    break;
                }
            }
            if alias_nullable {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn terminal_expansion_nullable(
        &mut self,
        expansion: &Expansion,
        defs: &HashMap<String, Expansions>,
        memo: &mut HashMap<String, bool>,
        visiting: &mut HashSet<String>,
    ) -> Result<bool> {
        for expr in &expansion.0 {
            if !self.terminal_expr_nullable(expr, defs, memo, visiting)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn terminal_expr_nullable(
        &mut self,
        expr: &Expr,
        defs: &HashMap<String, Expansions>,
        memo: &mut HashMap<String, bool>,
        visiting: &mut HashSet<String>,
    ) -> Result<bool> {
        if let Some(range) = expr.range {
            if range.min == 0 {
                return Ok(true);
            }
        } else if let Some(op) = expr.op {
            if matches!(op, '?' | '*') {
                return Ok(true);
            }
        }
        let inner = self.terminal_atom_nullable(&expr.atom, defs, memo, visiting)?;
        Ok(inner)
    }

    fn terminal_atom_nullable(
        &mut self,
        atom: &Atom,
        defs: &HashMap<String, Expansions>,
        memo: &mut HashMap<String, bool>,
        visiting: &mut HashSet<String>,
    ) -> Result<bool> {
        match atom {
            Atom::Group(expansions) => {
                self.terminal_expansions_nullable(expansions, defs, memo, visiting)
            }
            Atom::Maybe(_) => Ok(true),
            Atom::Not(inner) => {
                Ok(!self.terminal_atom_nullable(inner, defs, memo, visiting)?)
            }
            Atom::Value(value) => match value {
                Value::LiteralString { decoded, .. } => Ok(decoded.is_empty()),
                Value::LiteralRegex { pattern, flags, .. } => {
                    let key = (pattern.clone(), flags.clone());
                    if let Some(value) = self.regex_nullable.get(&key) {
                        return Ok(*value);
                    }
                    let value = regex_can_be_empty(pattern, flags)?;
                    self.regex_nullable.insert(key, value);
                    Ok(value)
                }
                Value::LiteralRange { .. } => Ok(false),
                Value::Name(name) => {
                    if defs.contains_key(name) || self.imported_names.contains(name) {
                        self.eval_terminal(name, defs, memo, visiting)
                    } else {
                        Ok(false)
                    }
                }
            },
        }
    }

    fn rule_expansions_nullable(&self, expansions: &Expansions) -> Result<bool> {
        for alias in &expansions.0 {
            let mut alias_nullable = true;
            for expansion in &alias.conjuncts {
                if !self.rule_expansion_nullable(expansion)? {
                    alias_nullable = false;
                    break;
                }
            }
            if alias_nullable {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn rule_expansion_nullable(&self, expansion: &Expansion) -> Result<bool> {
        for expr in &expansion.0 {
            if !self.rule_expr_nullable(expr)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn rule_expr_nullable(&self, expr: &Expr) -> Result<bool> {
        if let Some(range) = expr.range {
            if range.min == 0 {
                return Ok(true);
            }
        } else if let Some(op) = expr.op {
            if matches!(op, '?' | '*') {
                return Ok(true);
            }
        }
        self.rule_atom_nullable(&expr.atom)
    }

    fn rule_atom_nullable(&self, atom: &Atom) -> Result<bool> {
        match atom {
            Atom::Group(expansions) => self.rule_expansions_nullable(expansions),
            Atom::Maybe(_) => Ok(true),
            Atom::Not(inner) => Ok(!self.rule_atom_nullable(inner)?),
            Atom::Value(value) => match value {
                Value::LiteralString { decoded, .. } => Ok(decoded.is_empty()),
                Value::LiteralRegex { pattern, flags, .. } => {
                    // Inline regexes are hoisted into terminals during normalization.
                    let _ = (pattern, flags);
                    Ok(false)
                }
                Value::LiteralRange { .. } => Ok(false),
                Value::Name(name) => {
                    if let Some(value) = self.rule_nullable.get(name) {
                        Ok(*value)
                    } else if let Some(value) = self.terminal_nullable.get(name) {
                        Ok(*value)
                    } else {
                        Ok(false)
                    }
                }
            },
        }
    }

    fn build_skip_opt(&self) -> Option<String> {
        if self.ast.ignores.is_empty() {
            return None;
        }
        let parts: Vec<String> = self
            .ast
            .ignores
            .iter()
            .map(|expansions| format!("({})", render_expansions(expansions)))
            .collect();
        let combined = parts.join(" | ");
        Some(format!("({combined})*"))
    }

    fn emit_imports(&self, out: &mut String) -> Result<()> {
        let mut counter = 0usize;
        for import in &self.ast.imports {
            if self.forbid_expr.is_none() {
                if let Some(names) = &import.names {
                    out.push_str(&format!(
                        "%import {} ({})\n",
                        import.path,
                        names.join(", ")
                    ));
                } else if let Some(alias) = &import.alias {
                    out.push_str(&format!("%import {} -> {alias}\n", import.path));
                } else {
                    out.push_str(&format!("%import {}\n", import.path));
                }
                continue;
            }
            if let Some(names) = &import.names {
                for name in names {
                    let alias = format!("{}_IMP_{counter}_{name}", self.upper);
                    counter += 1;
                    out.push_str(&format!("%import {}.{} -> {alias}\n", import.path, name));
                    out.push_str(&format!(
                        "{name}: ({alias}) & {}_NO_DELIM\n",
                        self.upper
                    ));
                }
            } else {
                let local = import.alias.clone().unwrap_or_else(|| {
                    import
                        .path
                        .rsplit('.')
                        .next()
                        .unwrap_or_default()
                        .to_owned()
                });
                let alias = format!("{}_IMP_{counter}_{local}", self.upper);
                counter += 1;
                out.push_str(&format!("%import {} -> {alias}\n", import.path));
                out.push_str(&format!(
                    "{local}: ({alias}) & {}_NO_DELIM\n",
                    self.upper
                ));
            }
        }
        Ok(())
    }

    fn emit_terminal_def(&self, out: &mut String, terminal: &TerminalDef) {
        let expr = render_expansions(&terminal.expansions);
        let priority = terminal
            .priority
            .as_ref()
            .map_or_else(String::new, |p| format!(".{p}"));
        if self.forbid_expr.is_some() {
            out.push_str(&format!(
                "{}{priority}: ({expr}) & {}_NO_DELIM\n",
                terminal.name, self.upper
            ));
        } else {
            out.push_str(&format!("{}{priority}: ({expr})\n", terminal.name));
        }
    }

    fn emit_empty_close(&mut self) {
        let empty_close = format!("{}_empty_close", self.lower);
        match (self.close_delimiter, self.skip_opt.as_deref()) {
            (ParameterClose::Text(close), Some(skip)) => {
                let close_lit = serde_json::to_string(close).unwrap();
                self.generated_lines.push(format!(
                    "{}_EMPTY_CLOSE: ({skip})\n{empty_close}[suffix={close_lit}]: {}_EMPTY_CLOSE\n",
                    self.upper, self.upper
                ));
            }
            (ParameterClose::Text(close), None) => {
                let close_lit = serde_json::to_string(close).unwrap();
                self.generated_lines.push(format!("{empty_close}: {close_lit}\n"));
            }
            (ParameterClose::Dsml(id, tail), Some(skip)) => {
                let tail_lit = serde_json::to_string(tail).unwrap();
                self.generated_lines.push(format!(
                    "{}_EMPTY_CLOSE: ({skip}) \"</\"\n{empty_close}: {}_EMPTY_CLOSE <[{id}]> {tail_lit}\n",
                    self.upper, self.upper
                ));
            }
            (ParameterClose::Dsml(id, tail), None) => {
                let tail_lit = serde_json::to_string(tail).unwrap();
                self.generated_lines.push(format!(
                    "{empty_close}: \"</\" <[{id}]> {tail_lit}\n"
                ));
            }
        }
    }

    fn ensure_closed_rule(&mut self, emitted_name: &str) -> Result<String> {
        let closed_name = if emitted_name == self.u_start_name {
            format!("{}_c_start", self.lower)
        } else {
            format!("{}_c_{emitted_name}", self.lower)
        };
        if self.closed_rule_cache.contains_key(emitted_name) {
            return Ok(closed_name);
        }
        self.closed_rule_cache
            .insert(emitted_name.to_owned(), closed_name.clone());
        let Some(rule) = self.rewritten_rules.get(emitted_name).cloned() else {
            return Err(grammar_err(format!(
                "custom tool Lark grammar references unknown rule {emitted_name:?}"
            )));
        };
        let body = self.close_expansions(&rule.expansions)?;
        self.generated_lines
            .push(format!("{closed_name}: {body}\n"));
        Ok(closed_name)
    }

    fn close_expansions(&mut self, expansions: &Expansions) -> Result<String> {
        let mut alternatives = Vec::new();
        for alias in &expansions.0 {
            if alias.conjuncts.len() != 1 {
                return Err(grammar_err(
                    "conjunction '&' is only supported inside terminal definitions",
                ));
            }
            alternatives.push(self.close_expansion(&alias.conjuncts[0].0)?);
        }
        Ok(alternatives.join(" | "))
    }

    fn close_expansion(&mut self, exprs: &[Expr]) -> Result<String> {
        if exprs.is_empty() {
            return Ok(format!("{}_empty_close", self.lower));
        }
        let mut branches = Vec::new();
        for i in 0..exprs.len() {
            let suffix_nullable = exprs[i + 1..]
                .iter()
                .try_fold(true, |acc, expr| -> Result<bool> {
                    if !acc {
                        return Ok(false);
                    }
                    Ok(self.rule_expr_nullable(expr)?)
                })?;
            if !suffix_nullable {
                continue;
            }
            let close = self.close_expr(&exprs[i])?;
            if i == 0 {
                branches.push(close);
            } else {
                let prefix = exprs[..i]
                    .iter()
                    .map(render_expr)
                    .collect::<Vec<_>>()
                    .join(" ");
                branches.push(format!("{prefix} ({close})"));
            }
        }
        Ok(branches.join(" | "))
    }

    fn close_expr(&mut self, expr: &Expr) -> Result<String> {
        let atom = render_atom(&expr.atom);
        let atom_close = self.close_atom(&expr.atom)?;
        if let Some(op) = expr.op {
            return Ok(match op {
                '?' => format!("({atom_close}) | {}_empty_close", self.lower),
                '*' => format!("{atom}* ({atom_close}) | {}_empty_close", self.lower),
                '+' => format!("{atom}* ({atom_close})"),
                _ => atom_close,
            });
        }
        if let Some(range) = expr.range {
            let wrap = |inner: &str| format!("({inner})");
            let empty_close = format!("{}_empty_close", self.lower);
            return Ok(match (range.min, range.max) {
                (0, Some(0)) => empty_close,
                (min, Some(max)) => {
                    if min == 0 {
                        if max == 1 {
                            format!("{} | {empty_close}", wrap(&atom_close))
                        } else {
                            let prefix = repeat_expr(&atom, 0, Some(max - 1));
                            format!(
                                "{} {} | {empty_close}",
                                prefix,
                                wrap(&atom_close)
                            )
                        }
                    } else if min == 1 && max == 1 {
                        atom_close
                    } else {
                        let prefix = repeat_expr(&atom, min - 1, Some(max - 1));
                        format!("{} {}", prefix, wrap(&atom_close))
                    }
                }
                (0, None) => format!("{atom}* {} | {empty_close}", wrap(&atom_close)),
                (1, None) => format!("{atom}* {}", wrap(&atom_close)),
                (min, None) => {
                    let prefix = repeat_expr(&atom, min - 1, None);
                    format!("{} {}", prefix, wrap(&atom_close))
                }
            });
        }
        Ok(atom_close)
    }

    fn close_atom(&mut self, atom: &Atom) -> Result<String> {
        match atom {
            Atom::Group(expansions) => {
                let inner = self.close_expansions(expansions)?;
                Ok(format!("({inner})"))
            }
            Atom::Maybe(expansions) => {
                let inner = self.close_expansions(expansions)?;
                Ok(format!(
                    "({inner}) | {}_empty_close",
                    self.lower
                ))
            }
            Atom::Not(inner) => {
                // Normalization hoists rule-position negation into a terminal.
                let _ = inner;
                Ok(format!("{}_empty_close", self.lower))
            }
            Atom::Value(value) => match value {
                Value::Name(name) => {
                    if self.rewritten_rules.contains_key(name) {
                        self.ensure_closed_rule(name)
                    } else {
                        self.close_terminal(name)
                    }
                }
                Value::LiteralString { decoded, .. } if decoded.is_empty() => {
                    Ok(format!("{}_empty_close", self.lower))
                }
                other => {
                    let expr = render_value(other);
                    let name = self.hoist_terminal(
                        expr.clone(),
                        Atom::Value(other.clone()),
                    );
                    self.close_terminal(&name)
                }
            },
        }
    }

    fn close_terminal(&mut self, terminal_name: &str) -> Result<String> {
        if let Some(rule) = self.close_terminal_cache.get(terminal_name) {
            return Ok(rule.clone());
        }
        if !self.terminal_needs_fused_close(terminal_name) {
            let direct = format!("{terminal_name} {}_empty_close", self.lower);
            self.close_terminal_cache
                .insert(terminal_name.to_owned(), direct.clone());
            return Ok(direct);
        }
        let index = self.close_terminal_index;
        self.close_terminal_index += 1;
        let upper_name = format!("{}_CLOSE_T_{index}", self.upper);
        let rule_name = format!("{}_close_r_{index}", self.lower);
        let skip = self.skip_opt.as_deref().unwrap_or("");
        match self.close_delimiter {
            ParameterClose::Text(close) => {
                let close_lit = serde_json::to_string(close).unwrap();
                self.generated_lines.push(format!(
                    "{upper_name}: {terminal_name} {skip}\n{rule_name}[suffix={close_lit}]: {upper_name}\n"
                ));
            }
            ParameterClose::Dsml(id, tail) => {
                let tail_lit = serde_json::to_string(tail).unwrap();
                self.generated_lines.push(format!(
                    "{upper_name}: {terminal_name} {skip} \"</\"\n{rule_name}: {upper_name} <[{id}]> {tail_lit}\n"
                ));
            }
        }
        self.close_terminal_cache
            .insert(terminal_name.to_owned(), rule_name.clone());
        Ok(rule_name)
    }

    /// Returns whether greedy `terminal_name` can consume the opening byte of the
    /// closing delimiter after matching a valid token (or when `%ignore` is active).
    /// Self-delimiting terminals (fixed literals or `LF`) stop cleanly on their own,
    /// avoiding competing lazy-suffix and greedy lexemes with the same body.
    fn terminal_needs_fused_close(&mut self, terminal_name: &str) -> bool {
        if let Some(&cached) = self.terminal_needs_close_cache.get(terminal_name) {
            return cached;
        }
        let needed = self.compute_terminal_needs_fused_close(terminal_name);
        self.terminal_needs_close_cache
            .insert(terminal_name.to_owned(), needed);
        needed
    }

    fn compute_terminal_needs_fused_close(&self, terminal_name: &str) -> bool {
        if self.skip_opt.is_some() {
            return true;
        }
        let Some(first_close_byte) = (match self.close_delimiter {
            ParameterClose::Text(close) => close.as_bytes().first().copied(),
            ParameterClose::Dsml(_, _) => Some(b'<'),
        }) else {
            return false;
        };
        if self.imported_names.contains(terminal_name) {
            return !matches!(terminal_name, "LF" | "CR");
        }
        let mut defs: HashMap<&str, &Expansions> = HashMap::new();
        for t in &self.ast.terminals {
            defs.insert(t.name.as_str(), &t.expansions);
        }
        for t in &self.extra_terminals {
            defs.insert(t.name.as_str(), &t.expansions);
        }
        let mut visiting = HashSet::new();
        let Some(t_ast) = self.terminal_name_to_regex_ast(terminal_name, &defs, &mut visiting)
        else {
            return true;
        };
        let overlap = RegexAst::And(vec![
            t_ast.clone(),
            RegexAst::Concat(vec![
                t_ast,
                RegexAst::ByteLiteral(vec![first_close_byte]),
                RegexAst::Regex("(?s:.*)".to_owned()),
            ]),
        ]);
        let mut builder = RegexBuilder::new();
        let Ok(expr_ref) = builder.mk(&overlap) else {
            return true;
        };
        let Ok(mut rx) = builder.into_regex_limited(expr_ref, 100_000) else {
            return true;
        };
        !rx.always_empty()
    }

    fn terminal_name_to_regex_ast<'b>(
        &self,
        name: &'b str,
        defs: &HashMap<&'b str, &'b Expansions>,
        visiting: &mut HashSet<&'b str>,
    ) -> Option<RegexAst> {
        if self.imported_names.contains(name) {
            return match name {
                "LF" => Some(RegexAst::Regex(r"\r?\n".to_owned())),
                "CR" => Some(RegexAst::Literal("\r".to_owned())),
                _ => None,
            };
        }
        let expansions = *defs.get(name)?;
        if !visiting.insert(name) {
            return None;
        }
        let result = self.expansions_to_regex_ast(expansions, defs, visiting);
        visiting.remove(name);
        result
    }

    fn expansions_to_regex_ast<'b>(
        &self,
        expansions: &'b Expansions,
        defs: &HashMap<&'b str, &'b Expansions>,
        visiting: &mut HashSet<&'b str>,
    ) -> Option<RegexAst> {
        let mut alts = Vec::with_capacity(expansions.0.len());
        for alias in &expansions.0 {
            let mut conjuncts = Vec::with_capacity(alias.conjuncts.len());
            for expansion in &alias.conjuncts {
                let mut seq = Vec::with_capacity(expansion.0.len());
                for expr in &expansion.0 {
                    seq.push(self.expr_to_regex_ast(expr, defs, visiting)?);
                }
                conjuncts.push(RegexAst::Concat(seq));
            }
            if conjuncts.len() == 1 {
                alts.push(conjuncts.pop().unwrap());
            } else {
                alts.push(RegexAst::And(conjuncts));
            }
        }
        if alts.len() == 1 {
            Some(alts.pop().unwrap())
        } else {
            Some(RegexAst::Or(alts))
        }
    }

    fn expr_to_regex_ast<'b>(
        &self,
        expr: &'b Expr,
        defs: &HashMap<&'b str, &'b Expansions>,
        visiting: &mut HashSet<&'b str>,
    ) -> Option<RegexAst> {
        let inner = self.atom_to_regex_ast(&expr.atom, defs, visiting)?;
        if let Some(op) = expr.op {
            return Some(match op {
                '?' => RegexAst::Repeat(Box::new(inner), 0, 1),
                '*' => RegexAst::Repeat(Box::new(inner), 0, u32::MAX),
                '+' => RegexAst::Repeat(Box::new(inner), 1, u32::MAX),
                _ => inner,
            });
        }
        if let Some(range) = expr.range {
            return Some(RegexAst::Repeat(
                Box::new(inner),
                range.min,
                range.max.unwrap_or(u32::MAX),
            ));
        }
        Some(inner)
    }

    fn atom_to_regex_ast<'b>(
        &self,
        atom: &'b Atom,
        defs: &HashMap<&'b str, &'b Expansions>,
        visiting: &mut HashSet<&'b str>,
    ) -> Option<RegexAst> {
        match atom {
            Atom::Group(expansions) => self.expansions_to_regex_ast(expansions, defs, visiting),
            Atom::Maybe(expansions) => Some(RegexAst::Repeat(
                Box::new(self.expansions_to_regex_ast(expansions, defs, visiting)?),
                0,
                1,
            )),
            Atom::Not(inner) => Some(RegexAst::Not(Box::new(
                self.atom_to_regex_ast(inner, defs, visiting)?,
            ))),
            Atom::Value(value) => match value {
                Value::LiteralString { raw, decoded } => {
                    if raw.ends_with('i') {
                        None
                    } else {
                        Some(RegexAst::Literal(decoded.clone()))
                    }
                }
                Value::LiteralRegex { pattern, flags, .. } => {
                    let rx = if flags.is_empty() {
                        pattern.clone()
                    } else {
                        format!("(?{flags}){pattern}")
                    };
                    Some(RegexAst::Regex(rx))
                }
                Value::LiteralRange { .. } => None,
                Value::Name(name) => self.terminal_name_to_regex_ast(name.as_str(), defs, visiting),
            },
        }
    }
}

fn repeat_expr(atom: &str, min: u32, max: Option<u32>) -> String {
    match (min, max) {
        (0, Some(0)) => String::new(),
        (0, None) => format!("{atom}*"),
        (1, None) => format!("{atom}+"),
        (0, Some(1)) => format!("{atom}?"),
        (1, Some(1)) => atom.to_owned(),
        (min, Some(max)) if min == max => format!("{atom}{{{min}}}"),
        (min, Some(max)) => format!("{atom}{{{min},{max}}}"),
        (min, None) => format!("{atom}{{{min},}}"),
    }
}

fn render_expansions(expansions: &Expansions) -> String {
    expansions
        .0
        .iter()
        .map(|alias| {
            let conjuncts = alias
                .conjuncts
                .iter()
                .map(|expansion| {
                    expansion
                        .0
                        .iter()
                        .map(render_expr)
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .collect::<Vec<_>>()
                .join(" & ");
            match &alias.alias {
                Some(alias_name) => format!("{conjuncts} -> {alias_name}"),
                None => conjuncts,
            }
        })
        .collect::<Vec<_>>()
        .join(" | ")
}

fn render_expr(expr: &Expr) -> String {
    let atom = render_atom(&expr.atom);
    if let Some(op) = expr.op {
        format!("{atom}{op}")
    } else if let Some(range) = expr.range {
        let suffix = match (range.min, range.max) {
            (min, Some(max)) if min == max => format!("{{{min}}}"),
            (min, Some(max)) => format!("{{{min},{max}}}"),
            (min, None) => format!("{{{min},}}"),
        };
        format!("{atom}{suffix}")
    } else {
        atom
    }
}

fn render_atom(atom: &Atom) -> String {
    match atom {
        Atom::Group(expansions) => format!("({})", render_expansions(expansions)),
        Atom::Maybe(expansions) => format!("[{}]", render_expansions(expansions)),
        Atom::Value(value) => render_value(value),
        Atom::Not(inner) => format!("~{}", render_atom(inner)),
    }
}

fn render_value(value: &Value) -> String {
    match value {
        Value::LiteralString { raw, .. } => raw.clone(),
        Value::LiteralRegex { raw, .. } => raw.clone(),
        Value::LiteralRange {
            start_raw,
            end_raw,
            ..
        } => format!("{start_raw}..{end_raw}"),
        Value::Name(name) => name.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rewrite_text(source: &str) -> String {
        rewrite_custom_lark_with_close(source, ParameterClose::Text("</parameter>"), &["</parameter>"]).unwrap()
    }

    #[test]
    fn parser_handles_comments_strings_regex_classes_and_continuations() {
        let source = "\
// leading comment
# hash comment
start: \"a\\\"b\" /[a/b]+/s // trailing comment
     | LINE
       \"next\"
LINE: /[^\\n]+/
";
        let rewritten = rewrite_text(source);
        assert!(rewritten.contains("flare_close"));
        assert!(rewritten.contains("LINE:"));
    }

    #[test]
    fn parser_handles_quantifiers_and_char_ranges() {
        let source = "start: \"a\"..\"z\" ~ 2 | X{1,3} | Y{2,} | Z? | W*\nX: /x/\nY: /y/\nZ: /z/\nW: /w/\n";
        let rewritten = rewrite_text(source);
        assert!(rewritten.contains("start: flare_close_c_start"));
    }

    #[test]
    fn rejects_directives_subgrammars_special_tokens_and_attributes() {
        for (source, needle) in [
            ("start: @plain", "subgrammar"),
            ("start: <foo>", "special token"),
            ("%override\nstart: \"a\"", "%json"),
            ("start[suffix=\"x\"]: \"a\"", "rule attributes"),
            ("start::p: \"a\"", "parametric"),
            ("start{arg}: \"a\"", "parametric"),
        ] {
            let error = rewrite_custom_lark_with_close(
                source,
                ParameterClose::Text("</parameter>"),
                &["</parameter>"],
            )
            .unwrap_err();
            assert!(error.to_string().contains(needle), "{source}: {error}");
        }
        let error = rewrite_custom_lark_with_close(
            "start: \"a\"\n",
            ParameterClose::Text("</parameter>"),
            &["</parameter>"],
        );
        assert!(error.is_ok());
        let error = rewrite_custom_lark_with_close(
            "rule: \"a\"\n",
            ParameterClose::Text("</parameter>"),
            &["</parameter>"],
        )
        .unwrap_err();
        assert!(error.to_string().contains("start"), "{error}");
    }

    #[test]
    fn rejects_json_and_llguidance_directives() {
        for source in [
            "%json {\"type\":\"object\"}\nstart: \"a\"",
            "%llguidance {}\nstart: \"a\"",
            "%override\nstart: \"a\"",
        ] {
            assert!(rewrite_custom_lark_with_close(
                source,
                ParameterClose::Text("</parameter>"),
                &["</parameter>"],
            )
            .is_err(), "{source}");
        }
    }
}
