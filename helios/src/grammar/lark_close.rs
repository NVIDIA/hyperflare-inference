/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Rewrite custom tool Lark grammars so their right frontier consumes the
//! closing wire delimiter instead of leaving a greedy terminal open past it.

use super::strict::{ParameterClose, forbidden_text_expr, grammar_err};
use super::MAX_GRAMMAR_BYTES;
use crate::Result;
use llguidance::derivre::{ExprRef, RegexAst, RegexBuilder};
use std::collections::{HashMap, HashSet, VecDeque};

const MAX_OVERLAP_EXPRSET_LEN: usize = 16_384;
const MAX_OVERLAP_STEPS: usize = 32_768;
const MAX_OVERLAP_DFA_CHECKS: usize = 512;
const MAX_LARK_DEPTH: usize = 64;

pub(super) fn rewrite_custom_lark_with_close(
    source: &str,
    close_delimiter: ParameterClose<'_>,
    forbidden_substrings: &[&str],
) -> Result<String> {
    if source.len() > MAX_GRAMMAR_BYTES {
        return Err(grammar_err(format!(
            "custom tool Lark grammar exceeds {MAX_GRAMMAR_BYTES} bytes"
        )));
    }
    let ast = LarkParser::new(source)?.parse_grammar()?;
    let forbid_expr = forbidden_text_expr(close_delimiter, forbidden_substrings);
    let (lower, upper) = fresh_prefixes(source);
    Rewriter::new(ast, close_delimiter, forbid_expr, lower, upper).rewrite()
}

fn fresh_prefixes(source: &str) -> (String, String) {
    let mut digit_slices = Vec::new();
    for needle in ["flare_close", "FLARE_CLOSE"] {
        for (start, _) in source.match_indices(needle) {
            let rest = &source[start + needle.len()..];
            let digits_len = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
            digit_slices.push(&rest[..digits_len]);
        }
    }
    if digit_slices.is_empty() {
        return ("flare_close".to_owned(), "FLARE_CLOSE".to_owned());
    }
    let count = digit_slices.len();
    let mut width = 1usize;
    let mut base = 1usize;
    while 9usize.saturating_mul(base) <= count {
        width += 1;
        base = base.saturating_mul(10);
    }
    let window = count + 1;
    let mut used = vec![false; window];
    for digits in digit_slices {
        if digits.len() >= width {
            if let Ok(value) = digits[..width].parse::<usize>() {
                if let Some(offset) = value.checked_sub(base) {
                    if offset < window {
                        used[offset] = true;
                    }
                }
            }
        }
    }
    let offset = used
        .iter()
        .position(|&taken| !taken)
        .expect("pigeonhole guarantees an unused fixed-width suffix");
    let suffix = base + offset;
    (format!("flare_close{suffix}"), format!("FLARE_CLOSE{suffix}"))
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
            });
        }
        tokens.push(Tok {
            kind: TokKind::EOF,
            line: self.line,
            col: self.col,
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
            .is_some_and(|b| {
                b.is_ascii_lowercase()
                    || b.is_ascii_digit()
                    || *b == b'_'
                    || (*b == b'-' && bytes.get(i + 1) != Some(&b'>'))
            })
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
            .is_some_and(|b| {
                b.is_ascii_uppercase()
                    || b.is_ascii_digit()
                    || *b == b'_'
                    || (*b == b'-' && bytes.get(i + 1) != Some(&b'>'))
            })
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
    depth: usize,
}

impl LarkParser {
    fn new(source: &str) -> Result<Self> {
        Ok(Self {
            tokens: Lexer::new(source).lex()?,
            pos: 0,
            depth: 0,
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
        let mut names = Vec::new();
        while !matches!(self.peek().kind, TokKind::Newline | TokKind::EOF) {
            names.push(self.parse_name_raw()?);
        }
        if names.is_empty() {
            return Err(self.error(&tok, "%declare requires at least one name"));
        }
        Ok(format!("%declare {}", names.join(" ")))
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
        while self.match_vbar() {
            aliases.push(self.parse_alias(def_col, in_group)?);
        }
        Ok(Expansions(aliases))
    }

    fn match_vbar(&mut self) -> bool {
        if matches!(self.peek().kind, TokKind::VBar) {
            self.advance();
            return true;
        }
        if matches!(self.peek().kind, TokKind::Newline) {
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
        match self.tokens.get(idx + 1).map(|t| &t.kind) {
            Some(TokKind::Colon | TokKind::Dot | TokKind::DoubleColon | TokKind::LBracket) => true,
            Some(TokKind::LBrace) => !matches!(
                self.tokens.get(idx + 2).map(|t| &t.kind),
                Some(TokKind::Comma | TokKind::Number(_))
            ),
            _ => false,
        }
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
                if let Some(upper) = max
                    && upper < min
                {
                    return Err(self.error_here("range maximum is less than minimum"));
                }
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

    fn with_nesting<T>(&mut self, parse: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        if self.depth >= MAX_LARK_DEPTH {
            return Err(self.error_here(format!(
                "custom tool Lark grammar exceeds maximum nesting depth ({MAX_LARK_DEPTH})"
            )));
        }
        self.depth += 1;
        let result = parse(self);
        self.depth -= 1;
        result
    }

    fn parse_atom(&mut self, def_col: usize, _in_group: bool) -> Result<Atom> {
        if matches!(self.peek().kind, TokKind::Tilde) {
            self.advance();
            let atom = self.with_nesting(|parser| parser.parse_atom_body(def_col))?;
            Ok(Atom::Not(Box::new(atom)))
        } else {
            self.parse_atom_body(def_col)
        }
    }

    fn parse_atom_body(&mut self, def_col: usize) -> Result<Atom> {
        let atom = match self.peek().kind.clone() {
            TokKind::LParen => {
                self.advance();
                let expansions = self.with_nesting(|parser| {
                    let expansions = parser.parse_expansions(def_col, true)?;
                    parser.expect(TokKind::RParen)?;
                    Ok(expansions)
                })?;
                Atom::Group(expansions)
            }
            TokKind::LBracket => {
                self.advance();
                let expansions = self.with_nesting(|parser| {
                    let expansions = parser.parse_expansions(def_col, true)?;
                    parser.expect(TokKind::RBracket)?;
                    Ok(expansions)
                })?;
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
        Ok(atom)
    }
}

pub(super) fn regex_can_be_empty(pattern: &str, flags: &str) -> Result<bool> {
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

#[derive(Clone, Copy)]
enum TerminalSource {
    Ast(usize),
    Extra(usize),
}

struct Rewriter<'a> {
    ast: GrammarAst,
    close_delimiter: ParameterClose<'a>,
    forbid_expr: Option<String>,
    lower: String,
    upper: String,
    rule_names: HashSet<String>,
    terminal_names: HashSet<String>,
    imported_sources: HashMap<String, String>,
    terminal_def_index: HashMap<String, TerminalSource>,
    rewritten_rules: HashMap<String, RuleDef>,
    rule_order: Vec<String>,
    extra_terminals: Vec<TerminalDef>,
    hoist_cache: HashMap<String, String>,
    terminal_nullable: HashMap<String, bool>,
    terminal_needs_close_cache: HashMap<String, bool>,
    terminal_nonempty_cache: HashMap<String, bool>,
    rule_nullable: HashMap<String, bool>,
    rule_closable: HashMap<String, bool>,
    regex_nullable: HashMap<(String, String), bool>,
    close_terminal_cache: HashMap<String, String>,
    closed_rule_cache: HashMap<String, String>,
    closed_rule_queue: VecDeque<String>,
    nonempty_terminal_cache: HashMap<String, String>,
    generated_lines: Vec<String>,
    generated_bytes: usize,
    close_terminal_index: usize,
    seq_rule_index: usize,
    u_start_name: String,
    skip_opt: Option<String>,
    empty_close_emitted: bool,
    skip_close_emitted: bool,
    overlap_builder: RegexBuilder,
    overlap_any_bytes: Option<ExprRef>,
    overlap_nonempty_bytes: Option<ExprRef>,
    terminal_expr_memo: HashMap<String, Option<ExprRef>>,
    overlap_steps: usize,
    overlap_dfa_checks: usize,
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
            imported_sources: HashMap::new(),
            terminal_def_index: HashMap::new(),
            rewritten_rules: HashMap::new(),
            rule_order: Vec::new(),
            extra_terminals: Vec::new(),
            hoist_cache: HashMap::new(),
            terminal_nullable: HashMap::new(),
            terminal_needs_close_cache: HashMap::new(),
            terminal_nonempty_cache: HashMap::new(),
            rule_nullable: HashMap::new(),
            rule_closable: HashMap::new(),
            regex_nullable: HashMap::new(),
            close_terminal_cache: HashMap::new(),
            closed_rule_cache: HashMap::new(),
            closed_rule_queue: VecDeque::new(),
            nonempty_terminal_cache: HashMap::new(),
            generated_lines: Vec::new(),
            generated_bytes: 0,
            close_terminal_index: 0,
            seq_rule_index: 0,
            u_start_name,
            skip_opt: None,
            empty_close_emitted: false,
            skip_close_emitted: false,
            overlap_builder: RegexBuilder::new(),
            overlap_any_bytes: None,
            overlap_nonempty_bytes: None,
            terminal_expr_memo: HashMap::new(),
            overlap_steps: 0,
            overlap_dfa_checks: 0,
        }
    }

    fn check_budget(&self, additional: usize) -> Result<()> {
        if self.generated_bytes.saturating_add(additional) > MAX_GRAMMAR_BYTES {
            return Err(grammar_err(format!(
                "rewritten custom tool Lark grammar exceeds {MAX_GRAMMAR_BYTES} bytes"
            )));
        }
        Ok(())
    }

    fn push_generated_line(&mut self, line: String) -> Result<()> {
        self.check_budget(line.len())?;
        self.generated_bytes += line.len();
        self.generated_lines.push(line);
        Ok(())
    }

    fn emit_seq_rule(&mut self, body: String) -> Result<String> {
        let name = format!("{}_seq_{}", self.lower, self.seq_rule_index);
        self.seq_rule_index += 1;
        self.push_generated_line(format!("{name}: {body}\n"))?;
        Ok(name)
    }

    fn rewrite(mut self) -> Result<String> {
        self.collect_names()?;
        self.normalize_rules()?;
        self.compute_nullability()?;
        if !self.ast.ignores.is_empty() && self.ignore_can_be_nonempty()? {
            self.skip_opt = self.build_skip_opt();
            self.split_nullable_terminals_in_rules()?;
        }
        self.compute_rule_closable()?;
        let start_name = self.u_start_name.clone();
        let start_nullable = self
            .rule_nullable
            .get(&start_name)
            .copied()
            .unwrap_or(false);
        let closed_start = self.close_reachable_rules(&start_name)?;
        let start_line = match (closed_start, start_nullable) {
            (Some(closed), true) => {
                let empty_close = self.ensure_empty_close()?;
                format!("start: {closed} | {empty_close}\n")
            }
            (Some(closed), false) => format!("start: {closed}\n"),
            (None, true) => {
                let empty_close = self.ensure_empty_close()?;
                format!("start: {empty_close}\n")
            }
            (None, false) => {
                return Err(grammar_err(
                    "custom tool Lark grammar 'start' rule cannot derive any string",
                ));
            }
        };
        self.push_generated_line(start_line)?;

        let mut out = String::new();
        self.emit_imports(&mut out)?;
        for declare in &self.ast.declares {
            push_out(&mut out, declare)?;
            push_out(&mut out, "\n")?;
        }
        if let Some(forbid_expr) = &self.forbid_expr {
            let line = format!(
                "{}_NO_DELIM: /(?s:.*)/ & ~(/(?s:.*)/ ({forbid_expr}) /(?s:.*)/)\n",
                self.upper
            );
            push_out(&mut out, &line)?;
        }
        for terminal in &self.ast.terminals {
            self.emit_terminal_def(&mut out, terminal)?;
        }
        for terminal in &self.extra_terminals {
            self.emit_terminal_def(&mut out, terminal)?;
        }
        if self.skip_opt.is_some() {
            let combined = self
                .combined_ignore_expr()
                .expect("active skip_opt has a combined ignore expression");
            let line = if self.forbid_expr.is_some() {
                format!(
                    "{}_SKIP_RUN: ((({combined})+) & /(?s:.+)/ & {}_NO_DELIM)\n{}_skip_opt: {}_SKIP_RUN?\n",
                    self.upper, self.upper, self.lower, self.upper
                )
            } else {
                format!(
                    "{}_SKIP_RUN: ((({combined})+) & /(?s:.+)/)\n{}_skip_opt: {}_SKIP_RUN?\n",
                    self.upper, self.lower, self.upper
                )
            };
            push_out(&mut out, &line)?;
        }
        for name in &self.rule_order {
            let rule = self.rewritten_rules.get(name).unwrap();
            let line = format!(
                "{}{}{}: {}\n",
                rule.modifiers,
                rule.name,
                rule.priority
                    .as_ref()
                    .map_or_else(String::new, |p| format!(".{p}")),
                self.render_rule_expansions(&rule.expansions),
            );
            push_out(&mut out, &line)?;
        }
        for line in &self.generated_lines {
            push_out(&mut out, line)?;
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
        for (index, terminal) in self.ast.terminals.iter().enumerate() {
            if !self.terminal_names.insert(terminal.name.clone()) {
                return Err(grammar_err(format!(
                    "custom tool Lark grammar has duplicate terminal {:?}",
                    terminal.name
                )));
            }
            self.terminal_def_index
                .insert(terminal.name.clone(), TerminalSource::Ast(index));
        }
        for import in &self.ast.imports {
            let base = import.path.trim_start_matches('.');
            let entries: Vec<(String, String)> = if let Some(names) = &import.names {
                names
                    .iter()
                    .map(|name| (name.clone(), format!("{base}.{name}")))
                    .collect()
            } else if let Some(alias) = &import.alias {
                vec![(alias.clone(), base.to_owned())]
            } else {
                vec![(
                    import
                        .path
                        .rsplit('.')
                        .next()
                        .unwrap_or_default()
                        .to_owned(),
                    base.to_owned(),
                )]
            };
            for (local, source) in entries {
                if !self.terminal_names.insert(local.clone()) {
                    return Err(grammar_err(format!(
                        "custom tool Lark grammar has duplicate terminal {:?}",
                        local
                    )));
                }
                self.imported_sources.insert(local, source);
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
        self.terminal_def_index
            .insert(name.clone(), TerminalSource::Extra(index));
        self.hoist_cache.insert(key, name.clone());
        name
    }

    fn terminal_expansions(&self, name: &str) -> Option<&Expansions> {
        match self.terminal_def_index.get(name).copied()? {
            TerminalSource::Ast(index) => Some(&self.ast.terminals[index].expansions),
            TerminalSource::Extra(index) => Some(&self.extra_terminals[index].expansions),
        }
    }

    fn compute_nullability(&mut self) -> Result<()> {
        self.compute_terminal_nullability()?;
        self.compute_rule_nullability()?;
        Ok(())
    }

    fn compute_terminal_nullability(&mut self) -> Result<()> {
        let mut names: Vec<String> = self.terminal_def_index.keys().cloned().collect();
        names.sort();
        // Iterative 3-color DFS over terminal definitions avoids unbounded call
        // depth on long flat chains while detecting circular terminal references.
        // Map entries: false = active on current path, true = completed.
        let mut state: HashMap<String, bool> = HashMap::with_capacity(names.len());
        let mut stack: Vec<(String, bool)> = Vec::new();
        for root in names {
            if state.contains_key(&root) {
                continue;
            }
            stack.push((root, false));
            while let Some((name, expanded)) = stack.pop() {
                if expanded {
                    if state.get(&name) == Some(&true) {
                        continue;
                    }
                    let expansions = self.terminal_expansions(&name).cloned().unwrap();
                    let nullable = self.terminal_expansions_nullable(&expansions)?;
                    self.terminal_nullable.insert(name.clone(), nullable);
                    state.insert(name, true);
                    continue;
                }
                match state.get(&name).copied() {
                    Some(true) => continue,
                    Some(false) => {
                        return Err(grammar_err(format!(
                            "custom tool Lark grammar has a circular terminal reference to {name:?}"
                        )));
                    }
                    None => {}
                }
                state.insert(name.clone(), false);
                stack.push((name.clone(), true));
                let mut deps = Vec::new();
                if let Some(expansions) = self.terminal_expansions(&name) {
                    collect_terminal_refs(expansions, &mut deps);
                }
                for dep in deps.into_iter().rev() {
                    if !self.terminal_def_index.contains_key(&dep) {
                        continue;
                    }
                    match state.get(&dep).copied() {
                        Some(true) => {}
                        Some(false) => {
                            return Err(grammar_err(format!(
                                "custom tool Lark grammar has a circular terminal reference to {dep:?}"
                            )));
                        }
                        None => stack.push((dep, false)),
                    }
                }
            }
        }
        for imported in self.imported_sources.keys() {
            self.terminal_nullable.insert(imported.clone(), false);
        }
        Ok(())
    }

    fn compute_rule_nullability(&mut self) -> Result<()> {
        let rule_count = self.rule_order.len();
        let mut rule_index: HashMap<String, usize> = HashMap::with_capacity(rule_count);
        for (idx, name) in self.rule_order.iter().enumerate() {
            rule_index.insert(name.clone(), idx);
        }
        let mut graph = NullableGraph::new(rule_count);
        for (idx, name) in self.rule_order.iter().enumerate() {
            let expansions = &self.rewritten_rules[name].expansions;
            match self.compile_nullable_expansions(expansions, &rule_index, &mut graph)? {
                NullableNode::Const(true) => graph.mark_true(idx),
                NullableNode::Const(false) => {}
                NullableNode::Id(child) => graph.parents[child].push(idx),
            }
        }
        graph.propagate();
        for (idx, name) in self.rule_order.iter().enumerate() {
            self.rule_nullable
                .insert(name.clone(), graph.remaining[idx] == 0);
        }
        Ok(())
    }

    fn compile_nullable_expansions(
        &self,
        expansions: &Expansions,
        rule_index: &HashMap<String, usize>,
        graph: &mut NullableGraph,
    ) -> Result<NullableNode> {
        let mut ids = Vec::new();
        for alias in &expansions.0 {
            match self.compile_nullable_alias(alias, rule_index, graph)? {
                NullableNode::Const(true) => return Ok(NullableNode::Const(true)),
                NullableNode::Const(false) => {}
                NullableNode::Id(id) => ids.push(id),
            }
        }
        match ids.len() {
            0 => Ok(NullableNode::Const(false)),
            1 => Ok(NullableNode::Id(ids[0])),
            _ => {
                let or_id = graph.add_node(1);
                for id in ids {
                    graph.parents[id].push(or_id);
                }
                Ok(NullableNode::Id(or_id))
            }
        }
    }

    fn compile_nullable_alias(
        &self,
        alias: &Alias,
        rule_index: &HashMap<String, usize>,
        graph: &mut NullableGraph,
    ) -> Result<NullableNode> {
        let mut ids = Vec::new();
        for expansion in &alias.conjuncts {
            match self.compile_nullable_expansion(expansion, rule_index, graph)? {
                NullableNode::Const(false) => return Ok(NullableNode::Const(false)),
                NullableNode::Const(true) => {}
                NullableNode::Id(id) => ids.push(id),
            }
        }
        match ids.len() {
            0 => Ok(NullableNode::Const(true)),
            1 => Ok(NullableNode::Id(ids[0])),
            _ => {
                let and_id = graph.add_node(ids.len() as u32);
                for id in ids {
                    graph.parents[id].push(and_id);
                }
                Ok(NullableNode::Id(and_id))
            }
        }
    }

    fn compile_nullable_expansion(
        &self,
        expansion: &Expansion,
        rule_index: &HashMap<String, usize>,
        graph: &mut NullableGraph,
    ) -> Result<NullableNode> {
        let mut ids = Vec::new();
        for expr in &expansion.0 {
            match self.compile_nullable_expr(expr, rule_index, graph)? {
                NullableNode::Const(false) => return Ok(NullableNode::Const(false)),
                NullableNode::Const(true) => {}
                NullableNode::Id(id) => ids.push(id),
            }
        }
        match ids.len() {
            0 => Ok(NullableNode::Const(true)),
            1 => Ok(NullableNode::Id(ids[0])),
            _ => {
                let and_id = graph.add_node(ids.len() as u32);
                for id in ids {
                    graph.parents[id].push(and_id);
                }
                Ok(NullableNode::Id(and_id))
            }
        }
    }

    fn compile_nullable_expr(
        &self,
        expr: &Expr,
        rule_index: &HashMap<String, usize>,
        graph: &mut NullableGraph,
    ) -> Result<NullableNode> {
        if let Some(range) = expr.range {
            if range.min == 0 {
                return Ok(NullableNode::Const(true));
            }
        } else if let Some(op) = expr.op {
            if matches!(op, '?' | '*') {
                return Ok(NullableNode::Const(true));
            }
        }
        self.compile_nullable_atom(&expr.atom, rule_index, graph)
    }

    fn compile_nullable_atom(
        &self,
        atom: &Atom,
        rule_index: &HashMap<String, usize>,
        graph: &mut NullableGraph,
    ) -> Result<NullableNode> {
        match atom {
            Atom::Group(expansions) => {
                self.compile_nullable_expansions(expansions, rule_index, graph)
            }
            Atom::Maybe(_) => Ok(NullableNode::Const(true)),
            Atom::Not(_) => Err(grammar_err(
                "unexpected unhoisted negation atom in custom tool Lark rewrite",
            )),
            Atom::Value(value) => match value {
                Value::LiteralString { decoded, .. } => Ok(NullableNode::Const(decoded.is_empty())),
                Value::LiteralRegex { .. } | Value::LiteralRange { .. } => {
                    Ok(NullableNode::Const(false))
                }
                Value::Name(name) => {
                    if let Some(&rule_id) = rule_index.get(name) {
                        Ok(NullableNode::Id(rule_id))
                    } else if let Some(&nullable) = self.terminal_nullable.get(name) {
                        Ok(NullableNode::Const(nullable))
                    } else {
                        Ok(NullableNode::Const(false))
                    }
                }
            },
        }
    }

    fn compute_rule_closable(&mut self) -> Result<()> {
        self.rule_closable.clear();
        let rule_count = self.rule_order.len();
        let mut rule_index: HashMap<String, usize> = HashMap::with_capacity(rule_count);
        for (idx, name) in self.rule_order.iter().enumerate() {
            rule_index.insert(name.clone(), idx);
        }
        let mut closable = vec![false; rule_count];
        let mut rev_deps: Vec<Vec<usize>> = vec![Vec::new(); rule_count];
        let mut queue: VecDeque<usize> = VecDeque::new();
        for (idx, name) in self.rule_order.iter().enumerate() {
            let expansions = &self.rewritten_rules[name].expansions;
            let mut deps = Vec::new();
            let direct =
                self.collect_closable_expansions(expansions, &rule_index, &mut deps)?;
            if direct {
                closable[idx] = true;
                queue.push_back(idx);
            } else {
                for dep in deps {
                    rev_deps[dep].push(idx);
                }
            }
        }
        while let Some(dep) = queue.pop_front() {
            for &parent in &rev_deps[dep] {
                if !closable[parent] {
                    closable[parent] = true;
                    queue.push_back(parent);
                }
            }
        }
        for (idx, name) in self.rule_order.iter().enumerate() {
            self.rule_closable.insert(name.clone(), closable[idx]);
        }
        Ok(())
    }

    fn suffix_close_start(&self, exprs: &[Expr]) -> Result<usize> {
        for i in (1..exprs.len()).rev() {
            if !self.rule_expr_nullable(&exprs[i])? {
                return Ok(i);
            }
        }
        Ok(0)
    }

    fn collect_closable_expansions(
        &self,
        expansions: &Expansions,
        rule_index: &HashMap<String, usize>,
        deps: &mut Vec<usize>,
    ) -> Result<bool> {
        for alias in &expansions.0 {
            if alias.conjuncts.len() != 1 {
                continue;
            }
            if self.collect_closable_expansion(&alias.conjuncts[0].0, rule_index, deps)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn collect_closable_expansion(
        &self,
        exprs: &[Expr],
        rule_index: &HashMap<String, usize>,
        deps: &mut Vec<usize>,
    ) -> Result<bool> {
        if exprs.is_empty() {
            return Ok(false);
        }
        let k = self.suffix_close_start(exprs)?;
        for expr in &exprs[k..] {
            if self.collect_closable_expr(expr, rule_index, deps)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn collect_closable_expr(
        &self,
        expr: &Expr,
        rule_index: &HashMap<String, usize>,
        deps: &mut Vec<usize>,
    ) -> Result<bool> {
        if matches!(expr.range, Some(QuantRange { min: 0, max: Some(0) })) {
            return Ok(false);
        }
        self.collect_closable_atom(&expr.atom, rule_index, deps)
    }

    fn collect_closable_atom(
        &self,
        atom: &Atom,
        rule_index: &HashMap<String, usize>,
        deps: &mut Vec<usize>,
    ) -> Result<bool> {
        match atom {
            Atom::Group(expansions) | Atom::Maybe(expansions) => {
                self.collect_closable_expansions(expansions, rule_index, deps)
            }
            Atom::Not(_) => Ok(true),
            Atom::Value(value) => match value {
                Value::LiteralString { decoded, .. } => Ok(!decoded.is_empty()),
                Value::LiteralRegex { .. } | Value::LiteralRange { .. } => Ok(true),
                Value::Name(name) => {
                    if let Some(&dep) = rule_index.get(name) {
                        deps.push(dep);
                        Ok(false)
                    } else {
                        Ok(true)
                    }
                }
            },
        }
    }

    fn split_nullable_terminals_in_rules(&mut self) -> Result<()> {
        let names = self.rule_order.clone();
        for name in names {
            let expansions = self.rewritten_rules[&name].expansions.clone();
            let rewritten = self.split_nullable_expansions(&expansions)?;
            self.rewritten_rules.get_mut(&name).unwrap().expansions = rewritten;
        }
        Ok(())
    }

    fn split_nullable_expansions(&mut self, expansions: &Expansions) -> Result<Expansions> {
        let mut aliases = Vec::with_capacity(expansions.0.len());
        for alias in &expansions.0 {
            let mut conjuncts = Vec::with_capacity(alias.conjuncts.len());
            for expansion in &alias.conjuncts {
                let mut exprs = Vec::with_capacity(expansion.0.len());
                for expr in &expansion.0 {
                    exprs.push(Expr {
                        atom: self.split_nullable_atom(&expr.atom)?,
                        op: expr.op,
                        range: expr.range,
                    });
                }
                conjuncts.push(Expansion(exprs));
            }
            aliases.push(Alias {
                conjuncts,
                alias: alias.alias.clone(),
            });
        }
        Ok(Expansions(aliases))
    }

    fn split_nullable_atom(&mut self, atom: &Atom) -> Result<Atom> {
        match atom {
            Atom::Group(expansions) => Ok(Atom::Group(self.split_nullable_expansions(expansions)?)),
            Atom::Maybe(expansions) => Ok(Atom::Maybe(self.split_nullable_expansions(expansions)?)),
            Atom::Not(_) => Ok(atom.clone()),
            Atom::Value(Value::Name(name))
                if !self.rewritten_rules.contains_key(name)
                    && self.terminal_nullable.get(name).copied().unwrap_or(false) =>
            {
                if !self.terminal_can_be_nonempty(name)? {
                    return Ok(Atom::Value(Value::LiteralString {
                        raw: "\"\"".to_owned(),
                        decoded: String::new(),
                    }));
                }
                let ne_name = self.hoist_nonempty_terminal(name);
                Ok(Atom::Maybe(Expansions(vec![Alias {
                    conjuncts: vec![Expansion(vec![Expr {
                        atom: Atom::Value(Value::Name(ne_name)),
                        op: None,
                        range: None,
                    }])],
                    alias: None,
                }])))
            }
            Atom::Value(_) => Ok(atom.clone()),
        }
    }

    fn hoist_nonempty_terminal(&mut self, terminal_name: &str) -> String {
        if let Some(ne_name) = self.nonempty_terminal_cache.get(terminal_name) {
            return ne_name.clone();
        }
        let index = self.nonempty_terminal_cache.len();
        let ne_name = format!("{}_NE_{index}", self.upper);
        let expansions = Expansions(vec![Alias {
            conjuncts: vec![
                Expansion(vec![Expr {
                    atom: Atom::Value(Value::Name(terminal_name.to_owned())),
                    op: None,
                    range: None,
                }]),
                Expansion(vec![Expr {
                    atom: Atom::Value(Value::LiteralRegex {
                        raw: "/(?s:.+)/".to_owned(),
                        pattern: "(?s:.+)".to_owned(),
                        flags: String::new(),
                    }),
                    op: None,
                    range: None,
                }]),
            ],
            alias: None,
        }]);
        let extra_index = self.extra_terminals.len();
        self.extra_terminals.push(TerminalDef {
            name: ne_name.clone(),
            priority: None,
            expansions,
        });
        self.terminal_def_index
            .insert(ne_name.clone(), TerminalSource::Extra(extra_index));
        self.terminal_nullable.insert(ne_name.clone(), false);
        self.nonempty_terminal_cache
            .insert(terminal_name.to_owned(), ne_name.clone());
        ne_name
    }

    fn terminal_expansions_nullable(&mut self, expansions: &Expansions) -> Result<bool> {
        for alias in &expansions.0 {
            let mut alias_nullable = true;
            for expansion in &alias.conjuncts {
                if !self.terminal_expansion_nullable(expansion)? {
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

    fn terminal_expansion_nullable(&mut self, expansion: &Expansion) -> Result<bool> {
        for expr in &expansion.0 {
            if !self.terminal_expr_nullable(expr)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn terminal_expr_nullable(&mut self, expr: &Expr) -> Result<bool> {
        if let Some(range) = expr.range {
            if range.min == 0 {
                return Ok(true);
            }
        } else if let Some(op) = expr.op {
            if matches!(op, '?' | '*') {
                return Ok(true);
            }
        }
        self.terminal_atom_nullable(&expr.atom)
    }

    fn terminal_atom_nullable(&mut self, atom: &Atom) -> Result<bool> {
        match atom {
            Atom::Group(expansions) => self.terminal_expansions_nullable(expansions),
            Atom::Maybe(_) => Ok(true),
            Atom::Not(inner) => Ok(!self.terminal_atom_nullable(inner)?),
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
                Value::Name(name) => Ok(self.terminal_nullable.get(name).copied().unwrap_or(false)),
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

    fn combined_ignore_expr(&self) -> Option<String> {
        if self.ast.ignores.is_empty() {
            return None;
        }
        let parts: Vec<String> = self
            .ast
            .ignores
            .iter()
            .map(|expansions| format!("({})", render_expansions(expansions)))
            .collect();
        Some(parts.join(" | "))
    }

    fn build_skip_opt(&self) -> Option<String> {
        let combined = self.combined_ignore_expr()?;
        if self.forbid_expr.is_some() {
            Some(format!("((({combined})*) & {}_NO_DELIM)", self.upper))
        } else {
            Some(format!("({combined})*"))
        }
    }

    fn emit_imports(&self, out: &mut String) -> Result<()> {
        let mut counter = 0usize;
        for import in &self.ast.imports {
            if self.forbid_expr.is_none() {
                if let Some(names) = &import.names {
                    let line = format!(
                        "%import {} ({})\n",
                        import.path,
                        names.join(", ")
                    );
                    push_out(out, &line)?;
                } else if let Some(alias) = &import.alias {
                    let line = format!("%import {} -> {alias}\n", import.path);
                    push_out(out, &line)?;
                } else {
                    let line = format!("%import {}\n", import.path);
                    push_out(out, &line)?;
                }
                continue;
            }
            if let Some(names) = &import.names {
                for name in names {
                    let alias = format!("{}_IMP_{counter}_{name}", self.upper);
                    counter += 1;
                    let import_line = format!("%import {}.{} -> {alias}\n", import.path, name);
                    push_out(out, &import_line)?;
                    let alias_line = format!(
                        "{name}: ({alias}) & {}_NO_DELIM\n",
                        self.upper
                    );
                    push_out(out, &alias_line)?;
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
                let import_line = format!("%import {} -> {alias}\n", import.path);
                push_out(out, &import_line)?;
                let alias_line = format!(
                    "{local}: ({alias}) & {}_NO_DELIM\n",
                    self.upper
                );
                push_out(out, &alias_line)?;
            }
        }
        Ok(())
    }

    fn emit_terminal_def(&self, out: &mut String, terminal: &TerminalDef) -> Result<()> {
        let expr = render_expansions(&terminal.expansions);
        let priority = terminal
            .priority
            .as_ref()
            .map_or_else(String::new, |p| format!(".{p}"));
        let line = if self.forbid_expr.is_some() {
            format!(
                "{}{priority}: ({expr}) & {}_NO_DELIM\n",
                terminal.name, self.upper
            )
        } else {
            format!("{}{priority}: ({expr})\n", terminal.name)
        };
        push_out(out, &line)
    }

    fn ensure_empty_close(&mut self) -> Result<String> {
        let empty_close = format!("{}_empty_close", self.lower);
        if self.empty_close_emitted {
            return Ok(empty_close);
        }
        self.empty_close_emitted = true;
        match (self.close_delimiter, self.skip_opt.as_deref()) {
            (ParameterClose::Text(close), Some(skip)) => {
                let close_lit = serde_json::to_string(close).unwrap();
                self.push_generated_line(format!(
                    "{}_EMPTY_CLOSE: ({skip})\n{empty_close}[suffix={close_lit}]: {}_EMPTY_CLOSE\n",
                    self.upper, self.upper
                ))?;
            }
            (ParameterClose::Text(close), None) => {
                let close_lit = serde_json::to_string(close).unwrap();
                self.push_generated_line(format!("{empty_close}: {close_lit}\n"))?;
            }
            (ParameterClose::Dsml(id, tail), Some(skip)) => {
                let tail_lit = serde_json::to_string(tail).unwrap();
                self.push_generated_line(format!(
                    "{}_EMPTY_CLOSE: ({skip}) \"</\"\n{empty_close}: {}_EMPTY_CLOSE <[{id}]> {tail_lit}\n",
                    self.upper, self.upper
                ))?;
            }
            (ParameterClose::Dsml(id, tail), None) => {
                let tail_lit = serde_json::to_string(tail).unwrap();
                self.push_generated_line(format!(
                    "{empty_close}: \"</\" <[{id}]> {tail_lit}\n"
                ))?;
            }
            (ParameterClose::Token(id), Some(skip)) => {
                self.push_generated_line(format!(
                    "{}_EMPTY_CLOSE: ({skip}) & /(?s:.+)/\n{empty_close}: ({}_EMPTY_CLOSE)? <[{id}]>\n",
                    self.upper, self.upper
                ))?;
            }
            (ParameterClose::Token(id), None) => {
                self.push_generated_line(format!("{empty_close}: <[{id}]>\n"))?;
            }
        }
        Ok(empty_close)
    }

    fn ensure_skip_close(&mut self) -> Result<String> {
        let skip_close = format!("{}_skip_close", self.lower);
        if self.skip_close_emitted {
            return Ok(skip_close);
        }
        self.skip_close_emitted = true;
        match self.close_delimiter {
            ParameterClose::Text(close) => {
                let close_lit = serde_json::to_string(close).unwrap();
                self.push_generated_line(format!(
                    "{}_SKIP_CLOSE: {}_SKIP_RUN\n{skip_close}[suffix={close_lit}]: {}_SKIP_CLOSE\n",
                    self.upper, self.upper, self.upper
                ))?;
            }
            ParameterClose::Dsml(id, tail) => {
                let tail_lit = serde_json::to_string(tail).unwrap();
                self.push_generated_line(format!(
                    "{}_SKIP_CLOSE: {}_SKIP_RUN \"</\"\n{skip_close}: {}_SKIP_CLOSE <[{id}]> {tail_lit}\n",
                    self.upper, self.upper, self.upper
                ))?;
            }
            ParameterClose::Token(id) => {
                self.push_generated_line(format!(
                    "{}_SKIP_CLOSE: ({}_SKIP_RUN) & /(?s:.+)/\n{skip_close}: ({}_SKIP_CLOSE)? <[{id}]>\n",
                    self.upper, self.upper, self.upper
                ))?;
            }
        }
        Ok(skip_close)
    }

    fn render_rule_expansions(&self, expansions: &Expansions) -> String {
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
                            .map(|expr| self.render_rule_expr(expr))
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

    fn render_rule_expr(&self, expr: &Expr) -> String {
        let atom = self.render_rule_atom(&expr.atom);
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

    fn render_rule_atom(&self, atom: &Atom) -> String {
        match atom {
            Atom::Group(expansions) => format!("({})", self.render_rule_expansions(expansions)),
            Atom::Maybe(expansions) => format!("[{}]", self.render_rule_expansions(expansions)),
            Atom::Value(value) => match value {
                Value::Name(name)
                    if self.skip_opt.is_some() && !self.rewritten_rules.contains_key(name) =>
                {
                    format!("({}_skip_opt {name})", self.lower)
                }
                other => render_value(other),
            },
            Atom::Not(inner) => format!("~{}", self.render_rule_atom(inner)),
        }
    }

    fn closed_rule_name(&self, emitted_name: &str) -> String {
        if emitted_name == self.u_start_name {
            format!("{}_c_start", self.lower)
        } else {
            format!("{}_c_{emitted_name}", self.lower)
        }
    }

    fn queue_closed_rule(&mut self, emitted_name: &str) -> Result<Option<String>> {
        if !self.rewritten_rules.contains_key(emitted_name) {
            return Err(grammar_err(format!(
                "custom tool Lark grammar references unknown rule {emitted_name:?}"
            )));
        }
        if !self.rule_closable.get(emitted_name).copied().unwrap_or(false) {
            return Ok(None);
        }
        if let Some(closed_name) = self.closed_rule_cache.get(emitted_name) {
            return Ok(Some(closed_name.clone()));
        }
        let closed_name = self.closed_rule_name(emitted_name);
        self.closed_rule_cache
            .insert(emitted_name.to_owned(), closed_name.clone());
        self.closed_rule_queue.push_back(emitted_name.to_owned());
        Ok(Some(closed_name))
    }

    fn close_reachable_rules(&mut self, start_name: &str) -> Result<Option<String>> {
        let Some(closed_start) = self.queue_closed_rule(start_name)? else {
            return Ok(None);
        };
        while let Some(emitted_name) = self.closed_rule_queue.pop_front() {
            let closed_name = self.closed_rule_name(&emitted_name);
            let rule = self.rewritten_rules.get(&emitted_name).cloned().unwrap();
            let body = self.close_expansions(&rule.expansions)?.ok_or_else(|| {
                grammar_err(format!(
                    "custom tool Lark grammar rule {emitted_name:?} cannot reach closing delimiter"
                ))
            })?;
            self.push_generated_line(format!("{closed_name}: {body}\n"))?;
        }
        Ok(Some(closed_start))
    }

    fn close_expansions(&mut self, expansions: &Expansions) -> Result<Option<String>> {
        let mut alternatives = Vec::new();
        let mut alt_bytes = 0usize;
        for alias in &expansions.0 {
            if alias.conjuncts.len() != 1 {
                return Err(grammar_err(
                    "conjunction '&' is only supported inside terminal definitions",
                ));
            }
            let Some(alternative) = self.close_expansion(&alias.conjuncts[0].0)? else {
                continue;
            };
            alt_bytes = alt_bytes.saturating_add(alternative.len());
            self.check_budget(alt_bytes)?;
            alternatives.push(alternative);
        }
        if alternatives.is_empty() {
            return Ok(None);
        }
        Ok(Some(alternatives.join(" | ")))
    }

    fn close_expansion(&mut self, exprs: &[Expr]) -> Result<Option<String>> {
        if exprs.is_empty() {
            return Ok(None);
        }
        if exprs.len() == 1 {
            return self.close_expr(&exprs[0]);
        }
        let n = exprs.len();
        let k = self.suffix_close_start(exprs)?;
        let mut prefix = String::new();
        for (index, expr) in exprs[..k].iter().enumerate() {
            if index > 0 {
                prefix.push(' ');
            }
            prefix.push_str(&self.render_rule_expr(expr));
            self.check_budget(prefix.len())?;
        }
        if k == n - 1 {
            let Some(close) = self.close_expr(&exprs[n - 1])? else {
                return Ok(None);
            };
            if prefix.is_empty() {
                self.check_budget(close.len())?;
                return Ok(Some(close));
            }
            self.check_budget(prefix.len().saturating_add(close.len()).saturating_add(3))?;
            return Ok(Some(format!("{prefix} ({close})")));
        }
        let mut next_rule = match self.close_expr(&exprs[n - 1])? {
            Some(last_close) => Some(self.emit_seq_rule(last_close)?),
            None => None,
        };
        for i in (k + 1..n - 1).rev() {
            let close_i = self.close_expr(&exprs[i])?;
            let combined = match (next_rule.take(), close_i) {
                (Some(nr), Some(ci)) => {
                    let item = self.render_rule_expr(&exprs[i]);
                    self.check_budget(
                        item.len()
                            .saturating_add(nr.len())
                            .saturating_add(ci.len())
                            .saturating_add(6),
                    )?;
                    Some(format!("{item} {nr} | ({ci})"))
                }
                (Some(nr), None) => {
                    let item = self.render_rule_expr(&exprs[i]);
                    self.check_budget(
                        item.len().saturating_add(nr.len()).saturating_add(1),
                    )?;
                    Some(format!("{item} {nr}"))
                }
                (None, Some(ci)) => Some(ci),
                (None, None) => None,
            };
            if let Some(body) = combined {
                next_rule = Some(self.emit_seq_rule(body)?);
            }
        }
        let close_k = self.close_expr(&exprs[k])?;
        let tail = match (next_rule, close_k) {
            (Some(nr), Some(ci)) => {
                let item = self.render_rule_expr(&exprs[k]);
                self.check_budget(
                    item.len()
                        .saturating_add(nr.len())
                        .saturating_add(ci.len())
                        .saturating_add(6),
                )?;
                Some(format!("{item} {nr} | ({ci})"))
            }
            (Some(nr), None) => {
                let item = self.render_rule_expr(&exprs[k]);
                self.check_budget(item.len().saturating_add(nr.len()).saturating_add(1))?;
                Some(format!("{item} {nr}"))
            }
            (None, Some(ci)) => Some(ci),
            (None, None) => None,
        };
        let Some(tail) = tail else {
            return Ok(None);
        };
        if prefix.is_empty() {
            self.check_budget(tail.len())?;
            Ok(Some(tail))
        } else {
            let tail_rule = self.emit_seq_rule(tail)?;
            self.check_budget(
                prefix
                    .len()
                    .saturating_add(tail_rule.len())
                    .saturating_add(1),
            )?;
            Ok(Some(format!("{prefix} {tail_rule}")))
        }
    }

    fn close_expr(&mut self, expr: &Expr) -> Result<Option<String>> {
        if matches!(expr.range, Some(QuantRange { min: 0, max: Some(0) })) {
            return Ok(None);
        }
        let Some(atom_close) = self.close_atom(&expr.atom)? else {
            return Ok(None);
        };
        let atom = self.render_rule_atom(&expr.atom);
        self.check_budget(atom.len())?;
        let result = if let Some(op) = expr.op {
            match op {
                '?' => atom_close,
                '*' | '+' => {
                    self.check_budget(
                        atom.len()
                            .saturating_add(atom_close.len())
                            .saturating_add(4),
                    )?;
                    format!("{atom}* ({atom_close})")
                }
                _ => atom_close,
            }
        } else if let Some(range) = expr.range {
            match (range.min, range.max) {
                (0, Some(0)) => return Ok(None),
                (0, Some(1)) | (1, Some(1)) => atom_close,
                (0, Some(max)) => {
                    let prefix = repeat_expr(&atom, 0, Some(max - 1));
                    self.check_budget(
                        prefix
                            .len()
                            .saturating_add(atom_close.len())
                            .saturating_add(3),
                    )?;
                    format!("{prefix} ({atom_close})")
                }
                (min, Some(max)) => {
                    let prefix = repeat_expr(&atom, min - 1, Some(max - 1));
                    self.check_budget(
                        prefix
                            .len()
                            .saturating_add(atom_close.len())
                            .saturating_add(3),
                    )?;
                    format!("{prefix} ({atom_close})")
                }
                (0, None) | (1, None) => {
                    self.check_budget(
                        atom.len()
                            .saturating_add(atom_close.len())
                            .saturating_add(4),
                    )?;
                    format!("{atom}* ({atom_close})")
                }
                (min, None) => {
                    let prefix = repeat_expr(&atom, min - 1, None);
                    self.check_budget(
                        prefix
                            .len()
                            .saturating_add(atom_close.len())
                            .saturating_add(3),
                    )?;
                    format!("{prefix} ({atom_close})")
                }
            }
        } else {
            atom_close
        };
        self.check_budget(result.len())?;
        Ok(Some(result))
    }

    fn close_atom(&mut self, atom: &Atom) -> Result<Option<String>> {
        match atom {
            Atom::Group(expansions) | Atom::Maybe(expansions) => {
                let Some(inner) = self.close_expansions(expansions)? else {
                    return Ok(None);
                };
                self.check_budget(inner.len().saturating_add(2))?;
                Ok(Some(format!("({inner})")))
            }
            Atom::Not(_) => Err(grammar_err(
                "unexpected unhoisted negation atom in custom tool Lark rewrite",
            )),
            Atom::Value(value) => match value {
                Value::Name(name) => {
                    if self.rewritten_rules.contains_key(name) {
                        self.queue_closed_rule(name)
                    } else {
                        self.close_terminal(name).map(Some)
                    }
                }
                Value::LiteralString { decoded, .. } if decoded.is_empty() => Ok(None),
                other => {
                    let expr = render_value(other);
                    let name = self.hoist_terminal(
                        expr.clone(),
                        Atom::Value(other.clone()),
                    );
                    self.close_terminal(&name).map(Some)
                }
            },
        }
    }

    fn close_terminal(&mut self, terminal_name: &str) -> Result<String> {
        if let Some(rule) = self.close_terminal_cache.get(terminal_name) {
            return Ok(rule.clone());
        }
        if !self.terminal_needs_fused_close(terminal_name)? {
            let empty_close = self.ensure_empty_close()?;
            let direct = if self.skip_opt.is_some() {
                let index = self.close_terminal_index;
                self.close_terminal_index += 1;
                let rule_name = format!("{}_close_r_{index}", self.lower);
                self.push_generated_line(format!(
                    "{rule_name}: {}_skip_opt {terminal_name} {empty_close}\n",
                    self.lower
                ))?;
                rule_name
            } else {
                format!("{terminal_name} {empty_close}")
            };
            self.close_terminal_cache
                .insert(terminal_name.to_owned(), direct.clone());
            return Ok(direct);
        }
        let index = self.close_terminal_index;
        self.close_terminal_index += 1;
        let upper_name = format!("{}_CLOSE_T_{index}", self.upper);
        let rule_name = format!("{}_close_r_{index}", self.lower);
        if self.skip_opt.is_some() {
            let direct_rule = format!("{}_close_d_{index}", self.lower);
            let skip_close = self.ensure_skip_close()?;
            match self.close_delimiter {
                ParameterClose::Text(close) => {
                    let close_lit = serde_json::to_string(close).unwrap();
                    self.push_generated_line(format!(
                        "{upper_name}: {terminal_name}\n{direct_rule}[suffix={close_lit}]: {upper_name}\n{rule_name}: {}_skip_opt {direct_rule} | {}_skip_opt {terminal_name} {skip_close}\n",
                        self.lower, self.lower
                    ))?;
                }
                ParameterClose::Dsml(id, tail) => {
                    let tail_lit = serde_json::to_string(tail).unwrap();
                    self.push_generated_line(format!(
                        "{upper_name}: {terminal_name} \"</\"\n{direct_rule}: {upper_name} <[{id}]> {tail_lit}\n{rule_name}: {}_skip_opt {direct_rule} | {}_skip_opt {terminal_name} {skip_close}\n",
                        self.lower, self.lower
                    ))?;
                }
                ParameterClose::Token(id) => {
                    self.push_generated_line(format!(
                        "{direct_rule}: {terminal_name} <[{id}]>\n{rule_name}: {}_skip_opt {direct_rule} | {}_skip_opt {terminal_name} {skip_close}\n",
                        self.lower, self.lower
                    ))?;
                }
            }
        } else {
            match self.close_delimiter {
                ParameterClose::Text(close) => {
                    let close_lit = serde_json::to_string(close).unwrap();
                    self.push_generated_line(format!(
                        "{upper_name}: {terminal_name}\n{rule_name}[suffix={close_lit}]: {upper_name}\n"
                    ))?;
                }
                ParameterClose::Dsml(id, tail) => {
                    let tail_lit = serde_json::to_string(tail).unwrap();
                    self.push_generated_line(format!(
                        "{upper_name}: {terminal_name} \"</\"\n{rule_name}: {upper_name} <[{id}]> {tail_lit}\n"
                    ))?;
                }
                ParameterClose::Token(id) => {
                    self.push_generated_line(format!(
                        "{rule_name}: {terminal_name} <[{id}]>\n"
                    ))?;
                }
            }
        }
        self.close_terminal_cache
            .insert(terminal_name.to_owned(), rule_name.clone());
        Ok(rule_name)
    }

    /// Returns whether greedy `terminal_name` can consume the opening byte of the
    /// closing delimiter after matching a valid token.
    /// Self-delimiting terminals (fixed literals or `LF`) stop cleanly on their own,
    /// avoiding competing lazy-suffix and greedy lexemes with the same body.
    fn terminal_needs_fused_close(&mut self, terminal_name: &str) -> Result<bool> {
        if let Some(&cached) = self.terminal_needs_close_cache.get(terminal_name) {
            return Ok(cached);
        }
        let needed = self.compute_terminal_needs_fused_close(terminal_name)?;
        self.terminal_needs_close_cache
            .insert(terminal_name.to_owned(), needed);
        Ok(needed)
    }

    fn is_fixed_self_delimiting_terminal(&self, terminal_name: &str) -> bool {
        let Some(&source) = self.terminal_def_index.get(terminal_name) else {
            return false;
        };
        let expansions = match source {
            TerminalSource::Ast(index) => &self.ast.terminals[index].expansions,
            TerminalSource::Extra(index) => &self.extra_terminals[index].expansions,
        };
        if expansions.0.len() != 1 {
            return false;
        }
        let alias = &expansions.0[0];
        if alias.conjuncts.len() != 1 {
            return false;
        }
        let expansion = &alias.conjuncts[0];
        if expansion.0.len() != 1 {
            return false;
        }
        let expr = &expansion.0[0];
        if expr.op.is_some() || expr.range.is_some() {
            return false;
        }
        match &expr.atom {
            Atom::Value(Value::LiteralString { raw, .. }) => !raw.ends_with('i'),
            Atom::Value(Value::LiteralRange { .. }) => true,
            _ => false,
        }
    }

    fn overlap_limit_error() -> crate::Error {
        grammar_err("custom tool Lark grammar exceeds overlap analysis limits")
    }

    fn overlap_nonempty_bytes(&mut self) -> Result<ExprRef> {
        if let Some(nonempty) = self.overlap_nonempty_bytes {
            return Ok(nonempty);
        }
        let nonempty = self
            .overlap_builder
            .mk_regex("(?s:.+)")
            .map_err(|_| Self::overlap_limit_error())?;
        self.overlap_nonempty_bytes = Some(nonempty);
        Ok(nonempty)
    }

    fn expr_ref_is_nonempty(&mut self, expr_ref: ExprRef) -> Result<bool> {
        if expr_ref == ExprRef::NO_MATCH {
            return Ok(false);
        }
        if self.overlap_builder.exprset().len() > MAX_OVERLAP_EXPRSET_LEN {
            return Err(Self::overlap_limit_error());
        }
        let nonempty = self.overlap_nonempty_bytes()?;
        let Ok(nonempty_ref) = self.overlap_builder.mk(&RegexAst::And(vec![
            RegexAst::ExprRef(expr_ref),
            RegexAst::ExprRef(nonempty),
        ])) else {
            return Ok(true);
        };
        if nonempty_ref == ExprRef::NO_MATCH {
            return Ok(false);
        }
        if self.overlap_dfa_checks >= MAX_OVERLAP_DFA_CHECKS {
            return Err(Self::overlap_limit_error());
        }
        self.overlap_dfa_checks += 1;
        match self.overlap_builder.to_regex_limited(nonempty_ref, 100_000) {
            Ok(mut rx) => Ok(!rx.always_empty()),
            Err(_) => Err(Self::overlap_limit_error()),
        }
    }

    fn terminal_can_be_nonempty(&mut self, terminal_name: &str) -> Result<bool> {
        if let Some(&cached) = self.terminal_nonempty_cache.get(terminal_name) {
            return Ok(cached);
        }
        let nonempty = match self.terminal_name_to_expr_ref(terminal_name)? {
            Some(t_ref) => self.expr_ref_is_nonempty(t_ref)?,
            None => true,
        };
        self.terminal_nonempty_cache
            .insert(terminal_name.to_owned(), nonempty);
        Ok(nonempty)
    }

    fn ignore_can_be_nonempty(&mut self) -> Result<bool> {
        let ignores = self.ast.ignores.clone();
        for ignore in &ignores {
            let mut deps = Vec::new();
            collect_terminal_refs(ignore, &mut deps);
            self.ensure_terminal_expr_refs(&deps)?;
            let Some(expr_ref) = self.expansions_to_expr_ref(ignore)? else {
                return Ok(true);
            };
            if self.expr_ref_is_nonempty(expr_ref)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn compute_terminal_needs_fused_close(&mut self, terminal_name: &str) -> Result<bool> {
        let Some(first_close_byte) = (match self.close_delimiter {
            ParameterClose::Text(close) => close.as_bytes().first().copied(),
            ParameterClose::Dsml(_, _) => Some(b'<'),
            ParameterClose::Token(_) => None,
        }) else {
            return Ok(false);
        };
        if let Some(source_path) = self.imported_sources.get(terminal_name) {
            return Ok(!matches!(source_path.as_str(), "common.LF" | "common.CR"));
        }
        if self.is_fixed_self_delimiting_terminal(terminal_name) {
            return Ok(false);
        }
        let Some(t_ref) = self.terminal_name_to_expr_ref(terminal_name)? else {
            return Ok(true);
        };
        let any_bytes = if let Some(any_bytes) = self.overlap_any_bytes {
            any_bytes
        } else {
            let Ok(any_bytes) = self.overlap_builder.mk_regex("(?s:.*)") else {
                return Ok(true);
            };
            self.overlap_any_bytes = Some(any_bytes);
            any_bytes
        };
        if self.overlap_builder.exprset().len() > MAX_OVERLAP_EXPRSET_LEN {
            return Err(Self::overlap_limit_error());
        }
        let overlap = RegexAst::And(vec![
            RegexAst::ExprRef(t_ref),
            RegexAst::Concat(vec![
                RegexAst::ExprRef(t_ref),
                RegexAst::ByteLiteral(vec![first_close_byte]),
                RegexAst::ExprRef(any_bytes),
            ]),
        ]);
        let Ok(overlap_ref) = self.overlap_builder.mk(&overlap) else {
            return Ok(true);
        };
        if overlap_ref == ExprRef::NO_MATCH {
            return Ok(false);
        }
        if self.overlap_dfa_checks >= MAX_OVERLAP_DFA_CHECKS {
            return Err(Self::overlap_limit_error());
        }
        self.overlap_dfa_checks += 1;
        match self.overlap_builder.to_regex_limited(overlap_ref, 100_000) {
            Ok(mut rx) => Ok(!rx.always_empty()),
            Err(_) => Err(Self::overlap_limit_error()),
        }
    }

    fn terminal_name_to_expr_ref(&mut self, name: &str) -> Result<Option<ExprRef>> {
        if let Some(&cached) = self.terminal_expr_memo.get(name) {
            return Ok(cached);
        }
        self.ensure_terminal_expr_refs(&[name.to_owned()])?;
        Ok(self.terminal_expr_memo.get(name).copied().flatten())
    }

    fn ensure_terminal_expr_refs(&mut self, roots: &[String]) -> Result<()> {
        // Iterative 3-color DFS over terminal definitions avoids unbounded call
        // depth on long flat chains while respecting overlap step and size limits.
        let mut state: HashMap<String, bool> = HashMap::new();
        let mut stack: Vec<(String, bool)> = Vec::new();
        for root in roots.iter().rev() {
            if !self.terminal_expr_memo.contains_key(root) {
                stack.push((root.clone(), false));
            }
        }
        while let Some((name, expanded)) = stack.pop() {
            if self.terminal_expr_memo.contains_key(&name) {
                state.insert(name, true);
                continue;
            }
            if expanded {
                let expansions = self.terminal_expansions(&name).cloned().unwrap();
                let result = self.expansions_to_expr_ref(&expansions)?;
                self.terminal_expr_memo.insert(name.clone(), result);
                state.insert(name, true);
                continue;
            }
            match state.get(&name).copied() {
                Some(true) => continue,
                Some(false) => {
                    self.terminal_expr_memo.insert(name.clone(), None);
                    state.insert(name, true);
                    continue;
                }
                None => {}
            }
            if self.overlap_steps >= MAX_OVERLAP_STEPS
                || self.overlap_builder.exprset().len() > MAX_OVERLAP_EXPRSET_LEN
            {
                return Err(Self::overlap_limit_error());
            }
            self.overlap_steps += 1;
            if let Some(source_path) = self.imported_sources.get(&name).cloned() {
                let result = match source_path.as_str() {
                    "common.LF" => self
                        .overlap_builder
                        .mk(&RegexAst::Literal("\n".to_owned()))
                        .ok(),
                    "common.CR" => self
                        .overlap_builder
                        .mk(&RegexAst::Literal("\r".to_owned()))
                        .ok(),
                    _ => None,
                };
                self.terminal_expr_memo.insert(name.clone(), result);
                state.insert(name, true);
                continue;
            }
            let Some(expansions) = self.terminal_expansions(&name) else {
                state.insert(name, true);
                continue;
            };
            state.insert(name.clone(), false);
            stack.push((name.clone(), true));
            let mut deps = Vec::new();
            collect_terminal_refs(expansions, &mut deps);
            for dep in deps.into_iter().rev() {
                if self.terminal_expr_memo.contains_key(&dep) {
                    continue;
                }
                match state.get(&dep).copied() {
                    Some(true) => {}
                    Some(false) => {
                        self.terminal_expr_memo.insert(dep.clone(), None);
                        state.insert(dep, true);
                    }
                    None => stack.push((dep, false)),
                }
            }
        }
        Ok(())
    }

    fn expansions_to_expr_ref(&mut self, expansions: &Expansions) -> Result<Option<ExprRef>> {
        if self.overlap_steps >= MAX_OVERLAP_STEPS
            || self.overlap_builder.exprset().len() > MAX_OVERLAP_EXPRSET_LEN
        {
            return Err(Self::overlap_limit_error());
        }
        self.overlap_steps += 1;
        let mut alts = Vec::with_capacity(expansions.0.len());
        for alias in &expansions.0 {
            let mut conjuncts = Vec::with_capacity(alias.conjuncts.len());
            for expansion in &alias.conjuncts {
                let mut seq = Vec::with_capacity(expansion.0.len());
                for expr in &expansion.0 {
                    let Some(expr_ref) = self.expr_to_expr_ref(expr)? else {
                        return Ok(None);
                    };
                    seq.push(RegexAst::ExprRef(expr_ref));
                }
                let Ok(conjunct) = self.overlap_builder.mk(&RegexAst::Concat(seq)) else {
                    return Ok(None);
                };
                conjuncts.push(conjunct);
            }
            let alias_ref = if conjuncts.len() == 1 {
                conjuncts.pop().unwrap()
            } else {
                let ast = RegexAst::And(
                    conjuncts
                        .iter()
                        .map(|&conjunct| RegexAst::ExprRef(conjunct))
                        .collect(),
                );
                let Ok(alias_ref) = self.overlap_builder.mk(&ast) else {
                    return Ok(None);
                };
                alias_ref
            };
            alts.push(alias_ref);
        }
        if alts.len() == 1 {
            Ok(Some(alts.pop().unwrap()))
        } else {
            let ast = RegexAst::Or(
                alts.iter()
                    .map(|&alternative| RegexAst::ExprRef(alternative))
                    .collect(),
            );
            Ok(self.overlap_builder.mk(&ast).ok())
        }
    }

    fn expr_to_expr_ref(&mut self, expr: &Expr) -> Result<Option<ExprRef>> {
        if self.overlap_steps >= MAX_OVERLAP_STEPS
            || self.overlap_builder.exprset().len() > MAX_OVERLAP_EXPRSET_LEN
        {
            return Err(Self::overlap_limit_error());
        }
        self.overlap_steps += 1;
        let Some(inner) = self.atom_to_expr_ref(&expr.atom)? else {
            return Ok(None);
        };
        if let Some(op) = expr.op {
            let ast = match op {
                '?' => RegexAst::Repeat(Box::new(RegexAst::ExprRef(inner)), 0, 1),
                '*' => RegexAst::Repeat(Box::new(RegexAst::ExprRef(inner)), 0, u32::MAX),
                '+' => RegexAst::Repeat(Box::new(RegexAst::ExprRef(inner)), 1, u32::MAX),
                _ => return Ok(Some(inner)),
            };
            return Ok(self.overlap_builder.mk(&ast).ok());
        }
        if let Some(range) = expr.range {
            let ast = RegexAst::Repeat(
                Box::new(RegexAst::ExprRef(inner)),
                range.min,
                range.max.unwrap_or(u32::MAX),
            );
            return Ok(self.overlap_builder.mk(&ast).ok());
        }
        Ok(Some(inner))
    }

    fn atom_to_expr_ref(&mut self, atom: &Atom) -> Result<Option<ExprRef>> {
        if self.overlap_steps >= MAX_OVERLAP_STEPS
            || self.overlap_builder.exprset().len() > MAX_OVERLAP_EXPRSET_LEN
        {
            return Err(Self::overlap_limit_error());
        }
        self.overlap_steps += 1;
        match atom {
            Atom::Group(expansions) => self.expansions_to_expr_ref(expansions),
            Atom::Maybe(expansions) => {
                let Some(inner) = self.expansions_to_expr_ref(expansions)? else {
                    return Ok(None);
                };
                let ast = RegexAst::Repeat(Box::new(RegexAst::ExprRef(inner)), 0, 1);
                Ok(self.overlap_builder.mk(&ast).ok())
            }
            Atom::Not(inner) => {
                let Some(inner) = self.atom_to_expr_ref(inner)? else {
                    return Ok(None);
                };
                let ast = RegexAst::Not(Box::new(RegexAst::ExprRef(inner)));
                Ok(self.overlap_builder.mk(&ast).ok())
            }
            Atom::Value(value) => match value {
                Value::LiteralString { raw, decoded } => {
                    if raw.ends_with('i') {
                        Ok(None)
                    } else {
                        Ok(self
                            .overlap_builder
                            .mk(&RegexAst::Literal(decoded.clone()))
                            .ok())
                    }
                }
                Value::LiteralRegex { pattern, flags, .. } => {
                    let rx = if flags.is_empty() {
                        pattern.clone()
                    } else {
                        format!("(?{flags}){pattern}")
                    };
                    Ok(self.overlap_builder.mk(&RegexAst::Regex(rx)).ok())
                }
                Value::LiteralRange { .. } => Ok(None),
                Value::Name(name) => Ok(self.terminal_expr_memo.get(name).copied().flatten()),
            },
        }
    }
}

enum NullableNode {
    Const(bool),
    Id(usize),
}

struct NullableGraph {
    remaining: Vec<u32>,
    parents: Vec<Vec<usize>>,
    queue: VecDeque<usize>,
}

impl NullableGraph {
    fn new(rule_count: usize) -> Self {
        Self {
            remaining: vec![1; rule_count],
            parents: vec![Vec::new(); rule_count],
            queue: VecDeque::new(),
        }
    }

    fn add_node(&mut self, remaining: u32) -> usize {
        let id = self.remaining.len();
        self.remaining.push(remaining);
        self.parents.push(Vec::new());
        id
    }

    fn mark_true(&mut self, id: usize) {
        if self.remaining[id] > 0 {
            self.remaining[id] = 0;
            self.queue.push_back(id);
        }
    }

    fn propagate(&mut self) {
        while let Some(node) = self.queue.pop_front() {
            for index in 0..self.parents[node].len() {
                let parent = self.parents[node][index];
                if self.remaining[parent] > 0 {
                    self.remaining[parent] -= 1;
                    if self.remaining[parent] == 0 {
                        self.queue.push_back(parent);
                    }
                }
            }
        }
    }
}

fn collect_terminal_refs(expansions: &Expansions, out: &mut Vec<String>) {
    for alias in &expansions.0 {
        for expansion in &alias.conjuncts {
            for expr in &expansion.0 {
                collect_terminal_refs_atom(&expr.atom, out);
            }
        }
    }
}

fn collect_terminal_refs_atom(atom: &Atom, out: &mut Vec<String>) {
    match atom {
        Atom::Group(expansions) | Atom::Maybe(expansions) => {
            collect_terminal_refs(expansions, out);
        }
        Atom::Not(inner) => collect_terminal_refs_atom(inner, out),
        Atom::Value(Value::Name(name)) => out.push(name.clone()),
        Atom::Value(_) => {}
    }
}

fn push_out(out: &mut String, chunk: &str) -> Result<()> {
    if out.len().saturating_add(chunk.len()) > MAX_GRAMMAR_BYTES {
        return Err(grammar_err(format!(
            "rewritten custom tool Lark grammar exceeds {MAX_GRAMMAR_BYTES} bytes"
        )));
    }
    out.push_str(chunk);
    Ok(())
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
        let embedded = rewrite_custom_lark_with_close(
            "start: %json\n",
            ParameterClose::Text("</parameter>"),
            &["</parameter>"],
        )
        .unwrap_err();
        assert!(
            embedded
                .to_string()
                .contains("embedded %json/%regex/%lark values are unsupported"),
            "{embedded}"
        );
        for flagged_range in ["start: \"a\"i..\"z\"\n", "start: \"a\"..\"z\"i\n"] {
            let error = rewrite_custom_lark_with_close(
                flagged_range,
                ParameterClose::Text("</parameter>"),
                &["</parameter>"],
            )
            .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("character ranges cannot carry flags"),
                "{flagged_range}: {error}"
            );
        }
    }

    #[test]
    fn terminal_dag_overlap_analysis_is_linear() {
        let mut source = String::from("start: T30\nT0: \"a\"\n");
        for index in 1..=30 {
            source.push_str(&format!(
                "T{index}: T{} | T{}\n",
                index - 1,
                index - 1
            ));
        }
        let rewritten = rewrite_text(&source);
        assert!(rewritten.contains("T30:"));
        assert!(rewritten.contains("start: flare_close_c_start"));
    }

    #[test]
    fn optional_chain_rewrite_enforces_grammar_budget() {
        let source = format!("start:{}", " \"a\"?".repeat(15_000));
        let error = rewrite_custom_lark_with_close(
            &source,
            ParameterClose::Text("</parameter>"),
            &["</parameter>"],
        )
        .unwrap_err();
        assert!(error.to_string().contains("262144"), "{error}");
    }

    #[test]
    fn deeply_nested_grammar_rejects_nesting_depth() {
        let source = format!("start: {}\"a\"{}", "(".repeat(70), ")".repeat(70));
        let error = rewrite_custom_lark_with_close(
            &source,
            ParameterClose::Text("</parameter>"),
            &["</parameter>"],
        )
        .unwrap_err();
        assert!(error.to_string().contains("nesting depth"), "{error}");

        // Sequential non-nested groups must decrement depth cleanly on exit.
        let siblings = format!("start:{}\n", " (\"a\")".repeat(70));
        let rewritten = rewrite_text(&siblings);
        assert!(rewritten.contains("start: flare_close_c_start"), "{rewritten}");

        // Optional bracket syntax `[...]` rewrites both empty and non-empty branches.
        let bracketed = rewrite_text("start: [\"a\"]\n");
        assert!(
            bracketed.contains("start: flare_close_c_start | flare_close_empty_close"),
            "{bracketed}"
        );
    }

    #[test]
    fn range_maximum_below_minimum_is_rejected() {
        let error = rewrite_custom_lark_with_close(
            "start: \"a\" ~ 2..0",
            ParameterClose::Text("</parameter>"),
            &["</parameter>"],
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("maximum is less than minimum"),
            "{error}"
        );
    }

    #[test]
    fn hyphenated_identifiers_and_unspaced_arrows_rewrite() {
        let rewritten = rewrite_text("start: my-rule\nmy-rule: MY-TOK\nMY-TOK: /a+/\n");
        assert!(rewritten.contains("my-rule:"));
        assert!(rewritten.contains("MY-TOK:"));
        let rewritten = rewrite_text("start: item->my_item\nitem: \"a\"\n");
        assert!(rewritten.contains("-> my_item"));
        let rewritten = rewrite_text("%import common.LF->NL\nstart: \"a\" NL\n");
        assert!(rewritten.contains("NL"));
    }

    #[test]
    fn import_alias_uses_canonical_source_for_fused_close() {
        for import in ["%import common.WS -> LF", "%import common.NEWLINE -> LF"] {
            let source = format!("{import}\nstart: \"a\" LF?\n");
            let rewritten = rewrite_text(&source);
            assert!(
                rewritten.contains("FLARE_CLOSE_CLOSE_T_"),
                "{import}: fused close must be generated for alias LF"
            );
        }
        let rewritten = rewrite_text("%import common.LF -> NL\nstart: \"a\" NL\n");
        assert!(
            !rewritten.contains("FLARE_CLOSE_CLOSE_T_"),
            "common.LF alias must use the suffix-free path"
        );
        // Compound terminals referencing imported LF/CR resolve to literal "\n"/"\r"
        // in ExprRef overlap analysis and stay suffix-free.
        let compound = rewrite_text(
            "%import common (LF, CR)\nstart: T1 | T2\nT1: \"a\" LF\nT2: \"b\" CR\n",
        );
        assert!(
            !compound.contains("FLARE_CLOSE_CLOSE_T_"),
            "compound LF/CR terminals must resolve without fused close:\n{compound}"
        );
    }

    #[test]
    fn declare_accepts_identifiers_and_rejects_non_identifiers() {
        let rewritten = rewrite_text("%declare FOO bar\nstart: \"a\"\n");
        assert!(rewritten.contains("%declare FOO bar"), "{rewritten}");
        assert!(rewritten.contains("start: flare_close_c_start"), "{rewritten}");
        for source in [
            "%declare %json\nstart: \"a\"\n",
            "%declare <foo>\nstart: \"a\"\n",
            "%declare \"x\"\nstart: \"a\"\n",
        ] {
            let error = rewrite_custom_lark_with_close(
                source,
                ParameterClose::Text("</parameter>"),
                &["</parameter>"],
            )
            .unwrap_err();
            assert!(error.to_string().contains("Lark name"), "{source}: {error}");
        }
    }

    #[test]
    fn fresh_prefixes_avoids_adversarial_and_oversized_suffixes() {
        let (lower, upper) = fresh_prefixes("start: \"a\"\n");
        assert_eq!(lower, "flare_close");
        assert_eq!(upper, "FLARE_CLOSE");

        let mut source = String::new();
        for index in 0..=5000 {
            source.push_str(&format!("flare_close{index} "));
        }
        let (lower, upper) = fresh_prefixes(&source);
        assert_eq!(lower, "flare_close5001");
        assert_eq!(upper, "FLARE_CLOSE5001");
        assert!(!source.contains(&lower) && !source.contains(&upper));

        source.push_str("flare_close1234567890123456789012345");
        let (lower, upper) = fresh_prefixes(&source);
        assert!(!source.contains(&lower) && !source.contains(&upper));

        let edge = "flare_close999999999999999999 flare_close1000000000000000000";
        let (lower, upper) = fresh_prefixes(edge);
        assert!(!edge.contains(&lower) && !edge.contains(&upper));

        // Dense 0..count occupation exercises window = count + 1, and
        // offset == window exercises the strict `< window` guard.
        let dense = "flare_close1 flare_close2 flare_close3 flare_close4";
        let (lower, upper) = fresh_prefixes(dense);
        assert_eq!(lower, "flare_close5");
        assert_eq!(upper, "FLARE_CLOSE5");

        let boundary = "flare_close3";
        let (lower, upper) = fresh_prefixes(boundary);
        assert_eq!(lower, "flare_close1");
        assert_eq!(upper, "FLARE_CLOSE1");
    }

    #[test]
    fn zero_repeat_expression_skips_unneeded_closes() {
        let plain = rewrite_text("start: \"a\" \"b\"{0,0}\n");
        assert!(!plain.contains("FLARE_CLOSE_CLOSE_T_"), "{plain}");

        let regex_zero = rewrite_text("start: /a.*/ /b.*/{0,0}\n");
        assert!(regex_zero.contains("FLARE_CLOSE_CLOSE_T_0"), "{regex_zero}");
        assert!(!regex_zero.contains("FLARE_CLOSE_CLOSE_T_1"), "{regex_zero}");

        let ignored = rewrite_text("%ignore /[^ab]/\nstart: \"a\" \"b\"{0,0}\n");
        assert!(ignored.contains("flare_close_close_r_0"), "{ignored}");
        assert!(!ignored.contains("flare_close_close_r_1"), "{ignored}");
        assert!(!ignored.contains("%ignore"), "{ignored}");
    }

    #[test]
    fn fixed_literal_short_circuit_and_regex_overlap_limit() {
        let mut fixed_source = String::from("start: L0");
        for index in 1..600 {
            fixed_source.push_str(&format!(" | L{index}"));
        }
        fixed_source.push_str(" | CH\n");
        for index in 0..600 {
            fixed_source.push_str(&format!("L{index}: \"literal{index}\"\n"));
        }
        fixed_source.push_str("CH: \"a\"..\"z\"\n");
        let rewritten = rewrite_text(&fixed_source);
        assert!(rewritten.contains("L599:"), "{rewritten}");
        assert!(rewritten.contains("CH:"), "{rewritten}");
        assert!(!rewritten.contains("CLOSE_T_"), "{rewritten}");

        let mut regex_source = String::from("start: R0");
        for index in 1..=512 {
            regex_source.push_str(&format!(" | R{index}"));
        }
        regex_source.push_str(" | NL\n");
        for index in 0..=512 {
            regex_source.push_str(&format!("R{index}: /t{index}.*/\n"));
        }
        regex_source.push_str("NL: \"\\n\"\n");
        let error = rewrite_custom_lark_with_close(
            &regex_source,
            ParameterClose::Text("</parameter>"),
            &["</parameter>"],
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("overlap analysis limits"),
            "{error}"
        );

        for non_fixed in [
            "start: T\nT: \"a\" | \"a<\"\n",
            "start: T\nT: /<+/ & /<+/\n",
            "start: T\nT: \"a\" \"<\"?\n",
            "start: T\nT: \"<\"+\n",
            "start: T\nT: \"<\"~1..2\n",
        ] {
            let rewritten = rewrite_text(non_fixed);
            assert!(
                rewritten.contains("FLARE_CLOSE_CLOSE_T_"),
                "non-fixed terminal must still use fused close: {non_fixed}\n{rewritten}"
            );
        }
    }

    #[test]
    fn source_size_limit_accepts_exact_cap_and_rejects_one_byte_over() {
        let base = "start: \"a\"\n#";
        let mut exact = String::with_capacity(MAX_GRAMMAR_BYTES);
        exact.push_str(base);
        exact.extend(std::iter::repeat_n('x', MAX_GRAMMAR_BYTES - base.len()));
        assert_eq!(exact.len(), MAX_GRAMMAR_BYTES);
        assert!(rewrite_custom_lark_with_close(
            &exact,
            ParameterClose::Text("</parameter>"),
            &["</parameter>"],
        )
        .is_ok());

        exact.push('x');
        assert_eq!(exact.len(), MAX_GRAMMAR_BYTES + 1);
        let error = rewrite_custom_lark_with_close(
            &exact,
            ParameterClose::Text("</parameter>"),
            &["</parameter>"],
        )
        .unwrap_err();
        assert!(error.to_string().contains("262144"), "{error}");
    }

    #[test]
    fn empty_only_ignore_is_a_noop() {
        let rewritten = rewrite_text("%ignore \"\"\nstart: \"a\"\n");
        assert!(!rewritten.contains("FLARE_CLOSE_SKIP_RUN"), "{rewritten}");
        assert!(!rewritten.contains("%ignore"), "{rewritten}");
    }

    #[test]
    fn rewriter_check_budget_enforces_exact_cap() {
        let ast = LarkParser::new("start: \"a\"\n")
            .unwrap()
            .parse_grammar()
            .unwrap();
        let mut rewriter = Rewriter::new(
            ast,
            ParameterClose::Text("</parameter>"),
            None,
            "flare_close".to_owned(),
            "FLARE_CLOSE".to_owned(),
        );
        rewriter.generated_bytes = MAX_GRAMMAR_BYTES;
        assert!(rewriter.check_budget(0).is_ok());
        assert!(rewriter.check_budget(1).is_err());
        assert!(rewriter.check_budget(2).is_err());

        let mut out = "x".repeat(MAX_GRAMMAR_BYTES);
        assert!(push_out(&mut out, "").is_ok());
        assert!(push_out(&mut out, "x").is_err());
    }

    fn grow_overlap_exprset_to(builder: &mut RegexBuilder, target_len: usize) {
        let byte_a = builder
            .mk(&RegexAst::ByteLiteral(vec![b'a']))
            .expect("intern byte literal");
        let mut cur = byte_a;
        while builder.exprset().len() < target_len {
            cur = builder
                .mk(&RegexAst::Concat(vec![
                    RegexAst::ExprRef(cur),
                    RegexAst::ExprRef(byte_a),
                ]))
                .expect("grow exprset");
        }
    }

    #[test]
    fn overlap_exprset_len_guards_enforce_exact_cap() {
        let make_rewriter = |src: &str| {
            let ast = LarkParser::new(src).unwrap().parse_grammar().unwrap();
            let mut rewriter = Rewriter::new(
                ast,
                ParameterClose::Text("</parameter>"),
                None,
                "flare_close".to_owned(),
                "FLARE_CLOSE".to_owned(),
            );
            rewriter.collect_names().unwrap();
            rewriter.normalize_rules().unwrap();
            rewriter.compute_nullability().unwrap();
            rewriter
        };

        // 1. expr_ref_is_nonempty boundary (exact cap succeeds; > cap fails).
        let mut r = make_rewriter("start: T\nT: /a+/\n");
        let t_ref = r.terminal_name_to_expr_ref("T").unwrap().unwrap();
        let _ = r.overlap_nonempty_bytes().unwrap();
        grow_overlap_exprset_to(&mut r.overlap_builder, MAX_OVERLAP_EXPRSET_LEN);
        assert_eq!(r.overlap_builder.exprset().len(), MAX_OVERLAP_EXPRSET_LEN);
        assert!(r.expr_ref_is_nonempty(t_ref).unwrap());
        grow_overlap_exprset_to(&mut r.overlap_builder, MAX_OVERLAP_EXPRSET_LEN + 2);
        assert!(r.expr_ref_is_nonempty(t_ref).is_err());

        // 2. compute_terminal_needs_fused_close boundary.
        let mut r = make_rewriter("start: T\nT: /a+/\n");
        let _ = r.terminal_name_to_expr_ref("T").unwrap().unwrap();
        r.overlap_any_bytes = Some(r.overlap_builder.mk_regex("(?s:.*)").unwrap());
        grow_overlap_exprset_to(&mut r.overlap_builder, MAX_OVERLAP_EXPRSET_LEN);
        assert_eq!(r.overlap_builder.exprset().len(), MAX_OVERLAP_EXPRSET_LEN);
        assert!(!r.compute_terminal_needs_fused_close("T").unwrap());
        grow_overlap_exprset_to(&mut r.overlap_builder, MAX_OVERLAP_EXPRSET_LEN + 2);
        assert!(r.compute_terminal_needs_fused_close("T").is_err());

        // 3. ensure_terminal_expr_refs boundary (including with overlap_steps == 0
        //    and imported terminals that return before expansions_to_expr_ref).
        let mut r = make_rewriter("start: T\nT: \"a\"\n");
        let _ = r
            .overlap_builder
            .mk(&RegexAst::Literal("a".to_owned()))
            .unwrap();
        grow_overlap_exprset_to(&mut r.overlap_builder, MAX_OVERLAP_EXPRSET_LEN);
        assert_eq!(r.overlap_builder.exprset().len(), MAX_OVERLAP_EXPRSET_LEN);
        assert!(r.ensure_terminal_expr_refs(&["T".to_owned()]).is_ok());

        let mut r_over = make_rewriter("%import common.LF\nstart: LF\n");
        grow_overlap_exprset_to(&mut r_over.overlap_builder, MAX_OVERLAP_EXPRSET_LEN + 2);
        assert_eq!(r_over.overlap_steps, 0);
        assert!(r_over.ensure_terminal_expr_refs(&["LF".to_owned()]).is_err());

        let mut r_steps = make_rewriter("%import common.LF\nstart: LF\n");
        r_steps.overlap_steps = MAX_OVERLAP_STEPS;
        assert!(r_steps.overlap_builder.exprset().len() <= MAX_OVERLAP_EXPRSET_LEN);
        assert!(r_steps.ensure_terminal_expr_refs(&["LF".to_owned()]).is_err());
    }

    #[test]
    fn deeply_nested_quantified_groups_hit_grammar_budget() {
        let depth = 60;
        let inner = " \"a\"+".repeat(16_000);
        let source = format!(
            "start: {}\"a\"+{}{}\n",
            "(".repeat(depth),
            inner,
            ")+".repeat(depth)
        );
        let error = rewrite_custom_lark_with_close(
            &source,
            ParameterClose::Text("</parameter>"),
            &["</parameter>"],
        )
        .unwrap_err();
        assert!(error.to_string().contains("262144"), "{error}");
    }

    #[test]
    fn ignore_inlines_skip_without_ignore_directive_and_splits_nullable_terminals() {
        let rewritten = rewrite_text("%ignore /[^XY]/\nstart: \"X\" \"Y\"?\n");
        assert!(!rewritten.contains("%ignore"), "{rewritten}");
        assert!(!rewritten.contains("%llguidance"), "{rewritten}");
        assert!(rewritten.contains("FLARE_CLOSE_SKIP_RUN:"), "{rewritten}");
        assert!(rewritten.contains("flare_close_skip_opt:"), "{rewritten}");
        assert!(!rewritten.contains("start: flare_close_c_start | flare_close_empty_close"), "{rewritten}");

        let rewritten = rewrite_text("%ignore /[^XZ]/\nstart: \"X\" T\nT: /Z*/\n");
        assert!(!rewritten.contains("%ignore"), "{rewritten}");
        assert!(rewritten.contains("FLARE_CLOSE_NE_0: (T & /(?s:.+)/)"), "{rewritten}");

        let rewritten = rewrite_text("%ignore /[^X]/\nstart: \"X\" EMPTY\nEMPTY: \"\"\n");
        assert!(!rewritten.contains("FLARE_CLOSE_NE_"), "{rewritten}");
        assert!(
            rewritten.contains(
                "flare_close_close_r_0: flare_close_skip_opt FLARE_CLOSE_T_0 flare_close_empty_close"
            ),
            "{rewritten}"
        );
        assert!(
            !rewritten.contains("EMPTY flare_close_empty_close"),
            "{rewritten}"
        );
        assert!(
            !rewritten.contains("flare_close_close_r_1"),
            "{rewritten}"
        );
    }

    #[test]
    fn repeated_nullable_terminal_references_under_ignore_memoize_nonemptiness() {
        let refs = vec!["OPT"; MAX_OVERLAP_DFA_CHECKS + 40].join(" | ");
        let source = format!("%ignore / /\nstart: \"x\" tail\ntail: {refs}\nOPT: /[a-z]*/\n");
        let rewritten = rewrite_custom_lark_with_close(
            &source,
            ParameterClose::Text("</parameter>"),
            &["</parameter>"],
        )
        .expect("repeated references to one nullable terminal should memoize nonemptiness");
        assert!(
            rewritten.contains("FLARE_CLOSE_NE_0: (OPT & /(?s:.+)/)"),
            "{rewritten}"
        );
        assert!(!rewritten.contains("FLARE_CLOSE_NE_1"), "{rewritten}");
    }

    #[test]
    fn distinct_nullable_terminals_under_ignore_enforce_nonemptiness_dfa_limit() {
        let mut source = String::from("%ignore / /\nstart: mid \"x\"\nmid: ");
        for i in 0..=MAX_OVERLAP_DFA_CHECKS {
            if i > 0 {
                source.push_str(" | ");
            }
            source.push_str(&format!("T{i}"));
        }
        source.push('\n');
        for i in 0..=MAX_OVERLAP_DFA_CHECKS {
            source.push_str(&format!("T{i}: /(a{i})*/\n"));
        }
        let error = rewrite_custom_lark_with_close(
            &source,
            ParameterClose::Text("</parameter>"),
            &["</parameter>"],
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("overlap analysis limits"),
            "{error}"
        );
    }

    #[test]
    fn empty_only_start_rewrites_and_unsatisfiable_start_fails() {
        let rewritten = rewrite_text("start: \"\"\n");
        assert!(
            rewritten.contains("start: flare_close_empty_close"),
            "{rewritten}"
        );
        for unsatisfiable in [
            "start: start\n",
            "start: \"x\" start\n",
            "start: \"x\" dead\ndead: dead\n",
        ] {
            let error = rewrite_custom_lark_with_close(
                unsatisfiable,
                ParameterClose::Text("</parameter>"),
                &["</parameter>"],
            )
            .unwrap_err();
            assert!(
                error.to_string().contains("cannot derive any string"),
                "{unsatisfiable}: {error}"
            );
        }
        let right_recursive = rewrite_text("start: \"x\" start | \"y\"\n");
        assert!(
            right_recursive.contains("flare_close_c_start:"),
            "{right_recursive}"
        );
    }

    fn run_on_2mib_stack<F, T>(f: F) -> T
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        std::thread::Builder::new()
            .name("lark-2mib-stack-test".to_owned())
            .stack_size(2 * 1024 * 1024)
            .spawn(f)
            .expect("spawn 2 MiB stack thread")
            .join()
            .expect("2 MiB stack thread must not overflow or panic")
    }

    #[test]
    fn deep_acyclic_rule_chains_do_not_overflow_2mib_stack() {
        run_on_2mib_stack(|| {
            // 10,000-rule flat chain (~120 KiB source): cleanly hits the 256 KiB output budget.
            let mut long_chain = String::from("start: r0\n");
            for i in 0..9_999 {
                long_chain.push_str(&format!("r{i}: \"x\" r{}\n", i + 1));
            }
            long_chain.push_str("r9999: \"x\"\n");
            assert!(long_chain.len() <= MAX_GRAMMAR_BYTES);
            let error = rewrite_custom_lark_with_close(
                &long_chain,
                ParameterClose::Text("</parameter>"),
                &["</parameter>"],
            )
            .unwrap_err();
            assert!(error.to_string().contains("262144"), "{error}");

            // 2,000-rule flat chain fits within 256 KiB and rewrites cleanly.
            let mut fitting_chain = String::from("start: r0\n");
            for i in 0..1_999 {
                fitting_chain.push_str(&format!("r{i}: \"x\" r{}\n", i + 1));
            }
            fitting_chain.push_str("r1999: \"x\"\n");
            let rewritten = rewrite_custom_lark_with_close(
                &fitting_chain,
                ParameterClose::Text("</parameter>"),
                &["</parameter>"],
            )
            .expect("2,000-rule chain should rewrite cleanly on 2 MiB stack");
            assert!(rewritten.contains("flare_close_c_r0:"));
            assert!(rewritten.contains("flare_close_c_r1999:"));
        });
    }

    #[test]
    fn deep_acyclic_terminal_chains_and_cycles_do_not_overflow_2mib_stack() {
        run_on_2mib_stack(|| {
            // 10,000-terminal chain on right frontier: iterative nullability passes,
            // iterative ExprRef lowering cleanly enforces MAX_OVERLAP_STEPS.
            let mut long_term = String::from("start: T0\n");
            for i in 0..9_999 {
                long_term.push_str(&format!("T{i}: T{}\n", i + 1));
            }
            long_term.push_str("T9999: \"a\"\n");
            assert!(long_term.len() <= MAX_GRAMMAR_BYTES);
            let error = rewrite_custom_lark_with_close(
                &long_term,
                ParameterClose::Text("</parameter>"),
                &["</parameter>"],
            )
            .unwrap_err();
            assert!(
                error.to_string().contains("overlap analysis limits"),
                "{error}"
            );

            // 10,000-terminal chain off the right frontier exercises iterative
            // compute_terminal_nullability across all 10,000 definitions.
            let mut off_frontier = String::from("start: T0 \"x\"\n");
            for i in 0..9_999 {
                off_frontier.push_str(&format!("T{i}: T{}\n", i + 1));
            }
            off_frontier.push_str("T9999: \"\"\n");
            assert!(off_frontier.len() <= MAX_GRAMMAR_BYTES);
            let ast = LarkParser::new(&off_frontier)
                .unwrap()
                .parse_grammar()
                .unwrap();
            let mut rewriter = Rewriter::new(
                ast,
                ParameterClose::Text("</parameter>"),
                None,
                "flare_close".to_owned(),
                "FLARE_CLOSE".to_owned(),
            );
            rewriter.collect_names().unwrap();
            rewriter.normalize_rules().unwrap();
            rewriter.compute_nullability().unwrap();
            assert_eq!(rewriter.terminal_nullable.get("T0"), Some(&true));

            let budget_err = rewrite_custom_lark_with_close(
                &off_frontier,
                ParameterClose::Text("</parameter>"),
                &["</parameter>"],
            )
            .unwrap_err();
            assert!(budget_err.to_string().contains("262144"), "{budget_err}");

            // 3,000-terminal chain on right frontier stays within MAX_OVERLAP_STEPS
            // and 256 KiB budget, resolving cleanly without stack overflow.
            let mut frontier_3k = String::from("start: T0\n");
            for i in 0..2_999 {
                frontier_3k.push_str(&format!("T{i}: T{}\n", i + 1));
            }
            frontier_3k.push_str("T2999: \"a\"\n");
            let rewritten = rewrite_custom_lark_with_close(
                &frontier_3k,
                ParameterClose::Text("</parameter>"),
                &["</parameter>"],
            )
            .expect("3,000-terminal chain should resolve iteratively on 2 MiB stack");
            assert!(!rewritten.contains("CLOSE_T_"), "{rewritten}");

            // Circular terminal references are rejected cleanly.
            for cyclic in [
                "start: T0\nT0: T1\nT1: T0\n",
                "start: T0\nT0: \"\" | T0\n",
            ] {
                let error = rewrite_custom_lark_with_close(
                    cyclic,
                    ParameterClose::Text("</parameter>"),
                    &["</parameter>"],
                )
                .unwrap_err();
                assert!(
                    error.to_string().contains("circular terminal reference"),
                    "{cyclic}: {error}"
                );
            }
        });
    }

    #[test]
    fn linear_nullability_and_closability_handle_long_chains_and_sequences() {
        run_on_2mib_stack(|| {
            // 18,000-rule nullable chain (~251 KiB <= 256 KiB): O(V+E) propagation.
            let mut chain = String::from("start: r0\n");
            for i in 0..17_999 {
                chain.push_str(&format!("r{i}: r{}\n", i + 1));
            }
            chain.push_str("r17999: \"a\"?\n");
            assert!(chain.len() <= MAX_GRAMMAR_BYTES);
            let ast = LarkParser::new(&chain).unwrap().parse_grammar().unwrap();
            let mut rewriter = Rewriter::new(
                ast,
                ParameterClose::Text("</parameter>"),
                None,
                "flare_close".to_owned(),
                "FLARE_CLOSE".to_owned(),
            );
            rewriter.collect_names().unwrap();
            rewriter.normalize_rules().unwrap();
            rewriter.compute_nullability().unwrap();
            rewriter.compute_rule_closable().unwrap();
            assert_eq!(rewriter.rule_nullable.get(&rewriter.u_start_name), Some(&true));
            assert_eq!(rewriter.rule_closable.get(&rewriter.u_start_name), Some(&true));

            let error = rewrite_custom_lark_with_close(
                &chain,
                ParameterClose::Text("</parameter>"),
                &["</parameter>"],
            )
            .unwrap_err();
            assert!(error.to_string().contains("262144"), "{error}");

            // Multi-element sequence nullability (AND-node propagation).
            let mut seq = String::from("start:");
            for i in 0..500 {
                seq.push_str(&format!(" r{i}"));
            }
            seq.push('\n');
            for i in 0..499 {
                seq.push_str(&format!("r{i}: r{}\n", i + 1));
            }
            seq.push_str("r499: \"\" | \"x\"\n");
            let rewritten = rewrite_text(&seq);
            assert!(
                rewritten.contains("start: flare_close_c_start | flare_close_empty_close"),
                "all-nullable sequence must make start nullable:\n{rewritten}"
            );

            // Flipping the tail to non-nullable makes the sequence non-nullable.
            let non_nullable_seq = seq.replace("r499: \"\" | \"x\"", "r499: \"x\"");
            let rewritten = rewrite_text(&non_nullable_seq);
            assert!(
                rewritten.contains("start: flare_close_c_start\n"),
                "non-nullable element in sequence must keep start non-nullable:\n{rewritten}"
            );
        });
    }
}
