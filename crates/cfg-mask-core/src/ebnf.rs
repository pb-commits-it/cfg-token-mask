//! EBNF / GBNF recursive-descent parser lowering into `GrammarIr`.

use crate::dfa::ByteDfa;
use crate::errors::CompileError;
use crate::ir::{rewrite_direct_left_recursion, GrammarIr, IrExpr, IrRule};
use crate::CompileLimits;
use std::collections::HashMap;

#[derive(Clone, Debug)]
enum RawExpr {
    Empty,
    Bytes(Vec<u8>),
    Regex(String),
    Sym(String),
    Seq(Vec<RawExpr>),
    Alt(Vec<RawExpr>),
    Repeat {
        sub: Box<RawExpr>,
        min: u32,
        max: Option<u32>,
    },
}

const MAX_EBNF_NESTING: usize = 128;

pub(crate) fn parse_ebnf(input: &str, lim: CompileLimits) -> Result<GrammarIr, CompileError> {
    if input.len() > lim.max_schema_bytes {
        return Err(CompileError::SchemaTooLarge {
            len: input.len(),
            limit: lim.max_schema_bytes,
        });
    }
    let mut p = EbnfParser {
        src: input.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let mut raw_rules: Vec<(String, RawExpr)> = Vec::new();
    let mut name_to_idx: HashMap<String, usize> = HashMap::new();

    p.skip_ws();
    while p.pos < p.src.len() {
        let name = p.read_ident()?;
        p.skip_hspace();
        if p.starts_with(b"::=") {
            p.pos += 3;
        } else if p.starts_with(b"=") {
            p.pos += 1;
        } else {
            return Err(CompileError::EbnfSyntax(format!(
                "expected '::=' after '{name}'"
            )));
        }
        let expr = p.parse_alt()?;
        p.skip_hspace();
        if p.peek() == Some(b';') {
            p.pos += 1;
        }
        p.skip_ws();
        if let Some(&idx) = name_to_idx.get(&name) {
            let prev = std::mem::replace(&mut raw_rules[idx].1, RawExpr::Empty);
            raw_rules[idx].1 = RawExpr::Alt(vec![prev, expr]);
        } else {
            name_to_idx.insert(name.clone(), raw_rules.len());
            raw_rules.push((name, expr));
        }
    }
    if raw_rules.is_empty() {
        return Err(CompileError::EmptyGrammar);
    }

    let mut rules = Vec::with_capacity(raw_rules.len());
    for (idx, (name, raw)) in raw_rules.into_iter().enumerate() {
        let ir = lower_raw(raw, &name_to_idx, lim)?;
        rules.push(IrRule {
            expr: rewrite_direct_left_recursion(idx, ir, &name)?,
            name,
        });
    }
    let root = name_to_idx.get("root").copied().unwrap_or(0);
    Ok(GrammarIr { rules, root })
}

fn lower_raw(
    raw: RawExpr,
    map: &HashMap<String, usize>,
    lim: CompileLimits,
) -> Result<IrExpr, CompileError> {
    Ok(match raw {
        RawExpr::Empty => IrExpr::Empty,
        RawExpr::Bytes(b) => {
            if b.is_empty() {
                IrExpr::Empty
            } else {
                IrExpr::Bytes(b)
            }
        }
        RawExpr::Regex(pat) => IrExpr::Dfa(ByteDfa::compile_anchored(&pat, lim)?),
        RawExpr::Sym(s) => IrExpr::RuleRef(
            *map.get(&s)
                .ok_or_else(|| CompileError::EbnfSyntax(format!("undefined rule '{s}'")))?,
        ),
        RawExpr::Seq(v) => IrExpr::Seq(
            v.into_iter()
                .map(|e| lower_raw(e, map, lim))
                .collect::<Result<_, _>>()?,
        ),
        RawExpr::Alt(v) => IrExpr::Alt(
            v.into_iter()
                .map(|e| lower_raw(e, map, lim))
                .collect::<Result<_, _>>()?,
        ),
        RawExpr::Repeat { sub, min, max } => IrExpr::Repeat {
            sub: Box::new(lower_raw(*sub, map, lim)?),
            min,
            max,
        },
    })
}

struct EbnfParser<'a> {
    src: &'a [u8],
    pos: usize,
    depth: usize,
}

impl EbnfParser<'_> {
    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }
    fn starts_with(&self, s: &[u8]) -> bool {
        self.src[self.pos..].starts_with(s)
    }

    fn skip_hspace(&mut self) {
        while self.pos < self.src.len() {
            match self.src[self.pos] {
                b' ' | b'\t' | b'\r' => self.pos += 1,
                b'#' => {
                    while self.pos < self.src.len() && self.src[self.pos] != b'\n' {
                        self.pos += 1;
                    }
                }
                b'/' if self.starts_with(b"//") => {
                    while self.pos < self.src.len() && self.src[self.pos] != b'\n' {
                        self.pos += 1;
                    }
                }
                b'/' if self.starts_with(b"/*") => {
                    self.pos += 2;
                    while self.pos < self.src.len() && !self.starts_with(b"*/") {
                        self.pos += 1;
                    }
                    if self.starts_with(b"*/") {
                        self.pos += 2;
                    }
                }
                _ => break,
            }
        }
    }

    fn skip_ws(&mut self) {
        loop {
            let b0 = self.pos;
            self.skip_hspace();
            while self.peek() == Some(b'\n') {
                self.pos += 1;
                self.skip_hspace();
            }
            if self.pos == b0 {
                break;
            }
        }
    }

    fn skip_expr_ws(&mut self) {
        loop {
            self.skip_hspace();
            if self.peek() == Some(b'\n') {
                let save = self.pos;
                self.pos += 1;
                let mut q = Self {
                    src: self.src,
                    pos: self.pos,
                    depth: 0,
                };
                q.skip_ws();
                if q.read_ident().is_ok() && {
                    q.skip_hspace();
                    q.starts_with(b"::=") || q.starts_with(b"=")
                } {
                    self.pos = save;
                    break;
                }
            } else {
                break;
            }
        }
    }

    fn read_ident(&mut self) -> Result<String, CompileError> {
        let s = self.pos;
        while self
            .peek()
            .is_some_and(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            self.pos += 1;
        }
        if self.pos == s {
            return Err(CompileError::EbnfSyntax(format!(
                "expected ident at {}",
                self.pos
            )));
        }
        Ok(String::from_utf8_lossy(&self.src[s..self.pos]).into_owned())
    }

    fn parse_alt(&mut self) -> Result<RawExpr, CompileError> {
        let mut v = vec![self.parse_seq()?];
        loop {
            self.skip_expr_ws();
            if self.peek() == Some(b'|') {
                self.pos += 1;
                v.push(self.parse_seq()?);
            } else {
                break;
            }
        }
        Ok(if v.len() == 1 {
            v.pop().unwrap()
        } else {
            RawExpr::Alt(v)
        })
    }

    fn parse_seq(&mut self) -> Result<RawExpr, CompileError> {
        let mut items = Vec::new();
        loop {
            self.skip_expr_ws();
            match self.peek() {
                None | Some(b'|' | b')' | b';' | b'\n') => break,
                _ => {
                    let a = self.parse_atom()?;
                    items.push(self.parse_quant(a)?);
                }
            }
        }
        Ok(match items.len() {
            0 => RawExpr::Empty,
            1 => items.pop().unwrap(),
            _ => RawExpr::Seq(items),
        })
    }

    fn parse_atom(&mut self) -> Result<RawExpr, CompileError> {
        self.skip_expr_ws();
        match self
            .peek()
            .ok_or_else(|| CompileError::EbnfSyntax("unexpected EOF".into()))?
        {
            b'(' => {
                if self.depth >= MAX_EBNF_NESTING {
                    return Err(CompileError::EbnfSyntax(format!(
                        "parenthesis nesting depth exceeded {MAX_EBNF_NESTING}"
                    )));
                }
                self.pos += 1;
                self.depth += 1;
                let sub = self.parse_alt();
                self.depth -= 1;
                let sub = sub?;
                self.skip_expr_ws();
                if self.peek() != Some(b')') {
                    return Err(CompileError::EbnfSyntax("unclosed '('".into()));
                }
                self.pos += 1;
                Ok(sub)
            }
            q @ (b'"' | b'\'') => self.read_quoted(q),
            b'[' => self.read_bracket_class(),
            b'/' => self.read_slash_regex(),
            _ => Ok(RawExpr::Sym(self.read_ident()?)),
        }
    }

    fn read_quoted(&mut self, quote: u8) -> Result<RawExpr, CompileError> {
        self.pos += 1;
        let mut out = Vec::new();
        while let Some(b) = self.peek() {
            self.pos += 1;
            if b == quote {
                return Ok(RawExpr::Bytes(out));
            }
            if b != b'\\' {
                out.push(b);
                continue;
            }
            let esc = self
                .peek()
                .ok_or_else(|| CompileError::EbnfSyntax("dangling '\\'".into()))?;
            self.pos += 1;
            match esc {
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'\\' | b'"' | b'\'' => out.push(esc),
                b'x' => {
                    let h = std::str::from_utf8(
                        self.src
                            .get(self.pos..self.pos + 2)
                            .ok_or_else(|| CompileError::EbnfSyntax("short \\x".into()))?,
                    )
                    .unwrap_or("");
                    self.pos += 2;
                    out.push(
                        u8::from_str_radix(h, 16)
                            .map_err(|_| CompileError::EbnfSyntax("bad \\x".into()))?,
                    );
                }
                other => out.push(other),
            }
        }
        Err(CompileError::EbnfSyntax("unclosed string literal".into()))
    }

    fn read_bracket_class(&mut self) -> Result<RawExpr, CompileError> {
        let start = self.pos;
        self.pos += 1;
        if self.peek() == Some(b'^') {
            self.pos += 1;
        }
        let mut first = true;
        while let Some(b) = self.peek() {
            self.pos += 1;
            if b == b']' && !first {
                let s = std::str::from_utf8(&self.src[start..self.pos])
                    .map_err(|_| CompileError::EbnfSyntax("bad UTF-8 class".into()))?;
                return Ok(RawExpr::Regex(format!("^{s}$")));
            }
            first = false;
            if b == b'\\' && self.pos < self.src.len() {
                self.pos += 1;
            }
        }
        Err(CompileError::EbnfSyntax("unclosed '['".into()))
    }

    fn read_slash_regex(&mut self) -> Result<RawExpr, CompileError> {
        self.pos += 1;
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b == b'/' {
                let pat = std::str::from_utf8(&self.src[start..self.pos])
                    .map_err(|_| CompileError::EbnfSyntax("bad UTF-8 regex".into()))?;
                self.pos += 1;
                return Ok(RawExpr::Regex(pat.to_string()));
            }
            self.pos += if b == b'\\' { 2 } else { 1 };
        }
        Err(CompileError::EbnfSyntax("unclosed /regex/".into()))
    }

    fn parse_quant(&mut self, sub: RawExpr) -> Result<RawExpr, CompileError> {
        self.skip_hspace();
        match self.peek() {
            Some(b'*') => {
                self.pos += 1;
                Ok(RawExpr::Repeat {
                    sub: Box::new(sub),
                    min: 0,
                    max: None,
                })
            }
            Some(b'+') => {
                self.pos += 1;
                Ok(RawExpr::Repeat {
                    sub: Box::new(sub),
                    min: 1,
                    max: None,
                })
            }
            Some(b'?') => {
                self.pos += 1;
                Ok(RawExpr::Repeat {
                    sub: Box::new(sub),
                    min: 0,
                    max: Some(1),
                })
            }
            _ => Ok(sub),
        }
    }
}
