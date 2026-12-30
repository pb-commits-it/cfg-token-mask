//! Regular expression AST and recursive-descent parser.

use crate::errors::CompileError;

#[derive(Clone, Debug)]
pub(crate) enum RegexAst {
    Empty,
    ByteRange(u8, u8),
    Codepoints(Vec<(u32, u32)>),
    Seq(Vec<RegexAst>),
    Alt(Vec<RegexAst>),
    Repeat {
        sub: Box<RegexAst>,
        min: u32,
        max: Option<u32>,
    },
}

pub(crate) struct ParsedRegex {
    pub anchored_start: bool,
    pub anchored_end: bool,
    pub ast: RegexAst,
}

const MAX_REGEX_NESTING: usize = 128;

pub(crate) fn parse_regex(pattern: &str) -> Result<ParsedRegex, CompileError> {
    let chars: Vec<char> = pattern.chars().collect();
    let mut p = Parser {
        chars: &chars,
        pos: 0,
        depth: 0,
    };
    let anchored_start = p.eat('^');
    let ast = p.parse_alt()?;
    let anchored_end = p.eat('$');
    if p.pos != p.chars.len() {
        return Err(CompileError::RegexSyntax(format!(
            "unexpected char at {}",
            p.pos
        )));
    }
    if (anchored_start || anchored_end) && matches!(ast, RegexAst::Alt(_)) {
        return Err(CompileError::RegexSyntax(
            "parenthesize top-level alternation when using ^ or $ anchors: ^(a|b)$".into(),
        ));
    }
    Ok(ParsedRegex {
        anchored_start,
        anchored_end,
        ast,
    })
}

struct Parser<'a> {
    chars: &'a [char],
    pos: usize,
    depth: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }
    fn eat(&mut self, c: char) -> bool {
        if self.peek() == Some(c) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn parse_alt(&mut self) -> Result<RegexAst, CompileError> {
        let mut branches = vec![self.parse_seq()?];
        while self.eat('|') {
            branches.push(self.parse_seq()?);
        }
        Ok(if branches.len() == 1 {
            branches.pop().unwrap()
        } else {
            RegexAst::Alt(branches)
        })
    }

    fn parse_seq(&mut self) -> Result<RegexAst, CompileError> {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' || (c == '$' && self.pos + 1 == self.chars.len()) {
                break;
            }
            let atom = self.parse_atom()?;
            items.push(self.parse_quantifier(atom)?);
        }
        Ok(match items.len() {
            0 => RegexAst::Empty,
            1 => items.pop().unwrap(),
            _ => RegexAst::Seq(items),
        })
    }

    fn parse_atom(&mut self) -> Result<RegexAst, CompileError> {
        let c = self
            .peek()
            .ok_or_else(|| CompileError::RegexSyntax("unexpected EOF".into()))?;
        self.pos += 1;
        match c {
            '(' => {
                if self.depth >= MAX_REGEX_NESTING {
                    return Err(CompileError::RegexSyntax(format!(
                        "group nesting depth exceeded {MAX_REGEX_NESTING}"
                    )));
                }
                if self.peek() == Some('?') {
                    self.pos += 1;
                    if !self.eat(':') {
                        return Err(CompileError::RegexSyntax("unsupported (?...) group".into()));
                    }
                }
                self.depth += 1;
                let sub = self.parse_alt();
                self.depth -= 1;
                let sub = sub?;
                if !self.eat(')') {
                    return Err(CompileError::RegexSyntax("unclosed '('".into()));
                }
                Ok(sub)
            }
            '.' => Ok(RegexAst::Codepoints(vec![
                (0x00, 0x09),
                (0x0B, 0x0C),
                (0x0E, 0x2027),
                (0x202A, 0x10FFFF),
            ])),
            '[' => self.parse_class(),
            '\\' => self.parse_escape(false),
            '^' | '$' => Err(CompileError::RegexSyntax(
                "unescaped mid-pattern '^' or '$' anchor".into(),
            )),
            '*' | '+' | '?' | '{' => Err(CompileError::RegexSyntax("dangling quantifier".into())),
            lit => Ok(RegexAst::Codepoints(vec![(lit as u32, lit as u32)])),
        }
    }

    fn parse_escape(&mut self, in_class: bool) -> Result<RegexAst, CompileError> {
        let e = self
            .peek()
            .ok_or_else(|| CompileError::RegexSyntax("dangling '\\'".into()))?;
        self.pos += 1;
        Ok(match e {
            'd' => RegexAst::ByteRange(b'0', b'9'),
            'D' => RegexAst::Codepoints(vec![(0, 0x2F), (0x3A, 0x10FFFF)]),
            's' => RegexAst::Codepoints(vec![(0x09, 0x0D), (0x20, 0x20)]),
            'S' => RegexAst::Codepoints(vec![(0, 0x08), (0x0E, 0x1F), (0x21, 0x10FFFF)]),
            'w' => {
                RegexAst::Codepoints(vec![(0x30, 0x39), (0x41, 0x5A), (0x5F, 0x5F), (0x61, 0x7A)])
            }
            'W' => RegexAst::Codepoints(vec![
                (0, 0x2F),
                (0x3A, 0x40),
                (0x5B, 0x5E),
                (0x60, 0x60),
                (0x7B, 0x10FFFF),
            ]),
            'n' => RegexAst::ByteRange(b'\n', b'\n'),
            'r' => RegexAst::ByteRange(b'\r', b'\r'),
            't' => RegexAst::ByteRange(b'\t', b'\t'),
            'f' => RegexAst::ByteRange(0x0C, 0x0C),
            'v' => RegexAst::ByteRange(0x0B, 0x0B),
            '0' => {
                if self.peek().is_some_and(|c| c.is_ascii_digit()) {
                    return Err(CompileError::RegexSyntax(
                        "octal escapes are not supported".into(),
                    ));
                }
                RegexAst::ByteRange(0x00, 0x00)
            }
            'b' if in_class => RegexAst::ByteRange(0x08, 0x08),
            'x' => {
                let v = self.read_hex(2)?;
                RegexAst::Codepoints(vec![(v, v)])
            }
            'u' => {
                let v = self.read_hex(4)?;
                RegexAst::Codepoints(vec![(v, v)])
            }
            c if c.is_ascii_alphanumeric() => {
                return Err(CompileError::RegexSyntax(format!(
                    "unsupported regex escape '\\{c}'"
                )));
            }
            other => RegexAst::Codepoints(vec![(other as u32, other as u32)]),
        })
    }

    fn read_hex(&mut self, digits: usize) -> Result<u32, CompileError> {
        if self.pos + digits > self.chars.len() {
            return Err(CompileError::RegexSyntax("short hex escape".into()));
        }
        let s: String = self.chars[self.pos..self.pos + digits].iter().collect();
        self.pos += digits;
        u32::from_str_radix(&s, 16).map_err(|_| CompileError::RegexSyntax("bad hex escape".into()))
    }

    fn parse_class(&mut self) -> Result<RegexAst, CompileError> {
        let neg = self.eat('^');
        let mut ranges: Vec<(u32, u32)> = Vec::new();
        let mut first = true;
        while let Some(c) = self.peek() {
            if c == ']' && !first {
                self.pos += 1;
                return Ok(RegexAst::Codepoints(finalize_ranges(ranges, neg)));
            }
            first = false;
            let lo = self.read_class_item(&mut ranges)?;
            let Some(lo_cp) = lo else { continue };
            if self.peek() == Some('-') && self.chars.get(self.pos + 1).copied() != Some(']') {
                self.pos += 1;
                let hi_cp = self
                    .read_class_item(&mut ranges)?
                    .ok_or_else(|| CompileError::RegexSyntax("bad class range".into()))?;
                if lo_cp > hi_cp {
                    return Err(CompileError::RegexSyntax("inverted class range".into()));
                }
                ranges.push((lo_cp, hi_cp));
            } else {
                ranges.push((lo_cp, lo_cp));
            }
        }
        Err(CompileError::RegexSyntax("unclosed '['".into()))
    }

    fn read_class_item(&mut self, out: &mut Vec<(u32, u32)>) -> Result<Option<u32>, CompileError> {
        let c = self
            .peek()
            .ok_or_else(|| CompileError::RegexSyntax("unclosed '['".into()))?;
        self.pos += 1;
        if c != '\\' {
            return Ok(Some(c as u32));
        }
        match self.parse_escape(true)? {
            RegexAst::ByteRange(a, b) if a == b => Ok(Some(a as u32)),
            RegexAst::ByteRange(a, b) => {
                out.push((a as u32, b as u32));
                Ok(None)
            }
            RegexAst::Codepoints(v) if v.len() == 1 && v[0].0 == v[0].1 => Ok(Some(v[0].0)),
            RegexAst::Codepoints(v) => {
                out.extend(v);
                Ok(None)
            }
            _ => unreachable!(),
        }
    }

    fn parse_quantifier(&mut self, sub: RegexAst) -> Result<RegexAst, CompileError> {
        match self.peek() {
            Some('*') => {
                self.pos += 1;
                Ok(RegexAst::Repeat {
                    sub: Box::new(sub),
                    min: 0,
                    max: None,
                })
            }
            Some('+') => {
                self.pos += 1;
                Ok(RegexAst::Repeat {
                    sub: Box::new(sub),
                    min: 1,
                    max: None,
                })
            }
            Some('?') => {
                self.pos += 1;
                Ok(RegexAst::Repeat {
                    sub: Box::new(sub),
                    min: 0,
                    max: Some(1),
                })
            }
            Some('{') => {
                self.pos += 1;
                let min = self.read_u32()?;
                let max = if self.eat(',') {
                    if self.peek() == Some('}') {
                        None
                    } else {
                        Some(self.read_u32()?)
                    }
                } else {
                    Some(min)
                };
                if !self.eat('}') {
                    return Err(CompileError::RegexSyntax("unclosed '{'".into()));
                }
                if let Some(mx) = max {
                    if mx < min {
                        return Err(CompileError::RegexSyntax("max < min in {m,n}".into()));
                    }
                }
                Ok(RegexAst::Repeat {
                    sub: Box::new(sub),
                    min,
                    max,
                })
            }
            _ => Ok(sub),
        }
    }

    fn read_u32(&mut self) -> Result<u32, CompileError> {
        let start = self.pos;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.pos += 1;
        }
        let s: String = self.chars[start..self.pos].iter().collect();
        s.parse::<u32>()
            .map_err(|_| CompileError::RegexSyntax("invalid quantifier bound".into()))
    }
}

fn finalize_ranges(mut ranges: Vec<(u32, u32)>, negate: bool) -> Vec<(u32, u32)> {
    ranges.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::new();
    for (lo, hi) in ranges {
        if let Some(last) = merged.last_mut() {
            if lo <= last.1.saturating_add(1) {
                last.1 = last.1.max(hi);
                continue;
            }
        }
        merged.push((lo, hi));
    }
    if !negate {
        return merged;
    }
    let mut comp = Vec::new();
    let mut cur = 0u32;
    for (lo, hi) in merged {
        if cur < lo {
            comp.push((cur, lo - 1));
        }
        if hi >= 0x10FFFF {
            return comp;
        }
        cur = hi + 1;
    }
    if cur <= 0x10FFFF {
        comp.push((cur, 0x10FFFF));
    }
    comp
}
