//! Shared RFC 8259 JSON primitive rules and RFC 6901 JSON Pointer `$ref` resolution.

use crate::dfa::{ByteDfa, DEAD_STATE};
use crate::diagnostics::SchemaLoweringStats;
use crate::errors::CompileError;
use crate::ir::{IrExpr, IrRule};
use crate::json_dfa::compile_codepoint_length_dfa;
use crate::json_numeric::{compile_canonical_integer_dfa, compile_canonical_number_dfa};
use crate::CompileLimits;
use serde_json::Value;
use std::collections::HashMap;

pub(crate) const RFC8259_STRING_REGEX: &str = concat!(
    r#"^"([^"\\\x00-\x1f]|\\(["\\/bfnrt]|u("#,
    r#"[0-9a-ce-fA-CE-F][0-9a-fA-F]{3}|[dD][0-7][0-9a-fA-F]{2}|"#,
    r#"[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2})))*"$"#
);

#[derive(Clone, Copy, Debug)]
pub(crate) enum RefState {
    InProgress(usize),
    Resolved(Option<usize>),
}

pub(crate) struct SchemaCtx<'a> {
    pub root_doc: &'a Value,
    pub lim: CompileLimits,
    pub rules: Vec<IrRule>,
    pub ref_memo: HashMap<String, RefState>,
    pub depth: usize,
    pub stats: SchemaLoweringStats,
    ir_budget_used: usize,
    dfa_budget_used: usize,
    ws_rule: Option<usize>,
    null_rule: Option<usize>,
    bool_rule: Option<usize>,
    int_rule: Option<usize>,
    num_rule: Option<usize>,
    str_rule: Option<usize>,
    str_dfa_cache: Option<ByteDfa>,
    decoded_str_dfa_cache: Option<ByteDfa>,
    canon_int_dfa_cache: Option<ByteDfa>,
    canon_num_dfa_cache: Option<ByteDfa>,
    any_rule: Option<usize>,
}

impl<'a> SchemaCtx<'a> {
    pub fn new(root_doc: &'a Value, lim: CompileLimits) -> Self {
        Self {
            root_doc,
            lim,
            rules: Vec::new(),
            ref_memo: HashMap::new(),
            depth: 0,
            stats: SchemaLoweringStats::default(),
            ir_budget_used: 0,
            dfa_budget_used: 0,
            ws_rule: None,
            null_rule: None,
            bool_rule: None,
            int_rule: None,
            num_rule: None,
            str_rule: None,
            str_dfa_cache: None,
            decoded_str_dfa_cache: None,
            canon_int_dfa_cache: None,
            canon_num_dfa_cache: None,
            any_rule: None,
        }
    }

    pub fn charge_ir(&mut self, units: usize) -> Result<(), CompileError> {
        let cap = (self.lim.max_dfa_states as usize)
            .saturating_mul(4)
            .min(262_144);
        self.ir_budget_used = self.ir_budget_used.saturating_add(units);
        if self.ir_budget_used > cap {
            return Err(CompileError::DfaStateLimitExceeded {
                limit: self.lim.max_dfa_states,
            });
        }
        Ok(())
    }

    pub fn charge_dfa(&mut self, states: usize) -> Result<(), CompileError> {
        let cap = (self.lim.max_dfa_states as usize)
            .saturating_mul(4)
            .min(262_144);
        self.dfa_budget_used = self.dfa_budget_used.saturating_add(states);
        if self.dfa_budget_used > cap {
            return Err(CompileError::DfaStateLimitExceeded {
                limit: self.lim.max_dfa_states,
            });
        }
        Ok(())
    }

    pub fn dead_expr(&self) -> IrExpr {
        IrExpr::Dfa(ByteDfa::from_raw_parts(
            vec![[DEAD_STATE; 256]],
            vec![false],
            DEAD_STATE,
        ))
    }

    pub fn alloc_rule(&mut self, name: impl Into<String>) -> usize {
        let id = self.rules.len();
        self.rules.push(IrRule {
            name: name.into(),
            expr: IrExpr::Empty,
        });
        id
    }

    pub fn ws(&mut self) -> IrExpr {
        let id = *self.ws_rule.get_or_insert_with(|| {
            let w = IrExpr::Alt(vec![
                IrExpr::Bytes(vec![b' ']),
                IrExpr::Bytes(vec![b'\t']),
                IrExpr::Bytes(vec![b'\n']),
                IrExpr::Bytes(vec![b'\r']),
            ]);
            let r = self.rules.len();
            self.rules.push(IrRule {
                name: "$ws".into(),
                expr: IrExpr::Repeat {
                    sub: Box::new(w),
                    min: 0,
                    max: Some(8),
                },
            });
            r
        });
        IrExpr::RuleRef(id)
    }

    pub fn json_null(&mut self) -> IrExpr {
        let id = *self.null_rule.get_or_insert_with(|| {
            let r = self.rules.len();
            self.rules.push(IrRule {
                name: "$null".into(),
                expr: IrExpr::Bytes(b"null".to_vec()),
            });
            r
        });
        IrExpr::RuleRef(id)
    }

    pub fn json_bool(&mut self) -> IrExpr {
        let id = *self.bool_rule.get_or_insert_with(|| {
            let r = self.rules.len();
            let e = IrExpr::Alt(vec![
                IrExpr::Bytes(b"true".to_vec()),
                IrExpr::Bytes(b"false".to_vec()),
            ]);
            self.rules.push(IrRule {
                name: "$bool".into(),
                expr: e,
            });
            r
        });
        IrExpr::RuleRef(id)
    }

    pub fn json_int(&mut self) -> IrExpr {
        let id = *self.int_rule.get_or_insert_with(|| {
            let r = self.rules.len();
            self.rules.push(IrRule {
                name: "$int".into(),
                expr: build_int_expr(),
            });
            r
        });
        IrExpr::RuleRef(id)
    }

    pub fn json_num(&mut self) -> IrExpr {
        let id = *self.num_rule.get_or_insert_with(|| {
            let frac = IrExpr::Seq(vec![
                IrExpr::Bytes(b".".to_vec()),
                IrExpr::Repeat {
                    sub: Box::new(IrExpr::ByteRange(b'0', b'9')),
                    min: 1,
                    max: Some(12),
                },
            ]);
            let exp_sign = IrExpr::Alt(vec![
                IrExpr::Bytes(b"+".to_vec()),
                IrExpr::Bytes(b"-".to_vec()),
            ]);
            let exp = IrExpr::Seq(vec![
                IrExpr::Alt(vec![
                    IrExpr::Bytes(b"e".to_vec()),
                    IrExpr::Bytes(b"E".to_vec()),
                ]),
                IrExpr::Repeat {
                    sub: Box::new(exp_sign),
                    min: 0,
                    max: Some(1),
                },
                IrExpr::Alt(vec![
                    IrExpr::Repeat {
                        sub: Box::new(IrExpr::ByteRange(b'0', b'9')),
                        min: 1,
                        max: Some(2),
                    },
                    IrExpr::Seq(vec![
                        IrExpr::ByteRange(b'1', b'2'),
                        IrExpr::ByteRange(b'0', b'9'),
                        IrExpr::ByteRange(b'0', b'9'),
                    ]),
                ]),
            ]);
            let r = self.rules.len();
            self.rules.push(IrRule {
                name: "$num".into(),
                expr: IrExpr::Seq(vec![
                    build_int_expr(),
                    IrExpr::Repeat {
                        sub: Box::new(frac),
                        min: 0,
                        max: Some(1),
                    },
                    IrExpr::Repeat {
                        sub: Box::new(exp),
                        min: 0,
                        max: Some(1),
                    },
                ]),
            });
            r
        });
        IrExpr::RuleRef(id)
    }

    pub fn json_str_dfa(&mut self) -> Result<ByteDfa, CompileError> {
        if let Some(d) = &self.str_dfa_cache {
            return Ok(d.clone());
        }
        let d = ByteDfa::compile_anchored(RFC8259_STRING_REGEX, self.lim)?;
        self.str_dfa_cache = Some(d.clone());
        Ok(d)
    }

    pub fn decoded_any_str_dfa(&mut self) -> Result<ByteDfa, CompileError> {
        if let Some(d) = &self.decoded_str_dfa_cache {
            return Ok(d.clone());
        }
        let d = compile_codepoint_length_dfa(0, None, self.lim)?;
        self.decoded_str_dfa_cache = Some(d.clone());
        Ok(d)
    }

    pub fn canonical_int_dfa(&mut self) -> Result<ByteDfa, CompileError> {
        if let Some(d) = &self.canon_int_dfa_cache {
            return Ok(d.clone());
        }
        let d = compile_canonical_integer_dfa(self.lim)?;
        self.canon_int_dfa_cache = Some(d.clone());
        Ok(d)
    }

    pub fn canonical_num_dfa(&mut self) -> Result<ByteDfa, CompileError> {
        if let Some(d) = &self.canon_num_dfa_cache {
            return Ok(d.clone());
        }
        let d = compile_canonical_number_dfa(self.lim)?;
        self.canon_num_dfa_cache = Some(d.clone());
        Ok(d)
    }

    pub fn json_str(&mut self) -> Result<IrExpr, CompileError> {
        if let Some(id) = self.str_rule {
            return Ok(IrExpr::RuleRef(id));
        }
        let dfa = self.json_str_dfa()?;
        let id = self.alloc_rule("$str");
        self.rules[id].expr = IrExpr::Dfa(dfa);
        self.str_rule = Some(id);
        Ok(IrExpr::RuleRef(id))
    }

    pub fn json_any(&mut self) -> Result<IrExpr, CompileError> {
        if let Some(id) = self.any_rule {
            return Ok(IrExpr::RuleRef(id));
        }
        let id = self.alloc_rule("$any");
        self.any_rule = Some(id);
        let (ws, s, n, b, nl) = (
            self.ws(),
            self.json_str()?,
            self.json_num(),
            self.json_bool(),
            self.json_null(),
        );
        let val = IrExpr::RuleRef(id);
        let comma_val = IrExpr::Seq(vec![
            ws.clone(),
            IrExpr::Bytes(b",".to_vec()),
            ws.clone(),
            val.clone(),
        ]);
        let arr_body = IrExpr::Seq(vec![
            val.clone(),
            IrExpr::Repeat {
                sub: Box::new(comma_val),
                min: 0,
                max: None,
            },
        ]);
        let arr = IrExpr::Seq(vec![
            IrExpr::Bytes(b"[".to_vec()),
            ws.clone(),
            IrExpr::Repeat {
                sub: Box::new(arr_body),
                min: 0,
                max: Some(1),
            },
            ws.clone(),
            IrExpr::Bytes(b"]".to_vec()),
        ]);
        let kv = IrExpr::Seq(vec![
            s.clone(),
            ws.clone(),
            IrExpr::Bytes(b":".to_vec()),
            ws.clone(),
            val,
        ]);
        let comma_kv = IrExpr::Seq(vec![
            ws.clone(),
            IrExpr::Bytes(b",".to_vec()),
            ws.clone(),
            kv.clone(),
        ]);
        let obj_body = IrExpr::Seq(vec![
            kv,
            IrExpr::Repeat {
                sub: Box::new(comma_kv),
                min: 0,
                max: None,
            },
        ]);
        let obj = IrExpr::Seq(vec![
            IrExpr::Bytes(b"{".to_vec()),
            ws.clone(),
            IrExpr::Repeat {
                sub: Box::new(obj_body),
                min: 0,
                max: Some(1),
            },
            ws,
            IrExpr::Bytes(b"}".to_vec()),
        ]);
        self.rules[id].expr = IrExpr::Alt(vec![nl, b, n, s, arr, obj]);
        Ok(IrExpr::RuleRef(id))
    }
}

fn build_int_expr() -> IrExpr {
    let sign = IrExpr::Repeat {
        sub: Box::new(IrExpr::Bytes(b"-".to_vec())),
        min: 0,
        max: Some(1),
    };
    let body = IrExpr::Alt(vec![
        IrExpr::Bytes(b"0".to_vec()),
        IrExpr::Seq(vec![
            IrExpr::ByteRange(b'1', b'9'),
            IrExpr::Repeat {
                sub: Box::new(IrExpr::ByteRange(b'0', b'9')),
                min: 0,
                max: Some(17),
            },
        ]),
    ]);
    IrExpr::Seq(vec![sign, body])
}

pub(crate) fn resolve_json_pointer<'a>(
    root: &'a Value,
    reference: &str,
) -> Result<&'a Value, CompileError> {
    if reference == "#" {
        return Ok(root);
    }
    let Some(rest) = reference.strip_prefix("#/") else {
        return Err(CompileError::InvalidJsonSchema(format!(
            "unsupported $ref '{reference}'"
        )));
    };
    let mut cur = root;
    for raw_seg in rest.split('/') {
        let seg = raw_seg.replace("~1", "/").replace("~0", "~");
        cur = match cur {
            Value::Object(m) => m.get(&seg),
            Value::Array(a) => seg.parse::<usize>().ok().and_then(|i| a.get(i)),
            _ => None,
        }
        .ok_or_else(|| CompileError::InvalidJsonSchema(format!("unresolved $ref '{reference}'")))?;
    }
    Ok(cur)
}
