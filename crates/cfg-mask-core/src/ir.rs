//! Intermediate grammar representation shared by EBNF and JSON Schema compilers.

use crate::dfa::ByteDfa;
use crate::errors::CompileError;

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) enum IrExpr {
    Empty,
    Bytes(Vec<u8>),
    ByteRange(u8, u8),
    Dfa(ByteDfa),
    RuleRef(usize),
    Seq(Vec<IrExpr>),
    Alt(Vec<IrExpr>),
    Repeat {
        sub: Box<IrExpr>,
        min: u32,
        max: Option<u32>,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct IrRule {
    #[allow(dead_code)]
    pub name: String,
    pub expr: IrExpr,
}

#[derive(Clone, Debug)]
pub(crate) struct GrammarIr {
    pub rules: Vec<IrRule>,
    pub root: usize,
}

pub(crate) fn rewrite_direct_left_recursion(
    rule_id: usize,
    expr: IrExpr,
    name: &str,
) -> Result<IrExpr, CompileError> {
    let branches = match expr {
        IrExpr::Alt(v) => v,
        other => vec![other],
    };
    let mut alphas = Vec::new();
    let mut betas = Vec::new();
    for br in branches {
        match br {
            IrExpr::RuleRef(r) if r == rule_id => {
                return Err(CompileError::UnguardedRecursion(name.to_string()));
            }
            IrExpr::Seq(mut items) if matches!(items.first(), Some(&IrExpr::RuleRef(r)) if r == rule_id) =>
            {
                items.remove(0);
                alphas.push(if items.len() == 1 {
                    items.pop().unwrap()
                } else {
                    IrExpr::Seq(items)
                });
            }
            other => betas.push(other),
        }
    }
    if alphas.is_empty() {
        return Ok(if betas.len() == 1 {
            betas.pop().unwrap()
        } else {
            IrExpr::Alt(betas)
        });
    }
    if betas.is_empty() {
        return Err(CompileError::UnguardedRecursion(name.to_string()));
    }
    let head = if betas.len() == 1 {
        betas.pop().unwrap()
    } else {
        IrExpr::Alt(betas)
    };
    let tail_sub = if alphas.len() == 1 {
        alphas.pop().unwrap()
    } else {
        IrExpr::Alt(alphas)
    };
    Ok(IrExpr::Seq(vec![
        head,
        IrExpr::Repeat {
            sub: Box::new(tail_sub),
            min: 0,
            max: None,
        },
    ]))
}
