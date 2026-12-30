//! Draft 2020-12 JSON object property-subset bitmask and tuple/bounded array lowering.

use crate::dfa::ByteDfa;
use crate::errors::CompileError;
use crate::ir::IrExpr;
use crate::json_dfa::compile_exact_json_key_dfa;
use crate::json_primitives::SchemaCtx;

pub(crate) struct PropSpec {
    pub key: String,
    pub val: IrExpr,
    pub required: bool,
}

pub(crate) fn build_object_expr(
    ctx: &mut SchemaCtx<'_>,
    props: Vec<PropSpec>,
    additional: Option<IrExpr>,
) -> Result<IrExpr, CompileError> {
    let ws = ctx.ws();
    let p = props.len();
    if p.saturating_mul(3) > ctx.lim.max_dfa_states as usize {
        return Err(CompileError::DfaStateLimitExceeded {
            limit: ctx.lim.max_dfa_states,
        });
    }
    if p == 0 {
        let Some(add_val) = additional else {
            return Ok(IrExpr::Seq(vec![
                IrExpr::Bytes(b"{".to_vec()),
                ws,
                IrExpr::Bytes(b"}".to_vec()),
            ]));
        };
        let str_expr = ctx.json_str()?;
        let kv_rule = ctx.alloc_rule("$obj_empty_kv");
        ctx.rules[kv_rule].expr = IrExpr::Seq(vec![
            str_expr,
            ws.clone(),
            IrExpr::Bytes(b":".to_vec()),
            ws.clone(),
            add_val,
        ]);
        let kv = IrExpr::RuleRef(kv_rule);
        let tail = IrExpr::Repeat {
            sub: Box::new(IrExpr::Seq(vec![
                ws.clone(),
                IrExpr::Bytes(b",".to_vec()),
                ws.clone(),
                kv.clone(),
            ])),
            min: 0,
            max: None,
        };
        let body = IrExpr::Repeat {
            sub: Box::new(IrExpr::Seq(vec![kv, tail])),
            min: 0,
            max: Some(1),
        };
        return Ok(IrExpr::Seq(vec![
            IrExpr::Bytes(b"{".to_vec()),
            ws.clone(),
            body,
            ws,
            IrExpr::Bytes(b"}".to_vec()),
        ]));
    }

    if p <= 10 {
        let total_masks = 1usize << p;
        ctx.charge_ir(total_masks.saturating_mul(p + 2))?;
    } else {
        let mut next_req = p;
        let mut branch_count = 0usize;
        for k in (0..=p).rev() {
            if k < p && props[k].required {
                next_req = k;
            }
            branch_count = branch_count.saturating_add(next_req - k + 1);
        }
        branch_count = branch_count.saturating_add(next_req + 1);
        ctx.charge_ir(branch_count.saturating_mul(5))?;
    }

    let mut key_dfas: Vec<ByteDfa> = Vec::with_capacity(p);
    for prop in &props {
        let kd = compile_exact_json_key_dfa(&prop.key, ctx.lim)?;
        ctx.charge_dfa(kd.num_states())?;
        key_dfas.push(kd);
    }

    let other_key_expr = if additional.is_some() {
        let mut rem = ctx.json_str_dfa()?;
        for kd in &key_dfas {
            rem = rem.difference(kd, ctx.lim)?;
            ctx.charge_dfa((rem.num_states() >> 4).max(1))?;
        }
        ctx.charge_dfa(rem.num_states())?;
        Some(IrExpr::Dfa(rem))
    } else {
        None
    };

    let extra_kv = match (other_key_expr, additional) {
        (Some(ok), Some(av)) => {
            let r = ctx.alloc_rule("$obj_extra_kv");
            ctx.rules[r].expr =
                IrExpr::Seq(vec![ok, ws.clone(), IrExpr::Bytes(b":".to_vec()), ws, av]);
            Some(IrExpr::RuleRef(r))
        }
        _ => None,
    };

    if p <= 10 {
        build_subset_object(ctx, props, key_dfas, extra_kv)
    } else {
        build_ordered_object(ctx, props, key_dfas, extra_kv)
    }
}

fn build_subset_object(
    ctx: &mut SchemaCtx<'_>,
    props: Vec<PropSpec>,
    key_dfas: Vec<ByteDfa>,
    extra_kv: Option<IrExpr>,
) -> Result<IrExpr, CompileError> {
    let p = props.len();
    let total_masks = 1usize << p;
    let mut req_mask = 0usize;
    for (i, pr) in props.iter().enumerate() {
        if pr.required {
            req_mask |= 1usize << i;
        }
    }
    let ws = ctx.ws();
    let mut prop_rules = Vec::with_capacity(p);
    for (i, (pr, kd)) in props.into_iter().zip(key_dfas).enumerate() {
        let r = ctx.alloc_rule(format!("$sub_prop_{i}"));
        ctx.rules[r].expr = IrExpr::Seq(vec![
            IrExpr::Dfa(kd),
            ws.clone(),
            IrExpr::Bytes(b":".to_vec()),
            ws.clone(),
            pr.val,
        ]);
        prop_rules.push(r);
    }
    let add_loop = match &extra_kv {
        Some(ekv) => {
            let r = ctx.alloc_rule("$obj_add_loop");
            ctx.rules[r].expr = IrExpr::Repeat {
                sub: Box::new(IrExpr::Seq(vec![
                    ws.clone(),
                    IrExpr::Bytes(b",".to_vec()),
                    ws.clone(),
                    ekv.clone(),
                ])),
                min: 0,
                max: None,
            };
            IrExpr::RuleRef(r)
        }
        None => IrExpr::Empty,
    };

    let mut mask_rules = Vec::with_capacity(total_masks);
    for m in 0..total_masks {
        mask_rules.push(ctx.alloc_rule(format!("$obj_m{m}")));
    }
    for m in 0..total_masks {
        let mut alts = Vec::new();
        if (m & req_mask) == req_mask {
            alts.push(IrExpr::Seq(vec![ws.clone(), IrExpr::Bytes(b"}".to_vec())]));
        }
        for (i, &prule) in prop_rules.iter().enumerate() {
            if (m & (1 << i)) == 0 {
                alts.push(IrExpr::Seq(vec![
                    ws.clone(),
                    IrExpr::Bytes(b",".to_vec()),
                    ws.clone(),
                    IrExpr::RuleRef(prule),
                    IrExpr::RuleRef(mask_rules[m | (1 << i)]),
                ]));
            }
        }
        let step = if alts.len() == 1 {
            alts.pop().unwrap()
        } else {
            IrExpr::Alt(alts)
        };
        ctx.rules[mask_rules[m]].expr = if matches!(add_loop, IrExpr::Empty) {
            step
        } else {
            IrExpr::Seq(vec![add_loop.clone(), step])
        };
    }

    let mut start_alts = Vec::new();
    if req_mask == 0 {
        start_alts.push(IrExpr::Bytes(b"}".to_vec()));
    }
    for (i, &prule) in prop_rules.iter().enumerate() {
        start_alts.push(IrExpr::Seq(vec![
            IrExpr::RuleRef(prule),
            IrExpr::RuleRef(mask_rules[1 << i]),
        ]));
    }
    if let Some(ekv) = extra_kv {
        start_alts.push(IrExpr::Seq(vec![ekv, IrExpr::RuleRef(mask_rules[0])]));
    }
    Ok(IrExpr::Seq(vec![
        IrExpr::Bytes(b"{".to_vec()),
        ws,
        IrExpr::Alt(start_alts),
    ]))
}

fn build_ordered_object(
    ctx: &mut SchemaCtx<'_>,
    props: Vec<PropSpec>,
    key_dfas: Vec<ByteDfa>,
    extra_kv: Option<IrExpr>,
) -> Result<IrExpr, CompileError> {
    let p = props.len();
    let req_flags: Vec<bool> = props.iter().map(|pr| pr.required).collect();
    let ws = ctx.ws();
    let mut tail_rules = Vec::with_capacity(p + 1);
    for k in 0..=p {
        tail_rules.push(ctx.alloc_rule(format!("$obj_ord_{k}")));
    }

    let add_tail = match &extra_kv {
        Some(ekv) => IrExpr::Repeat {
            sub: Box::new(IrExpr::Seq(vec![
                ws.clone(),
                IrExpr::Bytes(b",".to_vec()),
                ws.clone(),
                ekv.clone(),
            ])),
            min: 0,
            max: None,
        },
        None => IrExpr::Empty,
    };

    let mut prop_rules = Vec::with_capacity(p);
    for (j, (prop, kd)) in props.into_iter().zip(key_dfas).enumerate() {
        let r = ctx.alloc_rule(format!("$obj_prop_{j}"));
        ctx.rules[r].expr = IrExpr::Seq(vec![
            IrExpr::Dfa(kd),
            ws.clone(),
            IrExpr::Bytes(b":".to_vec()),
            ws.clone(),
            prop.val,
        ]);
        prop_rules.push(r);
    }

    let close_rule = ctx.alloc_rule("$obj_ord_close");
    ctx.rules[close_rule].expr =
        IrExpr::Seq(vec![add_tail, ws.clone(), IrExpr::Bytes(b"}".to_vec())]);

    for k in 0..=p {
        let mut alts = Vec::new();
        for j in k..p {
            alts.push(IrExpr::Seq(vec![
                ws.clone(),
                IrExpr::Bytes(b",".to_vec()),
                ws.clone(),
                IrExpr::RuleRef(prop_rules[j]),
                IrExpr::RuleRef(tail_rules[j + 1]),
            ]));
            if req_flags[j] {
                break;
            }
        }
        if req_flags[k..].iter().all(|&req| !req) {
            alts.push(IrExpr::RuleRef(close_rule));
        }
        ctx.rules[tail_rules[k]].expr = IrExpr::Alt(alts);
    }

    let mut start_alts = Vec::new();
    for j in 0..p {
        start_alts.push(IrExpr::Seq(vec![
            IrExpr::RuleRef(prop_rules[j]),
            IrExpr::RuleRef(tail_rules[j + 1]),
        ]));
        if req_flags[j] {
            break;
        }
    }
    if req_flags.iter().all(|&req| !req) {
        if let Some(ekv) = extra_kv {
            start_alts.push(IrExpr::Seq(vec![ekv, IrExpr::RuleRef(tail_rules[p])]));
        }
        start_alts.push(IrExpr::Bytes(b"}".to_vec()));
    }
    Ok(IrExpr::Seq(vec![
        IrExpr::Bytes(b"{".to_vec()),
        ws,
        IrExpr::Alt(start_alts),
    ]))
}

pub(crate) fn build_array_expr(
    ctx: &mut SchemaCtx<'_>,
    prefix_items: Vec<IrExpr>,
    tail_item: Option<IrExpr>,
    min_items: u32,
    max_items: Option<u32>,
) -> Result<IrExpr, CompileError> {
    let lim_cap = ctx.lim.max_dfa_states;
    if prefix_items.len() > lim_cap as usize
        || min_items > lim_cap
        || max_items.unwrap_or(min_items) > lim_cap
    {
        return Err(CompileError::DfaStateLimitExceeded { limit: lim_cap });
    }
    if let Some(mx) = max_items {
        if mx < min_items {
            return Err(CompileError::UnproductiveGrammar(
                "maxItems < minItems".into(),
            ));
        }
    }
    let ws = ctx.ws();
    let effective_max = match (&tail_item, max_items) {
        (None, Some(mx)) => Some(mx.min(prefix_items.len() as u32)),
        (None, None) => Some(prefix_items.len() as u32),
        (Some(_), mx) => mx,
    };
    if let Some(emx) = effective_max {
        if emx < min_items {
            return Err(CompileError::UnproductiveGrammar(
                "items:false cap < minItems".into(),
            ));
        }
    }

    let start_n = min_items.max(1) as usize;
    let fixed_bound = prefix_items.len().max(start_n);
    let fixed_top = effective_max.map_or(fixed_bound, |m| (m as usize).min(fixed_bound));
    if fixed_top.saturating_mul(3) > lim_cap as usize {
        return Err(CompileError::DfaStateLimitExceeded { limit: lim_cap });
    }
    ctx.charge_ir(fixed_top.saturating_mul(4).saturating_add(4))?;

    let tail_ref = tail_item.map(|t| {
        let r = ctx.alloc_rule("$arr_item");
        ctx.rules[r].expr = t;
        IrExpr::RuleRef(r)
    });
    let mut prefix_slots: Vec<Option<IrExpr>> = prefix_items.into_iter().map(Some).collect();

    let mut start_branches = Vec::new();
    if min_items == 0 {
        start_branches.push(IrExpr::Bytes(b"]".to_vec()));
    }
    if fixed_top >= 1 {
        let mut tail_rules = Vec::with_capacity(fixed_top + 1);
        tail_rules.push(0); // dummy slot 0
        for k in 1..=fixed_top {
            tail_rules.push(ctx.alloc_rule(format!("$arr_tail_{k}")));
        }
        for k in 1..=fixed_top {
            let expr = if k == fixed_top {
                if let Some(tail) = tail_ref
                    .as_ref()
                    .filter(|_| k == fixed_bound && effective_max != Some(k as u32))
                {
                    let rem_max = effective_max.map(|m| m.saturating_sub(k as u32));
                    let comma_t = IrExpr::Seq(vec![
                        ws.clone(),
                        IrExpr::Bytes(b",".to_vec()),
                        ws.clone(),
                        tail.clone(),
                    ]);
                    IrExpr::Seq(vec![
                        IrExpr::Repeat {
                            sub: Box::new(comma_t),
                            min: 0,
                            max: rem_max,
                        },
                        ws.clone(),
                        IrExpr::Bytes(b"]".to_vec()),
                    ])
                } else {
                    IrExpr::Seq(vec![ws.clone(), IrExpr::Bytes(b"]".to_vec())])
                }
            } else {
                let elem_k = prefix_slots
                    .get_mut(k)
                    .and_then(Option::take)
                    .or_else(|| tail_ref.clone())
                    .unwrap();
                let next_step = IrExpr::Seq(vec![
                    ws.clone(),
                    IrExpr::Bytes(b",".to_vec()),
                    ws.clone(),
                    elem_k,
                    IrExpr::RuleRef(tail_rules[k + 1]),
                ]);
                if k >= min_items as usize {
                    IrExpr::Alt(vec![
                        IrExpr::Seq(vec![ws.clone(), IrExpr::Bytes(b"]".to_vec())]),
                        next_step,
                    ])
                } else {
                    next_step
                }
            };
            ctx.rules[tail_rules[k]].expr = expr;
        }
        let elem_0 = prefix_slots
            .first_mut()
            .and_then(Option::take)
            .or_else(|| tail_ref.clone())
            .unwrap();
        start_branches.push(IrExpr::Seq(vec![elem_0, IrExpr::RuleRef(tail_rules[1])]));
    }
    if start_branches.is_empty() {
        return Err(CompileError::UnproductiveGrammar(
            "empty array branch set".into(),
        ));
    }
    let body = if start_branches.len() == 1 {
        start_branches.pop().unwrap()
    } else {
        IrExpr::Alt(start_branches)
    };
    Ok(IrExpr::Seq(vec![IrExpr::Bytes(b"[".to_vec()), ws, body]))
}
