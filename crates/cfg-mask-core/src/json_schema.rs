//! JSON Schema Draft 2020-12 compiler (`$defs`/`$ref`, `anyOf`, `properties`, `required`, `minItems`, `pattern`).

use crate::dfa::DEAD_STATE;
use crate::errors::CompileError;
use crate::ir::{GrammarIr, IrExpr};
use crate::json_dfa::{compile_constrained_json_string, compile_exact_json_key_dfa};
use crate::json_object::{build_array_expr, build_object_expr, PropSpec};
use crate::json_primitives::{resolve_json_pointer, RefState, SchemaCtx};
use crate::pda::CompiledGrammar;
use crate::trie::VocabIndex;
use crate::CompileLimits;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

pub fn compile_json_schema_str(
    schema: &str,
    vocab: &VocabIndex,
    lim: CompileLimits,
) -> Result<CompiledGrammar, CompileError> {
    if schema.len() > lim.max_schema_bytes {
        return Err(CompileError::SchemaTooLarge {
            len: schema.len(),
            limit: lim.max_schema_bytes,
        });
    }
    let doc: Value =
        serde_json::from_str(schema).map_err(|e| CompileError::InvalidJsonSchema(e.to_string()))?;

    let mut ctx = SchemaCtx::new(&doc, lim);
    let root_val_rule = ctx.alloc_rule("$root_val");
    ctx.ref_memo
        .insert("#".to_string(), RefState::InProgress(root_val_rule));

    let root_body = lower_schema(&mut ctx, &doc)?
        .ok_or_else(|| CompileError::UnproductiveGrammar("JSON Schema is unsatisfiable".into()))?;
    ctx.rules[root_val_rule].expr = root_body;
    ctx.ref_memo
        .insert("#".to_string(), RefState::Resolved(Some(root_val_rule)));

    let ws = ctx.ws();
    let top_rule = ctx.alloc_rule("$top");
    ctx.rules[top_rule].expr = IrExpr::Seq(vec![ws.clone(), IrExpr::RuleRef(root_val_rule), ws]);

    let ir = GrammarIr {
        rules: ctx.rules,
        root: top_rule,
    };
    let sha: [u8; 32] = Sha256::digest(schema.as_bytes()).into();
    CompiledGrammar::from_ir(&ir, sha, vocab, lim)
}

const MAX_SCHEMA_DEPTH: usize = 128;

fn lower_schema(ctx: &mut SchemaCtx<'_>, val: &Value) -> Result<Option<IrExpr>, CompileError> {
    if ctx.depth >= MAX_SCHEMA_DEPTH || ctx.depth >= ctx.lim.max_stack_depth as usize {
        return Err(CompileError::StackDepthLimitExceeded {
            limit: ctx.lim.max_stack_depth,
        });
    }
    ctx.charge_ir(1)?;
    ctx.depth += 1;
    let res = match val {
        Value::Bool(true) => Ok(Some(ctx.json_any()?)),
        Value::Bool(false) => Ok(None),
        Value::Object(obj) => lower_schema_obj(ctx, obj),
        _ => Err(CompileError::InvalidJsonSchema(
            "schema must be boolean or JSON object".into(),
        )),
    };
    ctx.depth -= 1;
    res
}

const SUPPORTED_SCHEMA_KEYWORDS: &[&str] = &[
    "type",
    "const",
    "enum",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "prefixItems",
    "minItems",
    "maxItems",
    "minLength",
    "maxLength",
    "pattern",
    "anyOf",
    "oneOf",
    "$ref",
];

const METADATA_KEYWORDS: &[&str] = &[
    "$schema",
    "$id",
    "$defs",
    "definitions",
    "title",
    "description",
    "default",
    "examples",
    "$comment",
    "readOnly",
    "writeOnly",
    "deprecated",
];

fn validate_object_keywords(obj: &Map<String, Value>) -> Result<(), CompileError> {
    for k in obj.keys() {
        if !SUPPORTED_SCHEMA_KEYWORDS.contains(&k.as_str())
            && !METADATA_KEYWORDS.contains(&k.as_str())
        {
            return Err(CompileError::InvalidJsonSchema(format!(
                "unsupported or unknown JSON Schema keyword '{k}'"
            )));
        }
    }
    if obj.contains_key("$ref") {
        for k in obj.keys() {
            if k != "$ref" && !METADATA_KEYWORDS.contains(&k.as_str()) {
                return Err(CompileError::InvalidJsonSchema(format!(
                    "sibling constraint '{k}' alongside '$ref' is not supported"
                )));
            }
        }
    }
    if obj.contains_key("anyOf") || obj.contains_key("oneOf") {
        for k in obj.keys() {
            if k != "anyOf" && k != "oneOf" && !METADATA_KEYWORDS.contains(&k.as_str()) {
                return Err(CompileError::InvalidJsonSchema(format!(
                    "sibling constraint '{k}' alongside 'anyOf'/'oneOf' is not supported"
                )));
            }
        }
    }
    Ok(())
}

fn lower_schema_obj(
    ctx: &mut SchemaCtx<'_>,
    obj: &Map<String, Value>,
) -> Result<Option<IrExpr>, CompileError> {
    validate_object_keywords(obj)?;
    if let Some(ref_str) = obj.get("$ref").and_then(Value::as_str) {
        match ctx.ref_memo.get(ref_str).copied() {
            Some(RefState::InProgress(id) | RefState::Resolved(Some(id))) => {
                return Ok(Some(IrExpr::RuleRef(id)));
            }
            Some(RefState::Resolved(None)) => return Ok(None),
            None => {}
        }
        let target = resolve_json_pointer(ctx.root_doc, ref_str)?;
        let rule_id = ctx.alloc_rule(ref_str.to_string());
        ctx.ref_memo
            .insert(ref_str.to_string(), RefState::InProgress(rule_id));
        match lower_schema(ctx, target)? {
            Some(expr) => {
                ctx.rules[rule_id].expr = expr;
                ctx.ref_memo
                    .insert(ref_str.to_string(), RefState::Resolved(Some(rule_id)));
                return Ok(Some(IrExpr::RuleRef(rule_id)));
            }
            None => {
                ctx.rules[rule_id].expr = ctx.dead_expr();
                ctx.ref_memo
                    .insert(ref_str.to_string(), RefState::Resolved(None));
                return Ok(None);
            }
        }
    }

    if let Some(any_of) = obj.get("anyOf").or_else(|| obj.get("oneOf")) {
        let arr = any_of
            .as_array()
            .ok_or_else(|| CompileError::InvalidJsonSchema("anyOf must be an array".into()))?;
        if arr.len() > ctx.lim.max_dfa_states as usize {
            return Err(CompileError::DfaStateLimitExceeded {
                limit: ctx.lim.max_dfa_states,
            });
        }
        ctx.charge_ir(arr.len())?;
        let mut branches = Vec::new();
        for sub in arr {
            if let Some(e) = lower_schema(ctx, sub)? {
                branches.push(e);
            }
        }
        if branches.is_empty() {
            return Ok(None);
        }
        return Ok(Some(if branches.len() == 1 {
            branches.pop().unwrap()
        } else {
            IrExpr::Alt(branches)
        }));
    }

    if let Some(cval) = obj.get("const") {
        return Ok(Some(lower_const_value(ctx, cval)?));
    }
    if let Some(eval) = obj.get("enum") {
        let arr = eval
            .as_array()
            .ok_or_else(|| CompileError::InvalidJsonSchema("enum must be an array".into()))?;
        if arr.len() > ctx.lim.max_dfa_states as usize {
            return Err(CompileError::DfaStateLimitExceeded {
                limit: ctx.lim.max_dfa_states,
            });
        }
        ctx.charge_ir(arr.len())?;
        if arr.is_empty() {
            return Ok(None);
        }
        let mut branches = Vec::with_capacity(arr.len());
        for item in arr {
            branches.push(lower_const_value(ctx, item)?);
        }
        return Ok(Some(if branches.len() == 1 {
            branches.pop().unwrap()
        } else {
            IrExpr::Alt(branches)
        }));
    }

    let types = extract_types(obj)?;
    let mut alts = Vec::new();
    for ty in types {
        if let Some(e) = lower_typed(ctx, obj, &ty)? {
            alts.push(e);
        }
    }
    if alts.is_empty() {
        return Ok(None);
    }
    Ok(Some(if alts.len() == 1 {
        alts.pop().unwrap()
    } else {
        IrExpr::Alt(alts)
    }))
}

fn extract_types(obj: &Map<String, Value>) -> Result<Vec<String>, CompileError> {
    if let Some(t) = obj.get("type") {
        match t {
            Value::String(s) => return Ok(vec![s.clone()]),
            Value::Array(arr) => {
                let mut out = Vec::with_capacity(arr.len());
                for v in arr {
                    let s = v.as_str().ok_or_else(|| {
                        CompileError::InvalidJsonSchema("type array item must be string".into())
                    })?;
                    out.push(s.to_string());
                }
                return Ok(out);
            }
            _ => {
                return Err(CompileError::InvalidJsonSchema(
                    "invalid 'type' keyword".into(),
                ))
            }
        }
    }
    if obj.contains_key("properties")
        || obj.contains_key("required")
        || obj.contains_key("additionalProperties")
    {
        return Ok(vec!["object".into()]);
    }
    if obj.contains_key("items")
        || obj.contains_key("prefixItems")
        || obj.contains_key("minItems")
        || obj.contains_key("maxItems")
    {
        return Ok(vec!["array".into()]);
    }
    if obj.contains_key("pattern") || obj.contains_key("minLength") || obj.contains_key("maxLength")
    {
        return Ok(vec!["string".into()]);
    }
    Ok(vec!["any".into()])
}

fn lower_typed(
    ctx: &mut SchemaCtx<'_>,
    obj: &Map<String, Value>,
    ty: &str,
) -> Result<Option<IrExpr>, CompileError> {
    match ty {
        "any" => Ok(Some(ctx.json_any()?)),
        "null" => Ok(Some(ctx.json_null())),
        "boolean" => Ok(Some(ctx.json_bool())),
        "integer" => Ok(Some(ctx.json_int())),
        "number" => Ok(Some(ctx.json_num())),
        "string" => {
            let pat = match obj.get("pattern") {
                Some(v) => Some(v.as_str().ok_or_else(|| {
                    CompileError::InvalidJsonSchema("pattern must be string".into())
                })?),
                None => None,
            };
            let min_l = read_opt_u32(obj, "minLength")?;
            let max_l = read_opt_u32(obj, "maxLength")?;
            if let (Some(mn), Some(mx)) = (min_l, max_l) {
                if mx < mn {
                    return Ok(None);
                }
            }
            if pat.is_none() && min_l.is_none() && max_l.is_none() {
                return Ok(Some(ctx.json_str()?));
            }
            let dfa = compile_constrained_json_string(pat, min_l, max_l, ctx.lim)?;
            if dfa.start_state() == DEAD_STATE {
                return Ok(None);
            }
            ctx.charge_dfa(dfa.num_states())?;
            Ok(Some(IrExpr::Dfa(dfa)))
        }
        "object" => lower_object_type(ctx, obj),
        "array" => lower_array_type(ctx, obj),
        other => Err(CompileError::InvalidJsonSchema(format!(
            "unknown JSON Schema type '{other}'"
        ))),
    }
}

fn lower_object_type(
    ctx: &mut SchemaCtx<'_>,
    obj: &Map<String, Value>,
) -> Result<Option<IrExpr>, CompileError> {
    let lim_cap = ctx.lim.max_dfa_states as usize;
    let mut req_list: Vec<String> = Vec::new();
    let mut req_seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    if let Some(req_val) = obj.get("required") {
        let arr = req_val
            .as_array()
            .ok_or_else(|| CompileError::InvalidJsonSchema("required must be array".into()))?;
        if arr.len().saturating_mul(3) > lim_cap {
            return Err(CompileError::DfaStateLimitExceeded {
                limit: ctx.lim.max_dfa_states,
            });
        }
        for r in arr {
            let s = r.as_str().ok_or_else(|| {
                CompileError::InvalidJsonSchema("required entry must be string".into())
            })?;
            if req_seen.insert(s.to_string()) {
                req_list.push(s.to_string());
            }
        }
    }

    let additional = match obj.get("additionalProperties") {
        None | Some(Value::Bool(true)) => Some(ctx.json_any()?),
        Some(Value::Bool(false)) => None,
        Some(sub) => lower_schema(ctx, sub)?,
    }
    .map(|add_expr| {
        let r = ctx.alloc_rule("$obj_add_val");
        ctx.rules[r].expr = add_expr;
        IrExpr::RuleRef(r)
    });

    let mut props: Vec<PropSpec> = Vec::new();
    let mut prop_keys: std::collections::HashSet<String> = std::collections::HashSet::new();
    if let Some(pmap) = obj.get("properties") {
        let map = pmap
            .as_object()
            .ok_or_else(|| CompileError::InvalidJsonSchema("properties must be object".into()))?;
        if map.len().saturating_mul(3) > lim_cap {
            return Err(CompileError::DfaStateLimitExceeded {
                limit: ctx.lim.max_dfa_states,
            });
        }
        for (k, sub) in map {
            let is_req = req_seen.contains(k.as_str());
            match lower_schema(ctx, sub)? {
                Some(val_expr) => {
                    prop_keys.insert(k.clone());
                    props.push(PropSpec {
                        key: k.clone(),
                        val: val_expr,
                        required: is_req,
                    });
                }
                None if is_req => return Ok(None),
                None => {}
            }
        }
    }
    for rk in req_list {
        if !prop_keys.contains(&rk) {
            let Some(add_ref) = additional.clone() else {
                return Ok(None);
            };
            props.push(PropSpec {
                key: rk,
                val: add_ref,
                required: true,
            });
        }
    }
    Ok(Some(build_object_expr(ctx, props, additional)?))
}

fn lower_array_type(
    ctx: &mut SchemaCtx<'_>,
    obj: &Map<String, Value>,
) -> Result<Option<IrExpr>, CompileError> {
    let min_items = read_opt_u32(obj, "minItems")?.unwrap_or(0);
    let max_items = read_opt_u32(obj, "maxItems")?;
    let mut prefix = Vec::new();
    if let Some(p_val) = obj.get("prefixItems") {
        let arr = p_val
            .as_array()
            .ok_or_else(|| CompileError::InvalidJsonSchema("prefixItems must be array".into()))?;
        if arr.len() > ctx.lim.max_dfa_states as usize {
            return Err(CompileError::DfaStateLimitExceeded {
                limit: ctx.lim.max_dfa_states,
            });
        }
        ctx.charge_ir(arr.len())?;
        for (idx, sub) in arr.iter().enumerate() {
            match lower_schema(ctx, sub)? {
                Some(e) => prefix.push(e),
                None if (idx as u32) < min_items => return Ok(None),
                None => {
                    return Ok(Some(build_array_expr(
                        ctx,
                        prefix,
                        None,
                        min_items,
                        Some(idx as u32),
                    )?))
                }
            }
        }
    }
    let tail = match obj.get("items") {
        None | Some(Value::Bool(true)) => Some(ctx.json_any()?),
        Some(Value::Bool(false)) => None,
        Some(sub) => lower_schema(ctx, sub)?,
    };
    Ok(Some(build_array_expr(
        ctx, prefix, tail, min_items, max_items,
    )?))
}

fn lower_const_value(ctx: &mut SchemaCtx<'_>, v: &Value) -> Result<IrExpr, CompileError> {
    if ctx.depth >= MAX_SCHEMA_DEPTH || ctx.depth >= ctx.lim.max_stack_depth as usize {
        return Err(CompileError::StackDepthLimitExceeded {
            limit: ctx.lim.max_stack_depth,
        });
    }
    ctx.charge_ir(1)?;
    Ok(match v {
        Value::Null => IrExpr::Bytes(b"null".to_vec()),
        Value::Bool(true) => IrExpr::Bytes(b"true".to_vec()),
        Value::Bool(false) => IrExpr::Bytes(b"false".to_vec()),
        Value::Number(n) => IrExpr::Bytes(n.to_string().into_bytes()),
        Value::String(s) => {
            let dfa = compile_exact_json_key_dfa(s, ctx.lim)?;
            ctx.charge_dfa(dfa.num_states())?;
            IrExpr::Dfa(dfa)
        }
        Value::Array(arr) => {
            if arr.len() > ctx.lim.max_dfa_states as usize {
                return Err(CompileError::DfaStateLimitExceeded {
                    limit: ctx.lim.max_dfa_states,
                });
            }
            ctx.depth += 1;
            let items_res: Result<Vec<IrExpr>, CompileError> =
                arr.iter().map(|el| lower_const_value(ctx, el)).collect();
            ctx.depth -= 1;
            let items = items_res?;
            let n = items.len() as u32;
            build_array_expr(ctx, items, None, n, Some(n))?
        }
        Value::Object(map) => {
            ctx.depth += 1;
            let props_res: Result<Vec<PropSpec>, CompileError> = map
                .iter()
                .map(|(k, val)| {
                    Ok(PropSpec {
                        key: k.clone(),
                        val: lower_const_value(ctx, val)?,
                        required: true,
                    })
                })
                .collect();
            ctx.depth -= 1;
            build_object_expr(ctx, props_res?, None)?
        }
    })
}

fn read_opt_u32(obj: &Map<String, Value>, key: &str) -> Result<Option<u32>, CompileError> {
    let Some(v) = obj.get(key) else {
        return Ok(None);
    };
    let n = v.as_u64().ok_or_else(|| {
        CompileError::InvalidJsonSchema(format!("'{key}' must be non-negative integer"))
    })?;
    u32::try_from(n)
        .map(Some)
        .map_err(|_| CompileError::DfaStateLimitExceeded { limit: u32::MAX })
}
