//! JSON Schema Draft 2020-12 compiler (`$defs`/`$ref`, value-canonical `oneOf`/`anyOf`,
//! numeric bounds & `multipleOf`, bounded `pattern`/`minLength`/`maxLength`, `properties`, `required`, `minItems`).

use crate::dfa::{ByteDfa, DEAD_STATE};
use crate::diagnostics::SchemaLoweringStats;
use crate::errors::CompileError;
use crate::ir::{GrammarIr, IrExpr};
use crate::json_dfa::{compile_constrained_json_string, compile_exact_json_key_dfa};
use crate::json_numeric::{
    compile_constrained_json_number, has_numeric_keywords, DecimalBound, NumericConstraints,
};
use crate::json_object::{build_array_expr, build_object_expr, PropSpec};
use crate::json_primitives::{resolve_json_pointer, RefState, SchemaCtx};
use crate::json_union::{lower_any_of, lower_one_of};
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
    compile_json_schema_with_stats(schema, vocab, lim).map(|(g, _)| g)
}

pub fn compile_json_schema_with_stats(
    schema: &str,
    vocab: &VocabIndex,
    lim: CompileLimits,
) -> Result<(CompiledGrammar, SchemaLoweringStats), CompileError> {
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

    let stats = ctx.stats;
    let ir = GrammarIr {
        rules: ctx.rules,
        root: top_rule,
    };
    let sha: [u8; 32] = Sha256::digest(schema.as_bytes()).into();
    let grammar = CompiledGrammar::from_ir(&ir, sha, vocab, lim)?;
    Ok((grammar, stats))
}

const MAX_SCHEMA_DEPTH: usize = 128;

/// Bitmask over JSON Schema Draft 2020-12 primitive types (`"number"` sets both `NUMBER | INTEGER`
/// so bitwise intersection obeys `integer ∩ number = integer`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TypeMask(u8);

impl TypeMask {
    pub const NULL: Self = Self(1 << 0);
    pub const BOOLEAN: Self = Self(1 << 1);
    pub const INTEGER: Self = Self(1 << 2);
    pub const NUMBER: Self = Self((1 << 3) | (1 << 2));
    pub const STRING: Self = Self(1 << 4);
    pub const ARRAY: Self = Self(1 << 5);
    pub const OBJECT: Self = Self(1 << 6);
    pub const ALL: Self = Self(0x7F);

    pub fn from_type_name(name: &str) -> Result<Self, CompileError> {
        match name {
            "null" => Ok(Self::NULL),
            "boolean" => Ok(Self::BOOLEAN),
            "integer" => Ok(Self::INTEGER),
            "number" => Ok(Self::NUMBER),
            "string" => Ok(Self::STRING),
            "array" => Ok(Self::ARRAY),
            "object" => Ok(Self::OBJECT),
            other => Err(CompileError::InvalidJsonSchema(format!(
                "unknown JSON Schema type '{other}'"
            ))),
        }
    }

    pub fn parse_opt(obj: &Map<String, Value>) -> Result<Option<Self>, CompileError> {
        let Some(t) = obj.get("type") else {
            return Ok(None);
        };
        match t {
            Value::String(s) => Ok(Some(Self::from_type_name(s)?)),
            Value::Array(arr) => {
                let mut bits = 0u8;
                for v in arr {
                    let s = v.as_str().ok_or_else(|| {
                        CompileError::InvalidJsonSchema("type array item must be string".into())
                    })?;
                    bits |= Self::from_type_name(s)?.0;
                }
                Ok(Some(Self(bits)))
            }
            _ => Err(CompileError::InvalidJsonSchema(
                "invalid 'type' keyword".into(),
            )),
        }
    }

    #[inline]
    pub fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub fn has_null(self) -> bool {
        (self.0 & Self::NULL.0) != 0
    }

    #[inline]
    pub fn has_boolean(self) -> bool {
        (self.0 & Self::BOOLEAN.0) != 0
    }

    #[inline]
    pub fn allows_all_numbers(self) -> bool {
        (self.0 & (1 << 3)) != 0
    }

    #[inline]
    pub fn allows_only_integers(self) -> bool {
        !self.allows_all_numbers() && (self.0 & Self::INTEGER.0) != 0
    }

    #[inline]
    pub fn has_string(self) -> bool {
        (self.0 & Self::STRING.0) != 0
    }

    #[inline]
    pub fn has_array(self) -> bool {
        (self.0 & Self::ARRAY.0) != 0
    }

    #[inline]
    pub fn has_object(self) -> bool {
        (self.0 & Self::OBJECT.0) != 0
    }

    pub fn matches_value(self, v: &Value) -> Result<bool, CompileError> {
        Ok(match v {
            Value::Null => self.has_null(),
            Value::Bool(_) => self.has_boolean(),
            Value::Number(n) => {
                if self.allows_all_numbers() {
                    true
                } else if self.allows_only_integers() {
                    DecimalBound::from_json_number(n)?.is_integer()
                } else {
                    false
                }
            }
            Value::String(_) => self.has_string(),
            Value::Array(_) => self.has_array(),
            Value::Object(_) => self.has_object(),
        })
    }

    fn to_type_names(self) -> Vec<&'static str> {
        if self == Self::ALL {
            return vec!["any"];
        }
        let mut out = Vec::new();
        if self.has_null() {
            out.push("null");
        }
        if self.has_boolean() {
            out.push("boolean");
        }
        if self.allows_all_numbers() {
            out.push("number");
        } else if self.allows_only_integers() {
            out.push("integer");
        }
        if self.has_string() {
            out.push("string");
        }
        if self.has_array() {
            out.push("array");
        }
        if self.has_object() {
            out.push("object");
        }
        out
    }
}

pub(crate) fn has_string_keywords(obj: &Map<String, Value>) -> bool {
    obj.contains_key("pattern") || obj.contains_key("minLength") || obj.contains_key("maxLength")
}

pub(crate) fn has_array_keywords(obj: &Map<String, Value>) -> bool {
    obj.contains_key("items")
        || obj.contains_key("prefixItems")
        || obj.contains_key("minItems")
        || obj.contains_key("maxItems")
}

pub(crate) fn has_object_keywords(obj: &Map<String, Value>) -> bool {
    obj.contains_key("properties")
        || obj.contains_key("required")
        || obj.contains_key("additionalProperties")
}

pub(crate) fn lower_schema(
    ctx: &mut SchemaCtx<'_>,
    val: &Value,
) -> Result<Option<IrExpr>, CompileError> {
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
        Value::Object(obj) => lower_schema_obj(ctx, obj, None),
        _ => Err(CompileError::InvalidJsonSchema(
            "schema must be boolean or JSON object".into(),
        )),
    };
    ctx.depth -= 1;
    res
}

/// Lower `val` intersected with an outer sibling `type` mask (used when `type` appears alongside
/// `anyOf` or `oneOf`). Fails closed on `$ref` branches and narrows `true` to `{"type": mask}`.
pub(crate) fn lower_schema_with_type_mask(
    ctx: &mut SchemaCtx<'_>,
    val: &Value,
    mask: TypeMask,
) -> Result<Option<IrExpr>, CompileError> {
    if mask.is_empty() {
        return Ok(None);
    }
    if ctx.depth >= MAX_SCHEMA_DEPTH || ctx.depth >= ctx.lim.max_stack_depth as usize {
        return Err(CompileError::StackDepthLimitExceeded {
            limit: ctx.lim.max_stack_depth,
        });
    }
    ctx.charge_ir(1)?;
    ctx.depth += 1;
    let res = match val {
        Value::Bool(false) => Ok(None),
        Value::Bool(true) => {
            let empty = Map::new();
            lower_typed_mask(ctx, &empty, mask)
        }
        Value::Object(obj) => lower_schema_obj(ctx, obj, Some(mask)),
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
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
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

pub(crate) fn validate_object_keywords(obj: &Map<String, Value>) -> Result<(), CompileError> {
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
    if obj.contains_key("anyOf") && obj.contains_key("oneOf") {
        return Err(CompileError::InvalidJsonSchema(
            "simultaneous 'anyOf' and 'oneOf' on the same schema object is not supported".into(),
        ));
    }
    if obj.contains_key("anyOf") || obj.contains_key("oneOf") {
        for k in obj.keys() {
            if k != "anyOf"
                && k != "oneOf"
                && k != "type"
                && !METADATA_KEYWORDS.contains(&k.as_str())
            {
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
    outer_types: Option<TypeMask>,
) -> Result<Option<IrExpr>, CompileError> {
    validate_object_keywords(obj)?;
    if let Some(ref_val) = obj.get("$ref") {
        if outer_types.is_some() {
            return Err(CompileError::InvalidJsonSchema(
                "sibling 'type' alongside 'anyOf'/'oneOf' with '$ref' branch is not supported"
                    .into(),
            ));
        }
        let ref_str = ref_val
            .as_str()
            .ok_or_else(|| CompileError::InvalidJsonSchema("'$ref' must be a string".into()))?;
        ctx.stats.ref_count += 1;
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

    if let Some(any_of) = obj.get("anyOf") {
        let arr = any_of
            .as_array()
            .ok_or_else(|| CompileError::InvalidJsonSchema("anyOf must be an array".into()))?;
        let combined = combine_type_masks(outer_types, TypeMask::parse_opt(obj)?);
        if combined.is_some_and(TypeMask::is_empty) {
            return Ok(None);
        }
        return lower_any_of(ctx, arr, combined);
    }

    if let Some(one_of) = obj.get("oneOf") {
        let arr = one_of
            .as_array()
            .ok_or_else(|| CompileError::InvalidJsonSchema("oneOf must be an array".into()))?;
        let combined = combine_type_masks(outer_types, TypeMask::parse_opt(obj)?);
        if combined.is_some_and(TypeMask::is_empty) {
            return Ok(None);
        }
        return lower_one_of(ctx, arr, combined);
    }

    if obj.contains_key("const") || obj.contains_key("enum") {
        let candidates = filter_const_enum_candidates(ctx, obj, outer_types)?;
        if candidates.is_empty() {
            return Ok(None);
        }
        let mut branches = Vec::with_capacity(candidates.len());
        for item in &candidates {
            branches.push(lower_const_value(ctx, item)?);
        }
        return Ok(Some(if branches.len() == 1 {
            branches.pop().unwrap()
        } else {
            IrExpr::Alt(branches)
        }));
    }

    let mask = if let Some(outer) = outer_types {
        match TypeMask::parse_opt(obj)? {
            Some(inner) => outer.intersect(inner),
            None => outer,
        }
    } else {
        extract_types_mask(obj)?
    };
    lower_typed_mask(ctx, obj, mask)
}

fn combine_type_masks(a: Option<TypeMask>, b: Option<TypeMask>) -> Option<TypeMask> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.intersect(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

fn lower_typed_mask(
    ctx: &mut SchemaCtx<'_>,
    obj: &Map<String, Value>,
    mask: TypeMask,
) -> Result<Option<IrExpr>, CompileError> {
    if mask.is_empty() {
        return Ok(None);
    }
    let mut alts = Vec::new();
    for ty in mask.to_type_names() {
        if let Some(e) = lower_typed(ctx, obj, ty)? {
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

/// Keyword-based type inference for plain schemas and `anyOf` (NEVER used inside `oneOf`).
fn extract_types_mask(obj: &Map<String, Value>) -> Result<TypeMask, CompileError> {
    if let Some(mask) = TypeMask::parse_opt(obj)? {
        return Ok(mask);
    }
    if has_object_keywords(obj) {
        return Ok(TypeMask::OBJECT);
    }
    if has_array_keywords(obj) {
        return Ok(TypeMask::ARRAY);
    }
    if has_string_keywords(obj) {
        return Ok(TypeMask::STRING);
    }
    if has_numeric_keywords(obj) {
        return Ok(TypeMask::NUMBER);
    }
    Ok(TypeMask::ALL)
}

pub(crate) fn json_value_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(na), Value::Number(nb)) => {
            match (
                DecimalBound::from_json_number(na),
                DecimalBound::from_json_number(nb),
            ) {
                (Ok(da), Ok(db)) => da == db,
                _ => false,
            }
        }
        (Value::Array(aa), Value::Array(ab)) => {
            aa.len() == ab.len() && aa.iter().zip(ab).all(|(x, y)| json_value_equal(x, y))
        }
        (Value::Object(oa), Value::Object(ob)) => {
            oa.len() == ob.len()
                && oa
                    .iter()
                    .all(|(k, va)| ob.get(k).is_some_and(|vb| json_value_equal(va, vb)))
        }
        _ => a == b,
    }
}

/// Filter `const`/`enum` literals against all sibling validation keywords on `obj` and any
/// outer sibling `type` mask. Validates keyword syntax eagerly so malformed siblings fail closed.
pub(crate) fn filter_const_enum_candidates(
    ctx: &mut SchemaCtx<'_>,
    obj: &Map<String, Value>,
    outer_types: Option<TypeMask>,
) -> Result<Vec<Value>, CompileError> {
    let inner_types = TypeMask::parse_opt(obj)?;
    let eff_types = combine_type_masks(outer_types, inner_types);
    let nc = NumericConstraints::parse_from_obj(obj)?;
    let min_l = read_opt_u32(obj, "minLength")?;
    let max_l = read_opt_u32(obj, "maxLength")?;
    let pat_str = read_opt_pattern(obj)?;
    let pat_dfa = match pat_str {
        Some(p) => Some(ByteDfa::compile_json_pattern(p, ctx.lim)?),
        None => None,
    };
    let min_items = read_opt_u32(obj, "minItems")?;
    let max_items = read_opt_u32(obj, "maxItems")?;
    if let Some(pi) = obj.get("prefixItems") {
        if !pi.is_array() {
            return Err(CompileError::InvalidJsonSchema(
                "prefixItems must be array".into(),
            ));
        }
    }
    if let Some(req) = obj.get("required") {
        let arr = req
            .as_array()
            .ok_or_else(|| CompileError::InvalidJsonSchema("required must be array".into()))?;
        for r in arr {
            if !r.is_string() {
                return Err(CompileError::InvalidJsonSchema(
                    "required entry must be string".into(),
                ));
            }
        }
    }
    if let Some(pm) = obj.get("properties") {
        if !pm.is_object() {
            return Err(CompileError::InvalidJsonSchema(
                "properties must be object".into(),
            ));
        }
    }

    let raw_candidates: Vec<Value> = match (obj.get("const"), obj.get("enum")) {
        (Some(cv), Some(ev)) => {
            let arr = ev
                .as_array()
                .ok_or_else(|| CompileError::InvalidJsonSchema("enum must be an array".into()))?;
            if arr.len() > ctx.lim.max_dfa_states as usize {
                return Err(CompileError::DfaStateLimitExceeded {
                    limit: ctx.lim.max_dfa_states,
                });
            }
            ctx.charge_ir(arr.len().max(1))?;
            if arr.iter().any(|e| json_value_equal(cv, e)) {
                vec![cv.clone()]
            } else {
                Vec::new()
            }
        }
        (Some(cv), None) => vec![cv.clone()],
        (None, Some(ev)) => {
            let arr = ev
                .as_array()
                .ok_or_else(|| CompileError::InvalidJsonSchema("enum must be an array".into()))?;
            if arr.len() > ctx.lim.max_dfa_states as usize {
                return Err(CompileError::DfaStateLimitExceeded {
                    limit: ctx.lim.max_dfa_states,
                });
            }
            ctx.charge_ir(arr.len())?;
            arr.clone()
        }
        (None, None) => Vec::new(),
    };

    let mut out: Vec<Value> = Vec::new();
    let mut seen_buckets: std::collections::HashMap<u64, Vec<usize>> =
        std::collections::HashMap::new();
    let mut pat_cache: std::collections::HashMap<String, ByteDfa> =
        std::collections::HashMap::new();
    let mut memo: std::collections::HashMap<(usize, usize), bool> =
        std::collections::HashMap::new();

    for cand in &raw_candidates {
        memo.clear();
        if !literal_matches_siblings(
            ctx,
            obj,
            cand,
            eff_types,
            &nc,
            min_l,
            max_l,
            pat_dfa.as_ref(),
            min_items,
            max_items,
            0,
            &mut memo,
            &mut pat_cache,
        )? {
            continue;
        }
        let h = json_value_hash(cand);
        let bucket = seen_buckets.entry(h).or_default();
        if !bucket.iter().any(|&idx| json_value_equal(&out[idx], cand)) {
            bucket.push(out.len());
            out.push(cand.clone());
        }
    }
    Ok(out)
}

fn json_value_hash(v: &Value) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    fn hash_into<H: std::hash::Hasher>(v: &Value, h: &mut H) {
        match v {
            Value::Null => 0u8.hash(h),
            Value::Bool(b) => {
                1u8.hash(h);
                b.hash(h);
            }
            Value::Number(n) => {
                2u8.hash(h);
                if let Ok(db) = DecimalBound::from_json_number(n) {
                    db.mantissa.hash(h);
                    db.exp10.hash(h);
                } else {
                    n.to_string().hash(h);
                }
            }
            Value::String(s) => {
                3u8.hash(h);
                s.hash(h);
            }
            Value::Array(arr) => {
                4u8.hash(h);
                arr.len().hash(h);
                for el in arr {
                    hash_into(el, h);
                }
            }
            Value::Object(map) => {
                5u8.hash(h);
                map.len().hash(h);
                let mut acc = 0u64;
                for (k, val) in map {
                    let mut eh = std::collections::hash_map::DefaultHasher::new();
                    k.hash(&mut eh);
                    hash_into(val, &mut eh);
                    acc ^= eh.finish().rotate_left(13);
                }
                acc.hash(h);
            }
        }
    }
    hash_into(v, &mut h);
    h.finish()
}

#[allow(clippy::too_many_arguments)]
fn literal_matches_siblings(
    ctx: &mut SchemaCtx<'_>,
    obj: &Map<String, Value>,
    val: &Value,
    eff_types: Option<TypeMask>,
    nc: &NumericConstraints,
    min_l: Option<u32>,
    max_l: Option<u32>,
    pat_dfa: Option<&ByteDfa>,
    min_items: Option<u32>,
    max_items: Option<u32>,
    depth: usize,
    memo: &mut std::collections::HashMap<(usize, usize), bool>,
    pat_cache: &mut std::collections::HashMap<String, ByteDfa>,
) -> Result<bool, CompileError> {
    ctx.charge_ir(1)?;
    if let Some(mask) = eff_types {
        if !mask.matches_value(val)? {
            return Ok(false);
        }
    }
    match val {
        Value::Number(n) => {
            if nc.has_any() {
                let db = DecimalBound::from_json_number(n)?;
                if !nc.matches_number(&db) {
                    return Ok(false);
                }
            }
        }
        Value::String(s) => {
            let len = s.chars().count();
            if let Some(mn) = min_l {
                if len < mn as usize {
                    return Ok(false);
                }
            }
            if let Some(mx) = max_l {
                if len > mx as usize {
                    return Ok(false);
                }
            }
            if let Some(dfa) = pat_dfa {
                let matched = dfa
                    .advance_bytes(dfa.start_state(), s.as_bytes())
                    .is_some_and(|st| dfa.is_accepting(st));
                if !matched {
                    return Ok(false);
                }
            }
        }
        Value::Array(arr) => {
            if let Some(mn) = min_items {
                if arr.len() < mn as usize {
                    return Ok(false);
                }
            }
            if let Some(mx) = max_items {
                if arr.len() > mx as usize {
                    return Ok(false);
                }
            }
            let pref_len = if let Some(pi) = obj.get("prefixItems").and_then(Value::as_array) {
                for (item, sub) in arr.iter().zip(pi.iter()) {
                    if !validate_literal_against_schema(ctx, sub, item, depth + 1, memo, pat_cache)?
                    {
                        return Ok(false);
                    }
                }
                pi.len()
            } else {
                0
            };
            if let Some(items_sub) = obj.get("items") {
                for item in arr.iter().skip(pref_len) {
                    if !validate_literal_against_schema(
                        ctx,
                        items_sub,
                        item,
                        depth + 1,
                        memo,
                        pat_cache,
                    )? {
                        return Ok(false);
                    }
                }
            }
        }
        Value::Object(map) => {
            if let Some(req) = obj.get("required").and_then(Value::as_array) {
                for r in req {
                    if let Some(k) = r.as_str() {
                        if !map.contains_key(k) {
                            return Ok(false);
                        }
                    }
                }
            }
            let props = obj.get("properties").and_then(Value::as_object);
            for (k, v) in map {
                if let Some(sub) = props.and_then(|p| p.get(k)) {
                    if !validate_literal_against_schema(ctx, sub, v, depth + 1, memo, pat_cache)? {
                        return Ok(false);
                    }
                } else if let Some(add_sub) = obj.get("additionalProperties") {
                    if !validate_literal_against_schema(
                        ctx,
                        add_sub,
                        v,
                        depth + 1,
                        memo,
                        pat_cache,
                    )? {
                        return Ok(false);
                    }
                }
            }
        }
        Value::Null | Value::Bool(_) => {}
    }
    Ok(true)
}

fn validate_literal_against_schema(
    ctx: &mut SchemaCtx<'_>,
    schema: &Value,
    val: &Value,
    depth: usize,
    memo: &mut std::collections::HashMap<(usize, usize), bool>,
    pat_cache: &mut std::collections::HashMap<String, ByteDfa>,
) -> Result<bool, CompileError> {
    if depth >= MAX_SCHEMA_DEPTH || depth >= ctx.lim.max_stack_depth as usize {
        return Err(CompileError::StackDepthLimitExceeded {
            limit: ctx.lim.max_stack_depth,
        });
    }
    ctx.charge_ir(1)?;
    let key = (
        schema as *const Value as usize,
        val as *const Value as usize,
    );
    if let Some(&cached) = memo.get(&key) {
        return Ok(cached);
    }
    let res = match schema {
        Value::Bool(b) => Ok(*b),
        Value::Object(obj) => {
            validate_object_keywords(obj)?;
            if let Some(ref_val) = obj.get("$ref") {
                let ref_str = ref_val.as_str().ok_or_else(|| {
                    CompileError::InvalidJsonSchema("'$ref' must be a string".into())
                })?;
                let target = resolve_json_pointer(ctx.root_doc, ref_str)?;
                validate_literal_against_schema(ctx, target, val, depth + 1, memo, pat_cache)
            } else {
                validate_literal_against_obj(ctx, obj, val, depth, memo, pat_cache)
            }
        }
        _ => Err(CompileError::InvalidJsonSchema(
            "schema must be boolean or JSON object".into(),
        )),
    }?;
    memo.insert(key, res);
    Ok(res)
}

fn validate_literal_against_obj(
    ctx: &mut SchemaCtx<'_>,
    obj: &Map<String, Value>,
    val: &Value,
    depth: usize,
    memo: &mut std::collections::HashMap<(usize, usize), bool>,
    pat_cache: &mut std::collections::HashMap<String, ByteDfa>,
) -> Result<bool, CompileError> {
    let eff_types = TypeMask::parse_opt(obj)?;
    if let Some(mask) = eff_types {
        if !mask.matches_value(val)? {
            return Ok(false);
        }
    }
    if let Some(cv) = obj.get("const") {
        if !json_value_equal(val, cv) {
            return Ok(false);
        }
    }
    if let Some(ev) = obj.get("enum") {
        let arr = ev
            .as_array()
            .ok_or_else(|| CompileError::InvalidJsonSchema("enum must be an array".into()))?;
        if !arr.iter().any(|c| json_value_equal(val, c)) {
            return Ok(false);
        }
    }
    if let Some(ao) = obj.get("anyOf") {
        let arr = ao
            .as_array()
            .ok_or_else(|| CompileError::InvalidJsonSchema("anyOf must be an array".into()))?;
        let mut any = false;
        for sub in arr {
            if validate_literal_against_schema(ctx, sub, val, depth + 1, memo, pat_cache)? {
                any = true;
                break;
            }
        }
        if !any {
            return Ok(false);
        }
    }
    if let Some(oo) = obj.get("oneOf") {
        let arr = oo
            .as_array()
            .ok_or_else(|| CompileError::InvalidJsonSchema("oneOf must be an array".into()))?;
        let mut hits = 0usize;
        for sub in arr {
            if validate_literal_against_schema(ctx, sub, val, depth + 1, memo, pat_cache)? {
                hits += 1;
                if hits > 1 {
                    return Ok(false);
                }
            }
        }
        if hits != 1 {
            return Ok(false);
        }
    }
    let nc = NumericConstraints::parse_from_obj(obj)?;
    let min_l = read_opt_u32(obj, "minLength")?;
    let max_l = read_opt_u32(obj, "maxLength")?;
    let pat_dfa = match read_opt_pattern(obj)? {
        Some(p) => {
            if !pat_cache.contains_key(p) {
                let compiled = ByteDfa::compile_json_pattern(p, ctx.lim)?;
                ctx.charge_dfa(compiled.num_states())?;
                pat_cache.insert(p.to_string(), compiled);
            }
            pat_cache.get(p).cloned()
        }
        None => None,
    };
    let min_items = read_opt_u32(obj, "minItems")?;
    let max_items = read_opt_u32(obj, "maxItems")?;
    literal_matches_siblings(
        ctx,
        obj,
        val,
        eff_types,
        &nc,
        min_l,
        max_l,
        pat_dfa.as_ref(),
        min_items,
        max_items,
        depth,
        memo,
        pat_cache,
    )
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
        "integer" => {
            let nc = NumericConstraints::parse_from_obj(obj)?;
            if !nc.has_any() {
                return Ok(Some(ctx.json_int()));
            }
            ctx.stats.numeric_constrained_fields += 1;
            let dfa = compile_constrained_json_number(true, &nc, false, ctx.lim)?;
            if dfa.start_state() == DEAD_STATE {
                return Ok(None);
            }
            ctx.charge_dfa(dfa.num_states())?;
            Ok(Some(IrExpr::Dfa(dfa)))
        }
        "number" => {
            let nc = NumericConstraints::parse_from_obj(obj)?;
            if !nc.has_any() {
                return Ok(Some(ctx.json_num()));
            }
            ctx.stats.numeric_constrained_fields += 1;
            let dfa = compile_constrained_json_number(false, &nc, false, ctx.lim)?;
            if dfa.start_state() == DEAD_STATE {
                return Ok(None);
            }
            ctx.charge_dfa(dfa.num_states())?;
            Ok(Some(IrExpr::Dfa(dfa)))
        }
        "string" => {
            let pat = read_opt_pattern(obj)?;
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
            ctx.stats.string_constrained_fields += 1;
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

pub(crate) fn lower_object_type(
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
    if props.len() <= 10 {
        ctx.stats.subset_objects += 1;
    } else {
        ctx.stats.ordered_objects += 1;
    }
    Ok(Some(build_object_expr(ctx, props, additional)?))
}

pub(crate) fn lower_array_type(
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

pub(crate) fn lower_const_value(
    ctx: &mut SchemaCtx<'_>,
    v: &Value,
) -> Result<IrExpr, CompileError> {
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

pub(crate) fn read_opt_pattern(obj: &Map<String, Value>) -> Result<Option<&str>, CompileError> {
    match obj.get("pattern") {
        Some(v) => Ok(Some(v.as_str().ok_or_else(|| {
            CompileError::InvalidJsonSchema("pattern must be string".into())
        })?)),
        None => Ok(None),
    }
}

pub(crate) fn read_opt_u32(
    obj: &Map<String, Value>,
    key: &str,
) -> Result<Option<u32>, CompileError> {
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
