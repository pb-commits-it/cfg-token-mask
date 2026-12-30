//! Value-canonical JSON Schema Draft 2020-12 `anyOf` and `oneOf` lowering.
//!
//! Enforces value-level exclusivity across the 6 pairwise-disjoint JSON value partitions
//! (`Null`, `Boolean`, `Number` unifying `integer`+`number`, `String`, `Array`, `Object`),
//! decoded-UTF-8 string XOR wrapped once, `L_canon_num`-normalized numeric XOR,
//! full untyped-branch domain modeling, and value-canonical tagged-union object disjointness.

use crate::dfa::ByteDfa;
use crate::diagnostics::UnionDisambiguationKind;
use crate::errors::CompileError;
use crate::ir::IrExpr;
use crate::json_dfa::{
    compile_decoded_json_string_dfa, compile_exact_json_key_dfa, wrap_decoded_as_json_string,
};
use crate::json_numeric::{
    compile_constrained_json_number, has_numeric_keywords, DecimalBound, NumericConstraints,
    MAX_DOMAIN_INT, MAX_DOMAIN_SCALED12, MAX_FRAC_DIGITS, MIN_DOMAIN_INT, MIN_DOMAIN_SCALED12,
};
use crate::json_primitives::{resolve_json_pointer, SchemaCtx};
use crate::json_schema::{
    filter_const_enum_candidates, has_array_keywords, has_object_keywords, has_string_keywords,
    json_value_equal, lower_array_type, lower_const_value, lower_object_type, lower_schema,
    lower_schema_with_type_mask, read_opt_pattern, read_opt_u32, validate_object_keywords,
    TypeMask,
};
use serde_json::{Map, Value};
use std::collections::HashSet;

/// Lower `anyOf` (optionally intersected with an outer sibling `type` mask).
pub(crate) fn lower_any_of(
    ctx: &mut SchemaCtx<'_>,
    arr: &[Value],
    outer_types: Option<TypeMask>,
) -> Result<Option<IrExpr>, CompileError> {
    if arr.len() > ctx.lim.max_dfa_states as usize {
        return Err(CompileError::DfaStateLimitExceeded {
            limit: ctx.lim.max_dfa_states,
        });
    }
    ctx.charge_ir(arr.len())?;
    ctx.stats.any_of_count += 1;
    let mut branches = Vec::new();
    for sub in arr {
        let lowered = match outer_types {
            Some(mask) => lower_schema_with_type_mask(ctx, sub, mask)?,
            None => lower_schema(ctx, sub)?,
        };
        if let Some(e) = lowered {
            branches.push(e);
        }
    }
    if branches.is_empty() {
        return Ok(None);
    }
    Ok(Some(if branches.len() == 1 {
        branches.pop().unwrap()
    } else {
        IrExpr::Alt(branches)
    }))
}

enum NumBranch {
    /// Canonical `ByteDfa` over `L_canon_num`, plus optional unconstrained-int/num hint
    /// used only when this is the sole branch in the `Number` partition.
    Dfa {
        canonical: ByteDfa,
        full_single: SingleNumKind,
    },
}

enum SingleNumKind {
    UnconstrainedInt,
    UnconstrainedNum,
    Constrained(ByteDfa),
    Literal(Vec<Value>),
}

enum StrBranch {
    Dfa {
        decoded: ByteDfa,
        full_single: SingleStrKind,
    },
}

enum SingleStrKind {
    Unconstrained,
    Constrained,
    Literal(Vec<String>),
}

enum ArrayBranch<'a> {
    Any,
    Schema(&'a Map<String, Value>),
    Ref(&'a str),
    Literals(Vec<Value>),
}

enum ObjectBranch<'a> {
    Any,
    Schema(&'a Map<String, Value>),
    Ref(&'a str),
    Literals(Vec<Value>),
}

struct OneOfPartitions<'a> {
    null_count: usize,
    false_count: usize,
    true_count: usize,
    number_branches: Vec<NumBranch>,
    number_out_of_domain_branches: usize,
    string_branches: Vec<StrBranch>,
    array_branches: Vec<ArrayBranch<'a>>,
    object_branches: Vec<ObjectBranch<'a>>,
}

impl<'a> OneOfPartitions<'a> {
    fn new() -> Self {
        Self {
            null_count: 0,
            false_count: 0,
            true_count: 0,
            number_branches: Vec::new(),
            number_out_of_domain_branches: 0,
            string_branches: Vec::new(),
            array_branches: Vec::new(),
            object_branches: Vec::new(),
        }
    }
}

/// Lower `oneOf` with exact value-canonical exclusivity across the 6 JSON value partitions.
pub(crate) fn lower_one_of(
    ctx: &mut SchemaCtx<'_>,
    arr: &[Value],
    outer_types: Option<TypeMask>,
) -> Result<Option<IrExpr>, CompileError> {
    if arr.len() > ctx.lim.max_dfa_states as usize {
        return Err(CompileError::DfaStateLimitExceeded {
            limit: ctx.lim.max_dfa_states,
        });
    }
    ctx.charge_ir(arr.len())?;
    ctx.stats.one_of_count += 1;
    if arr.is_empty() {
        ctx.stats
            .one_of_modes
            .push(UnionDisambiguationKind::SingleOrEmpty);
        return Ok(None);
    }
    if arr.len() == 1 {
        ctx.stats
            .one_of_modes
            .push(UnionDisambiguationKind::SingleOrEmpty);
        return match outer_types {
            Some(mask) => lower_schema_with_type_mask(ctx, &arr[0], mask),
            None => lower_schema(ctx, &arr[0]),
        };
    }

    let mut parts = OneOfPartitions::new();
    for sub in arr {
        collect_one_of_branch(ctx, sub, outer_types, &mut parts)?;
    }

    let mut used_special_mode = false;
    let mut alts: Vec<IrExpr> = Vec::new();

    // 1. Null partition
    if parts.null_count == 1 {
        alts.push(ctx.json_null());
    }

    // 2. Boolean partition
    match (parts.false_count == 1, parts.true_count == 1) {
        (true, true) => alts.push(ctx.json_bool()),
        (true, false) => alts.push(IrExpr::Bytes(b"false".to_vec())),
        (false, true) => alts.push(IrExpr::Bytes(b"true".to_vec())),
        (false, false) => {}
    }

    // 3. Number partition (unifying integer + number over L_canon_num)
    if parts.number_branches.len() == 1 && parts.number_out_of_domain_branches == 0 {
        let NumBranch::Dfa { full_single, .. } = parts.number_branches.pop().unwrap();
        match full_single {
            SingleNumKind::UnconstrainedInt => alts.push(ctx.json_int()),
            SingleNumKind::UnconstrainedNum => alts.push(ctx.json_num()),
            SingleNumKind::Constrained(dfa) => {
                if !dfa.is_empty() {
                    ctx.charge_dfa(dfa.num_states())?;
                    alts.push(IrExpr::Dfa(dfa));
                }
            }
            SingleNumKind::Literal(vals) => {
                for v in vals {
                    alts.push(lower_const_value(ctx, &v)?);
                }
            }
        }
    } else if parts.number_branches.len() >= 2
        || (parts.number_branches.len() == 1 && parts.number_out_of_domain_branches > 0)
    {
        used_special_mode = true;
        ctx.stats
            .one_of_modes
            .push(UnionDisambiguationKind::RegularDfaXor);
        let refs: Vec<&ByteDfa> = parts
            .number_branches
            .iter()
            .map(|NumBranch::Dfa { canonical, .. }| canonical)
            .collect();
        let xor_dfa = ByteDfa::one_of_exact(&refs, ctx.lim)?;
        if !xor_dfa.is_empty() {
            ctx.charge_dfa(xor_dfa.num_states())?;
            alts.push(IrExpr::Dfa(xor_dfa));
        }
    }

    // 4. String partition (decoded UTF-8 XOR wrapped once via wrap_decoded_as_json_string)
    if parts.string_branches.len() == 1 {
        let StrBranch::Dfa {
            decoded,
            full_single,
        } = parts.string_branches.pop().unwrap();
        match full_single {
            SingleStrKind::Unconstrained => alts.push(ctx.json_str()?),
            SingleStrKind::Constrained => {
                let wrapped = wrap_decoded_as_json_string(&decoded, ctx.lim)?;
                if !wrapped.is_empty() {
                    ctx.charge_dfa(wrapped.num_states())?;
                    alts.push(IrExpr::Dfa(wrapped));
                }
            }
            SingleStrKind::Literal(strs) => {
                for s in strs {
                    let kd = compile_exact_json_key_dfa(&s, ctx.lim)?;
                    ctx.charge_dfa(kd.num_states())?;
                    alts.push(IrExpr::Dfa(kd));
                }
            }
        }
    } else if parts.string_branches.len() >= 2 {
        used_special_mode = true;
        ctx.stats
            .one_of_modes
            .push(UnionDisambiguationKind::RegularDfaXor);
        let refs: Vec<&ByteDfa> = parts
            .string_branches
            .iter()
            .map(|StrBranch::Dfa { decoded, .. }| decoded)
            .collect();
        let xor_decoded = ByteDfa::one_of_exact(&refs, ctx.lim)?;
        if !xor_decoded.is_empty() {
            let wrapped = wrap_decoded_as_json_string(&xor_decoded, ctx.lim)?;
            if !wrapped.is_empty() {
                ctx.charge_dfa(wrapped.num_states())?;
                alts.push(IrExpr::Dfa(wrapped));
            }
        }
    }

    // 5. Array partition
    if let Some((arr_expr, arr_mode)) = resolve_array_one_of(ctx, parts.array_branches)? {
        if let Some(m) = arr_mode {
            used_special_mode = true;
            ctx.stats.one_of_modes.push(m);
        }
        alts.push(arr_expr);
    }

    // 6. Object partition (including value-canonical tagged-union & key-incompatibility proofs)
    if let Some((obj_expr, obj_mode)) = resolve_object_one_of(ctx, parts.object_branches)? {
        if let Some(m) = obj_mode {
            used_special_mode = true;
            ctx.stats.one_of_modes.push(m);
        }
        alts.push(obj_expr);
    }

    if !used_special_mode {
        ctx.stats
            .one_of_modes
            .push(UnionDisambiguationKind::DisjointValueTypes);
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

fn collect_one_of_branch<'a>(
    ctx: &mut SchemaCtx<'_>,
    sub: &'a Value,
    outer_types: Option<TypeMask>,
    parts: &mut OneOfPartitions<'a>,
) -> Result<(), CompileError> {
    let allowed = outer_types.unwrap_or(TypeMask::ALL);
    match sub {
        Value::Bool(false) => Ok(()),
        Value::Bool(true) => {
            if allowed.has_null() {
                parts.null_count += 1;
            }
            if allowed.has_boolean() {
                parts.false_count += 1;
                parts.true_count += 1;
            }
            if allowed.allows_all_numbers() {
                let canon = ctx.canonical_num_dfa()?;
                parts.number_branches.push(NumBranch::Dfa {
                    canonical: canon,
                    full_single: SingleNumKind::UnconstrainedNum,
                });
            } else if allowed.allows_only_integers() {
                let canon = ctx.canonical_int_dfa()?;
                parts.number_branches.push(NumBranch::Dfa {
                    canonical: canon,
                    full_single: SingleNumKind::UnconstrainedInt,
                });
            }
            if allowed.has_string() {
                let dec = ctx.decoded_any_str_dfa()?;
                parts.string_branches.push(StrBranch::Dfa {
                    decoded: dec,
                    full_single: SingleStrKind::Unconstrained,
                });
            }
            if allowed.has_array() {
                parts.array_branches.push(ArrayBranch::Any);
            }
            if allowed.has_object() {
                parts.object_branches.push(ObjectBranch::Any);
            }
            Ok(())
        }
        Value::Object(bobj) => {
            validate_object_keywords(bobj)?;

            // `$ref` branch
            if let Some(ref_str) = bobj.get("$ref").and_then(Value::as_str) {
                if outer_types.is_some() {
                    return Err(CompileError::InvalidJsonSchema(
                        "sibling 'type' alongside 'oneOf' with '$ref' branch is not supported"
                            .into(),
                    ));
                }
                return collect_one_of_ref_branch(ctx, ref_str, parts);
            }

            // Nested `anyOf`/`oneOf` inside `oneOf` fails closed unless empty/single
            if bobj.contains_key("anyOf") || bobj.contains_key("oneOf") {
                return Err(CompileError::InvalidJsonSchema(
                    "nested 'anyOf'/'oneOf' inside 'oneOf' is not supported".into(),
                ));
            }

            // `const` / `enum` branch (filtering through all sibling keywords and outer `type`!)
            if bobj.contains_key("const") || bobj.contains_key("enum") {
                let candidates = filter_const_enum_candidates(ctx, bobj, outer_types)?;
                return collect_one_of_literals(ctx, candidates, parts);
            }

            // Standard schema object: NEVER narrow untyped branches using keyword inference!
            // If `type` is absent, EVERY JSON value type is matched (subject to any outer_types).
            let branch_mask = match TypeMask::parse_opt(bobj)? {
                Some(bm) => allowed.intersect(bm),
                None => allowed,
            };
            if branch_mask.is_empty() {
                return Ok(());
            }

            // Validate keyword syntax eagerly even if a partition is not selected.
            let num_constraints = NumericConstraints::parse_from_obj(bobj)?;
            let pat = read_opt_pattern(bobj)?;
            let min_l = read_opt_u32(bobj, "minLength")?;
            let max_l = read_opt_u32(bobj, "maxLength")?;
            let min_items = read_opt_u32(bobj, "minItems")?;
            let max_items = read_opt_u32(bobj, "maxItems")?;

            if branch_mask.has_null() {
                parts.null_count += 1;
            }
            if branch_mask.has_boolean() {
                parts.false_count += 1;
                parts.true_count += 1;
            }

            // Number / Integer partition
            if branch_mask.allows_all_numbers() || branch_mask.allows_only_integers() {
                let is_int = branch_mask.allows_only_integers();
                if !num_constraints.has_any() {
                    if is_int {
                        let canon = ctx.canonical_int_dfa()?;
                        parts.number_branches.push(NumBranch::Dfa {
                            canonical: canon,
                            full_single: SingleNumKind::UnconstrainedInt,
                        });
                    } else {
                        let canon = ctx.canonical_num_dfa()?;
                        parts.number_branches.push(NumBranch::Dfa {
                            canonical: canon,
                            full_single: SingleNumKind::UnconstrainedNum,
                        });
                    }
                } else {
                    ctx.stats.numeric_constrained_fields += 1;
                    let full_dfa =
                        compile_constrained_json_number(is_int, &num_constraints, false, ctx.lim)?;
                    let canon_dfa = if is_int {
                        full_dfa.clone()
                    } else if full_dfa.is_empty() {
                        ByteDfa::empty()
                    } else {
                        let c = ctx.canonical_num_dfa()?;
                        full_dfa.intersect(&c, ctx.lim)?
                    };
                    if !canon_dfa.is_empty() {
                        parts.number_branches.push(NumBranch::Dfa {
                            canonical: canon_dfa,
                            full_single: SingleNumKind::Constrained(full_dfa),
                        });
                    } else {
                        let interval = NumericInterval::from_constraints(&num_constraints);
                        if constraints_may_exceed_domain(is_int, &num_constraints, interval) {
                            parts.number_out_of_domain_branches += 1;
                        }
                    }
                }
            }

            // String partition
            if branch_mask.has_string() {
                if !has_string_keywords(bobj) {
                    let dec = ctx.decoded_any_str_dfa()?;
                    parts.string_branches.push(StrBranch::Dfa {
                        decoded: dec,
                        full_single: SingleStrKind::Unconstrained,
                    });
                } else {
                    ctx.stats.string_constrained_fields += 1;
                    let dec = compile_decoded_json_string_dfa(pat, min_l, max_l, ctx.lim)?;
                    if !dec.is_empty() {
                        parts.string_branches.push(StrBranch::Dfa {
                            decoded: dec,
                            full_single: SingleStrKind::Constrained,
                        });
                    }
                }
            }

            // Array partition
            if branch_mask.has_array() {
                let unsat = matches!((min_items, max_items), (Some(mn), Some(mx)) if mx < mn);
                if !unsat {
                    if has_array_keywords(bobj) {
                        parts.array_branches.push(ArrayBranch::Schema(bobj));
                    } else {
                        parts.array_branches.push(ArrayBranch::Any);
                    }
                }
            }

            // Object partition
            if branch_mask.has_object() {
                if has_object_keywords(bobj) {
                    if !is_obviously_unsatisfiable_object(bobj) {
                        parts.object_branches.push(ObjectBranch::Schema(bobj));
                    }
                } else {
                    parts.object_branches.push(ObjectBranch::Any);
                }
            }

            Ok(())
        }
        _ => Err(CompileError::InvalidJsonSchema(
            "oneOf branch must be boolean or JSON object".into(),
        )),
    }
}

fn collect_one_of_ref_branch<'a>(
    ctx: &mut SchemaCtx<'_>,
    ref_str: &'a str,
    parts: &mut OneOfPartitions<'a>,
) -> Result<(), CompileError> {
    // Follow up to 8 non-cyclic `$ref` hops to inspect explicit `type`.
    let mut cur_ref: &str = ref_str;
    let mut visited: HashSet<String> = HashSet::new();
    let target = loop {
        if !visited.insert(cur_ref.to_string()) || visited.len() > 8 {
            return Err(CompileError::InvalidJsonSchema(format!(
                "cannot prove disjointness of cyclic '$ref' '{ref_str}' inside 'oneOf'"
            )));
        }
        let val = resolve_json_pointer(ctx.root_doc, cur_ref)?;
        if let Some(next_ref) = val
            .as_object()
            .and_then(|m| m.get("$ref"))
            .and_then(Value::as_str)
        {
            cur_ref = next_ref;
        } else {
            break val;
        }
    };
    let Some(tobj) = target.as_object() else {
        return Err(CompileError::InvalidJsonSchema(format!(
            "cannot prove disjointness of '$ref' '{ref_str}' inside 'oneOf'"
        )));
    };
    let Some(tmask) = TypeMask::parse_opt(tobj)? else {
        return Err(CompileError::InvalidJsonSchema(format!(
            "untyped '$ref' '{ref_str}' inside 'oneOf' is not provably disjoint"
        )));
    };
    if tmask == TypeMask::OBJECT {
        parts.object_branches.push(ObjectBranch::Ref(ref_str));
        return Ok(());
    }
    if tmask == TypeMask::ARRAY {
        parts.array_branches.push(ArrayBranch::Ref(ref_str));
        return Ok(());
    }
    Err(CompileError::InvalidJsonSchema(format!(
        "'$ref' '{ref_str}' inside 'oneOf' with non-object/array type is not supported"
    )))
}

fn collect_one_of_literals<'a>(
    ctx: &mut SchemaCtx<'_>,
    candidates: Vec<Value>,
    parts: &mut OneOfPartitions<'a>,
) -> Result<(), CompileError> {
    let mut has_null = false;
    let mut has_false = false;
    let mut has_true = false;
    let mut num_vals: Vec<Value> = Vec::new();
    let mut num_dfas: Vec<ByteDfa> = Vec::new();
    let mut str_vals: Vec<String> = Vec::new();
    let mut str_dfas: Vec<ByteDfa> = Vec::new();
    let mut arr_vals: Vec<Value> = Vec::new();
    let mut obj_vals: Vec<Value> = Vec::new();

    for v in candidates {
        match v {
            Value::Null => has_null = true,
            Value::Bool(false) => has_false = true,
            Value::Bool(true) => has_true = true,
            Value::Number(ref n) => {
                let db = DecimalBound::from_json_number(n)?;
                let canon_str = db.canonical_spelling_in_domain().ok_or_else(|| {
                    CompileError::InvalidJsonSchema(format!(
                        "numeric literal '{n}' in 'oneOf' is outside the 18-int/12-frac domain"
                    ))
                })?;
                num_dfas.push(ByteDfa::from_literal_bytes(canon_str.as_bytes(), ctx.lim)?);
                num_vals.push(v);
            }
            Value::String(s) => {
                str_dfas.push(ByteDfa::from_literal_bytes(s.as_bytes(), ctx.lim)?);
                str_vals.push(s);
            }
            Value::Array(_) => arr_vals.push(v),
            Value::Object(_) => obj_vals.push(v),
        }
    }

    if has_null {
        parts.null_count += 1;
    }
    if has_false {
        parts.false_count += 1;
    }
    if has_true {
        parts.true_count += 1;
    }
    if !num_dfas.is_empty() {
        let refs: Vec<&ByteDfa> = num_dfas.iter().collect();
        let combined = ByteDfa::union_all(&refs, ctx.lim)?;
        parts.number_branches.push(NumBranch::Dfa {
            canonical: combined,
            full_single: SingleNumKind::Literal(num_vals),
        });
    }
    if !str_dfas.is_empty() {
        let refs: Vec<&ByteDfa> = str_dfas.iter().collect();
        let combined = ByteDfa::union_all(&refs, ctx.lim)?;
        parts.string_branches.push(StrBranch::Dfa {
            decoded: combined,
            full_single: SingleStrKind::Literal(str_vals),
        });
    }
    if !arr_vals.is_empty() {
        parts.array_branches.push(ArrayBranch::Literals(arr_vals));
    }
    if !obj_vals.is_empty() {
        parts.object_branches.push(ObjectBranch::Literals(obj_vals));
    }
    Ok(())
}

fn lower_ref_expr(ctx: &mut SchemaCtx<'_>, ref_str: &str) -> Result<Option<IrExpr>, CompileError> {
    let mut m = Map::new();
    m.insert("$ref".to_string(), Value::String(ref_str.to_string()));
    lower_schema(ctx, &Value::Object(m))
}

fn lower_unconstrained_array(ctx: &mut SchemaCtx<'_>) -> Result<Option<IrExpr>, CompileError> {
    let empty = Map::new();
    lower_array_type(ctx, &empty)
}

fn lower_unconstrained_object(ctx: &mut SchemaCtx<'_>) -> Result<Option<IrExpr>, CompileError> {
    let empty = Map::new();
    lower_object_type(ctx, &empty)
}

fn resolve_array_one_of(
    ctx: &mut SchemaCtx<'_>,
    mut branches: Vec<ArrayBranch<'_>>,
) -> Result<Option<(IrExpr, Option<UnionDisambiguationKind>)>, CompileError> {
    if branches.is_empty() {
        return Ok(None);
    }
    if branches.len() == 1 {
        let expr = match branches.pop().unwrap() {
            ArrayBranch::Any => lower_unconstrained_array(ctx)?,
            ArrayBranch::Schema(obj) => lower_array_type(ctx, obj)?,
            ArrayBranch::Ref(r) => lower_ref_expr(ctx, r)?,
            ArrayBranch::Literals(vals) => lower_literal_vec(ctx, vals)?,
        };
        return Ok(expr.map(|e| (e, None)));
    }
    if branches.iter().all(|b| matches!(b, ArrayBranch::Any)) {
        // Every array matches >= 2 unconstrained branches -> exact XOR is empty.
        return Ok(None);
    }
    if branches
        .iter()
        .all(|b| matches!(b, ArrayBranch::Literals(_)))
    {
        let sets: Vec<Vec<Value>> = branches
            .into_iter()
            .map(|b| match b {
                ArrayBranch::Literals(v) => v,
                _ => unreachable!(),
            })
            .collect();
        let survivors = xor_literal_sets(sets);
        return Ok(lower_literal_vec(ctx, survivors)?
            .map(|e| (e, Some(UnionDisambiguationKind::LiteralXor))));
    }
    Err(CompileError::InvalidJsonSchema(
        "overlapping non-regular array branches inside 'oneOf' are not provably disjoint".into(),
    ))
}

fn resolve_object_one_of(
    ctx: &mut SchemaCtx<'_>,
    mut branches: Vec<ObjectBranch<'_>>,
) -> Result<Option<(IrExpr, Option<UnionDisambiguationKind>)>, CompileError> {
    if branches.is_empty() {
        return Ok(None);
    }
    if branches.len() == 1 {
        let expr = match branches.pop().unwrap() {
            ObjectBranch::Any => lower_unconstrained_object(ctx)?,
            ObjectBranch::Schema(obj) => lower_object_type(ctx, obj)?,
            ObjectBranch::Ref(r) => lower_ref_expr(ctx, r)?,
            ObjectBranch::Literals(vals) => lower_literal_vec(ctx, vals)?,
        };
        return Ok(expr.map(|e| (e, None)));
    }
    if branches.iter().all(|b| matches!(b, ObjectBranch::Any)) {
        // Every object matches >= 2 unconstrained branches -> exact XOR is empty.
        return Ok(None);
    }
    if branches
        .iter()
        .all(|b| matches!(b, ObjectBranch::Literals(_)))
    {
        let sets: Vec<Vec<Value>> = branches
            .into_iter()
            .map(|b| match b {
                ObjectBranch::Literals(v) => v,
                _ => unreachable!(),
            })
            .collect();
        let survivors = xor_literal_sets(sets);
        return Ok(lower_literal_vec(ctx, survivors)?
            .map(|e| (e, Some(UnionDisambiguationKind::LiteralXor))));
    }

    // Extract comparable object descriptors for pairwise value-canonical disjointness proof.
    let mut descriptors: Vec<ObjectDescriptor<'_>> = Vec::with_capacity(branches.len());
    for br in &branches {
        match br {
            ObjectBranch::Schema(obj) => descriptors.push(ObjectDescriptor::from_schema_obj(obj)?),
            ObjectBranch::Ref(r) => {
                let target = resolve_json_pointer(ctx.root_doc, r)?;
                let Some(tobj) = target.as_object() else {
                    return Err(CompileError::InvalidJsonSchema(
                        "oneOf object $ref branch is not provably disjoint".into(),
                    ));
                };
                descriptors.push(ObjectDescriptor::from_schema_obj(tobj)?);
            }
            ObjectBranch::Any | ObjectBranch::Literals(_) => {
                return Err(CompileError::InvalidJsonSchema(
                    "oneOf object branches are not provably disjoint".into(),
                ));
            }
        }
    }

    let mut saw_tagged = false;
    let mut saw_key_incompat = false;
    for i in 0..descriptors.len() {
        for j in (i + 1)..descriptors.len() {
            match objects_provably_disjoint(ctx, &descriptors[i], &descriptors[j])? {
                Some(UnionDisambiguationKind::TaggedDiscriminator) => saw_tagged = true,
                Some(UnionDisambiguationKind::KeyIncompatibility) => saw_key_incompat = true,
                Some(_) => {}
                None => {
                    return Err(CompileError::InvalidJsonSchema(
                        "oneOf object branches are not provably disjoint (no disjoint required discriminator or key incompatibility)".into(),
                    ));
                }
            }
        }
    }
    let proof_mode = if saw_tagged {
        Some(UnionDisambiguationKind::TaggedDiscriminator)
    } else if saw_key_incompat {
        Some(UnionDisambiguationKind::KeyIncompatibility)
    } else {
        None
    };

    let mut alts = Vec::with_capacity(branches.len());
    for br in branches {
        let lowered = match br {
            ObjectBranch::Schema(obj) => lower_object_type(ctx, obj)?,
            ObjectBranch::Ref(r) => lower_ref_expr(ctx, r)?,
            ObjectBranch::Any | ObjectBranch::Literals(_) => unreachable!(),
        };
        if let Some(e) = lowered {
            alts.push(e);
        }
    }
    if alts.is_empty() {
        return Ok(None);
    }
    let expr = if alts.len() == 1 {
        alts.pop().unwrap()
    } else {
        IrExpr::Alt(alts)
    };
    Ok(Some((expr, proof_mode)))
}

fn xor_literal_sets(sets: Vec<Vec<Value>>) -> Vec<Value> {
    let mut out = Vec::new();
    for set in &sets {
        for cand in set {
            let mut count = 0usize;
            for other_set in &sets {
                if other_set.iter().any(|x| json_value_equal(cand, x)) {
                    count += 1;
                }
            }
            if count == 1 && !out.iter().any(|x| json_value_equal(cand, x)) {
                out.push(cand.clone());
            }
        }
    }
    out
}

fn lower_literal_vec(
    ctx: &mut SchemaCtx<'_>,
    vals: Vec<Value>,
) -> Result<Option<IrExpr>, CompileError> {
    if vals.is_empty() {
        return Ok(None);
    }
    let mut branches = Vec::with_capacity(vals.len());
    for v in vals {
        branches.push(lower_const_value(ctx, &v)?);
    }
    Ok(Some(if branches.len() == 1 {
        branches.pop().unwrap()
    } else {
        IrExpr::Alt(branches)
    }))
}

fn is_obviously_unsatisfiable_object(obj: &Map<String, Value>) -> bool {
    let Some(req) = obj.get("required").and_then(Value::as_array) else {
        return false;
    };
    let props = obj.get("properties").and_then(Value::as_object);
    let forbid_add = matches!(obj.get("additionalProperties"), Some(Value::Bool(false)));
    for r in req {
        let Some(k) = r.as_str() else { continue };
        match props.and_then(|p| p.get(k)) {
            Some(Value::Bool(false)) => return true,
            None if forbid_add => return true,
            _ => {}
        }
    }
    false
}

struct ObjectDescriptor<'a> {
    required: Vec<&'a str>,
    properties: Option<&'a Map<String, Value>>,
    additional: Option<&'a Value>,
}

impl<'a> ObjectDescriptor<'a> {
    fn from_schema_obj(obj: &'a Map<String, Value>) -> Result<Self, CompileError> {
        let mut required = Vec::new();
        if let Some(req_val) = obj.get("required") {
            let arr = req_val
                .as_array()
                .ok_or_else(|| CompileError::InvalidJsonSchema("required must be array".into()))?;
            for r in arr {
                let s = r.as_str().ok_or_else(|| {
                    CompileError::InvalidJsonSchema("required entry must be string".into())
                })?;
                if !required.contains(&s) {
                    required.push(s);
                }
            }
        }
        let properties = match obj.get("properties") {
            Some(v) => Some(v.as_object().ok_or_else(|| {
                CompileError::InvalidJsonSchema("properties must be object".into())
            })?),
            None => None,
        };
        let additional = obj.get("additionalProperties");
        Ok(Self {
            required,
            properties,
            additional,
        })
    }

    fn forbids_key(&self, key: &str) -> bool {
        match self.properties.and_then(|p| p.get(key)) {
            Some(Value::Bool(false)) => true,
            Some(_) => false,
            None => matches!(self.additional, Some(Value::Bool(false))),
        }
    }

    fn prop_schema(&self, key: &str) -> Option<&'a Value> {
        if let Some(sub) = self.properties.and_then(|p| p.get(key)) {
            return Some(sub);
        }
        self.additional
    }
}

#[derive(Clone, Copy, Debug)]
struct IntervalBound {
    value: DecimalBound,
    inclusive: bool,
}

#[derive(Clone, Copy, Debug)]
struct NumericInterval {
    lower: Option<IntervalBound>,
    upper: Option<IntervalBound>,
}

impl NumericInterval {
    fn full() -> Self {
        Self {
            lower: None,
            upper: None,
        }
    }

    fn point(value: DecimalBound) -> Self {
        let b = IntervalBound {
            value,
            inclusive: true,
        };
        Self {
            lower: Some(b),
            upper: Some(b),
        }
    }

    fn tighter_lower(a: Option<IntervalBound>, b: Option<IntervalBound>) -> Option<IntervalBound> {
        match (a, b) {
            (Some(x), Some(y)) => match x.value.cmp(&y.value) {
                std::cmp::Ordering::Greater => Some(x),
                std::cmp::Ordering::Less => Some(y),
                std::cmp::Ordering::Equal => Some(IntervalBound {
                    value: x.value,
                    inclusive: x.inclusive && y.inclusive,
                }),
            },
            (Some(x), None) | (None, Some(x)) => Some(x),
            (None, None) => None,
        }
    }

    fn tighter_upper(a: Option<IntervalBound>, b: Option<IntervalBound>) -> Option<IntervalBound> {
        match (a, b) {
            (Some(x), Some(y)) => match x.value.cmp(&y.value) {
                std::cmp::Ordering::Less => Some(x),
                std::cmp::Ordering::Greater => Some(y),
                std::cmp::Ordering::Equal => Some(IntervalBound {
                    value: x.value,
                    inclusive: x.inclusive && y.inclusive,
                }),
            },
            (Some(x), None) | (None, Some(x)) => Some(x),
            (None, None) => None,
        }
    }

    fn looser_lower(a: Option<IntervalBound>, b: Option<IntervalBound>) -> Option<IntervalBound> {
        match (a, b) {
            (Some(x), Some(y)) => match x.value.cmp(&y.value) {
                std::cmp::Ordering::Less => Some(x),
                std::cmp::Ordering::Greater => Some(y),
                std::cmp::Ordering::Equal => Some(IntervalBound {
                    value: x.value,
                    inclusive: x.inclusive || y.inclusive,
                }),
            },
            _ => None,
        }
    }

    fn looser_upper(a: Option<IntervalBound>, b: Option<IntervalBound>) -> Option<IntervalBound> {
        match (a, b) {
            (Some(x), Some(y)) => match x.value.cmp(&y.value) {
                std::cmp::Ordering::Greater => Some(x),
                std::cmp::Ordering::Less => Some(y),
                std::cmp::Ordering::Equal => Some(IntervalBound {
                    value: x.value,
                    inclusive: x.inclusive || y.inclusive,
                }),
            },
            _ => None,
        }
    }

    fn from_constraints(nc: &NumericConstraints) -> Self {
        let lower = Self::tighter_lower(
            nc.minimum.map(|value| IntervalBound {
                value,
                inclusive: true,
            }),
            nc.exclusive_minimum.map(|value| IntervalBound {
                value,
                inclusive: false,
            }),
        );
        let upper = Self::tighter_upper(
            nc.maximum.map(|value| IntervalBound {
                value,
                inclusive: true,
            }),
            nc.exclusive_maximum.map(|value| IntervalBound {
                value,
                inclusive: false,
            }),
        );
        Self { lower, upper }
    }

    fn is_empty_real(&self) -> bool {
        if let (Some(lo), Some(hi)) = (self.lower, self.upper) {
            lo.value > hi.value || (lo.value == hi.value && !(lo.inclusive && hi.inclusive))
        } else {
            false
        }
    }

    fn intersect(self, other: Self) -> Self {
        Self {
            lower: Self::tighter_lower(self.lower, other.lower),
            upper: Self::tighter_upper(self.upper, other.upper),
        }
    }

    fn is_disjoint_real(&self, other: &Self) -> bool {
        self.intersect(*other).is_empty_real()
    }

    fn union_hull(self, other: Self) -> Self {
        Self {
            lower: Self::looser_lower(self.lower, other.lower),
            upper: Self::looser_upper(self.upper, other.upper),
        }
    }
}

/// Returns `true` when Draft 2020-12 solutions of `(is_int, nc)` may include JSON numbers outside
/// the exact 18-integer-digit / 12-fraction-digit canonical DFA domain (`L_canon_num`).
fn constraints_may_exceed_domain(
    is_int: bool,
    nc: &NumericConstraints,
    interval: NumericInterval,
) -> bool {
    if interval.is_empty_real() {
        return false;
    }
    if is_int {
        let min_dom = DecimalBound::from_i128(MIN_DOMAIN_INT);
        let max_dom = DecimalBound::from_i128(MAX_DOMAIN_INT);
        let lower_ok = interval.lower.is_some_and(|lo| lo.value >= min_dom);
        let upper_ok = interval.upper.is_some_and(|hi| hi.value <= max_dom);
        return !(lower_ok && upper_ok);
    }
    let min_dom_dec = DecimalBound::normalize(MIN_DOMAIN_SCALED12, -i32::from(MAX_FRAC_DIGITS));
    let max_dom_dec = DecimalBound::normalize(MAX_DOMAIN_SCALED12, -i32::from(MAX_FRAC_DIGITS));
    let (Some(lo), Some(hi)) = (interval.lower, interval.upper) else {
        return true;
    };
    if lo.value < min_dom_dec || hi.value > max_dom_dec {
        return true;
    }
    if lo.value == hi.value && lo.inclusive && hi.inclusive {
        return lo.value.canonical_spelling_in_domain().is_none();
    }
    // Non-degenerate real interval: stays within 12 fractional digits only if `multipleOf` has scale <= 12.
    !nc.multiple_of
        .is_some_and(|mo| mo.exp10 >= -i32::from(MAX_FRAC_DIGITS))
}

struct NumericDomain {
    /// Exact canonical DFA over `L_canon_num` for `M ∩ D`.
    in_domain: Option<ByteDfa>,
    /// Conservative flag: `true` if `M \ D` may be non-empty.
    may_exceed_domain: bool,
    /// Sound outer real-interval bound (`M ⊆ interval`); `None` iff `M = ∅`.
    interval: Option<NumericInterval>,
}

impl NumericDomain {
    fn empty() -> Self {
        Self {
            in_domain: None,
            may_exceed_domain: false,
            interval: None,
        }
    }

    fn full(canon_num: ByteDfa) -> Self {
        Self {
            in_domain: Some(canon_num),
            may_exceed_domain: true,
            interval: Some(NumericInterval::full()),
        }
    }

    fn is_disjoint(&self, other: &Self, lim: crate::CompileLimits) -> Result<bool, CompileError> {
        let (Some(ia), Some(ib)) = (self.interval, other.interval) else {
            return Ok(true);
        };
        if ia.is_disjoint_real(&ib) {
            return Ok(true);
        }
        if self.may_exceed_domain && other.may_exceed_domain {
            return Ok(false);
        }
        match (&self.in_domain, &other.in_domain) {
            (Some(a), Some(b)) => a.is_disjoint(b, lim),
            _ => Ok(true),
        }
    }
}

/// Conservative over-approximation of the JSON value set matched by a discriminator property schema.
/// Two properties are provably disjoint iff their `ValueDomain`s have empty intersection.
struct ValueDomain {
    null: bool,
    bool_false: bool,
    bool_true: bool,
    number: NumericDomain,
    string: Option<ByteDfa>, // decoded UTF-8
    array: bool,
    object: bool,
}

impl ValueDomain {
    fn full(ctx: &mut SchemaCtx<'_>) -> Result<Self, CompileError> {
        Ok(Self {
            null: true,
            bool_false: true,
            bool_true: true,
            number: NumericDomain::full(ctx.canonical_num_dfa()?),
            string: Some(ctx.decoded_any_str_dfa()?),
            array: true,
            object: true,
        })
    }

    fn empty() -> Self {
        Self {
            null: false,
            bool_false: false,
            bool_true: false,
            number: NumericDomain::empty(),
            string: None,
            array: false,
            object: false,
        }
    }

    fn is_disjoint(&self, other: &Self, ctx: &SchemaCtx<'_>) -> Result<bool, CompileError> {
        if (self.null && other.null)
            || (self.bool_false && other.bool_false)
            || (self.bool_true && other.bool_true)
            || (self.array && other.array)
            || (self.object && other.object)
        {
            return Ok(false);
        }
        if !self.number.is_disjoint(&other.number, ctx.lim)? {
            return Ok(false);
        }
        if let (Some(a), Some(b)) = (&self.string, &other.string) {
            if !a.is_disjoint(b, ctx.lim)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

fn extract_value_domain(
    ctx: &mut SchemaCtx<'_>,
    schema: Option<&Value>,
) -> Result<ValueDomain, CompileError> {
    let Some(val) = schema else {
        return ValueDomain::full(ctx);
    };
    match val {
        Value::Bool(true) => ValueDomain::full(ctx),
        Value::Bool(false) => Ok(ValueDomain::empty()),
        Value::Object(obj) => {
            validate_object_keywords(obj)?;
            if obj.contains_key("$ref") || obj.contains_key("anyOf") || obj.contains_key("oneOf") {
                return ValueDomain::full(ctx);
            }
            if obj.contains_key("const") || obj.contains_key("enum") {
                let cands = filter_const_enum_candidates(ctx, obj, None)?;
                let mut dom = ValueDomain::empty();
                let mut num_dfas = Vec::new();
                let mut str_dfas = Vec::new();
                for c in cands {
                    match c {
                        Value::Null => dom.null = true,
                        Value::Bool(false) => dom.bool_false = true,
                        Value::Bool(true) => dom.bool_true = true,
                        Value::Number(ref n) => {
                            let db = DecimalBound::from_json_number(n)?;
                            let pt = NumericInterval::point(db);
                            dom.number.interval = Some(match dom.number.interval {
                                Some(prev) => prev.union_hull(pt),
                                None => pt,
                            });
                            if let Some(sp) = db.canonical_spelling_in_domain() {
                                num_dfas.push(ByteDfa::from_literal_bytes(sp.as_bytes(), ctx.lim)?);
                            } else {
                                dom.number.may_exceed_domain = true;
                            }
                        }
                        Value::String(ref s) => {
                            str_dfas.push(ByteDfa::from_literal_bytes(s.as_bytes(), ctx.lim)?);
                        }
                        Value::Array(_) => dom.array = true,
                        Value::Object(_) => dom.object = true,
                    }
                }
                if !num_dfas.is_empty() {
                    let refs: Vec<&ByteDfa> = num_dfas.iter().collect();
                    dom.number.in_domain = Some(ByteDfa::union_all(&refs, ctx.lim)?);
                }
                if !str_dfas.is_empty() {
                    let refs: Vec<&ByteDfa> = str_dfas.iter().collect();
                    dom.string = Some(ByteDfa::union_all(&refs, ctx.lim)?);
                }
                return Ok(dom);
            }
            // No keyword-based type narrowing (full Draft 2020-12 domain when `type` is absent).
            let mask = TypeMask::parse_opt(obj)?.unwrap_or(TypeMask::ALL);
            let mut dom = ValueDomain::empty();
            dom.null = mask.has_null();
            dom.bool_false = mask.has_boolean();
            dom.bool_true = mask.has_boolean();
            dom.array = mask.has_array();
            dom.object = mask.has_object();
            if mask.allows_all_numbers() || mask.allows_only_integers() {
                let is_int = mask.allows_only_integers();
                let nc = NumericConstraints::parse_from_obj(obj)?;
                let interval = NumericInterval::from_constraints(&nc);
                if !interval.is_empty_real() {
                    let may_exceed = constraints_may_exceed_domain(is_int, &nc, interval);
                    let dfa = if !has_numeric_keywords(obj) {
                        if is_int {
                            ctx.canonical_int_dfa()?
                        } else {
                            ctx.canonical_num_dfa()?
                        }
                    } else {
                        compile_constrained_json_number(is_int, &nc, true, ctx.lim)?
                    };
                    dom.number = NumericDomain {
                        in_domain: (!dfa.is_empty()).then_some(dfa),
                        may_exceed_domain: may_exceed,
                        interval: Some(interval),
                    };
                }
            }
            if mask.has_string() {
                let dfa = if !has_string_keywords(obj) {
                    ctx.decoded_any_str_dfa()?
                } else {
                    let pat = read_opt_pattern(obj)?;
                    let min_l = read_opt_u32(obj, "minLength")?;
                    let max_l = read_opt_u32(obj, "maxLength")?;
                    compile_decoded_json_string_dfa(pat, min_l, max_l, ctx.lim)?
                };
                if !dfa.is_empty() {
                    dom.string = Some(dfa);
                }
            }
            Ok(dom)
        }
        _ => ValueDomain::full(ctx),
    }
}

fn objects_provably_disjoint(
    ctx: &mut SchemaCtx<'_>,
    a: &ObjectDescriptor<'_>,
    b: &ObjectDescriptor<'_>,
) -> Result<Option<UnionDisambiguationKind>, CompileError> {
    // (a) Common required discriminator key with disjoint value-canonical domains.
    for &k in &a.required {
        if !b.required.contains(&k) {
            continue;
        }
        let dom_a = extract_value_domain(ctx, a.prop_schema(k))?;
        let dom_b = extract_value_domain(ctx, b.prop_schema(k))?;
        if dom_a.is_disjoint(&dom_b, ctx)? {
            return Ok(Some(UnionDisambiguationKind::TaggedDiscriminator));
        }
    }
    // (b) Key-incompatibility: A requires K while B forbids K, or symmetrically.
    for &k in &a.required {
        if b.forbids_key(k) {
            return Ok(Some(UnionDisambiguationKind::KeyIncompatibility));
        }
    }
    for &k in &b.required {
        if a.forbids_key(k) {
            return Ok(Some(UnionDisambiguationKind::KeyIncompatibility));
        }
    }
    Ok(None)
}
