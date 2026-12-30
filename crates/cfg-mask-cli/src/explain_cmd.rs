//! `cfg-token-mask explain` subcommand: PDA metrics, JSON Schema lowering stats,
//! conflict-hotspot analysis, and initial allowed-token sampling.

use crate::{format_token_repr, hex_encode, load_grammar_source, parse_usize_flag, GrammarSource};
use cfg_mask_core::{CompileLimits, DEFAULT_MAX_CFGM_DECODED_BYTES};
use serde_json::{json, Value};

pub(crate) fn cmd_explain(args: &[String]) -> Result<i32, (i32, String)> {
    let mut vocab_p = None;
    let mut synth = None;
    let mut schema_p = None;
    let mut ebnf_p = None;
    let mut cache_p = None;
    let mut top_tokens = 8usize;
    let mut max_decoded_bytes = DEFAULT_MAX_CFGM_DECODED_BYTES;
    let mut emit_json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--vocab" => {
                i += 1;
                vocab_p = args.get(i).map(String::as_str);
            }
            "--synthetic-vocab" => {
                i += 1;
                synth = Some(parse_usize_flag(args.get(i), "--synthetic-vocab")?);
            }
            "--schema" => {
                i += 1;
                schema_p = args.get(i).map(String::as_str);
            }
            "--ebnf" => {
                i += 1;
                ebnf_p = args.get(i).map(String::as_str);
            }
            "--cache" => {
                i += 1;
                cache_p = args.get(i).map(String::as_str);
            }
            "--top-tokens" => {
                i += 1;
                top_tokens = parse_usize_flag(args.get(i), "--top-tokens")?;
            }
            "--max-decoded-bytes" => {
                i += 1;
                max_decoded_bytes = parse_usize_flag(args.get(i), "--max-decoded-bytes")?;
            }
            "--json" => emit_json = true,
            flag => return Err((2, format!("unknown flag '{flag}'"))),
        }
        i += 1;
    }

    let source = match (schema_p, ebnf_p, cache_p) {
        (Some(sp), None, None) => GrammarSource::Schema(sp),
        (None, Some(ep), None) => GrammarSource::Ebnf(ep),
        (None, None, Some(cp)) => GrammarSource::Cache(cp),
        _ => {
            return Err((
                2,
                "specify exactly one of --schema, --ebnf, or --cache".into(),
            ))
        }
    };

    let loaded = match load_grammar_source(
        vocab_p,
        synth,
        source,
        CompileLimits::default(),
        max_decoded_bytes,
    ) {
        Ok(l) => l,
        Err((code, msg)) => {
            if emit_json {
                let err_doc = json!({
                    "ok": false,
                    "exit_code": code,
                    "error": msg,
                });
                println!("{}", serde_json::to_string_pretty(&err_doc).unwrap());
                return Ok(code);
            }
            return Err((code, msg));
        }
    };

    let g = &loaded.grammar;
    let diag = g.diagnostics_with_schema_stats(loaded.schema_stats);
    let init = g.new_state().diagnostics_snapshot(top_tokens);

    if emit_json {
        let hotspots_json: Vec<Value> = diag
            .conflict_hotspots
            .iter()
            .map(|h| {
                json!({
                    "state_id": h.state_id,
                    "call_count": h.call_count,
                    "byte_edge_count": h.byte_edge_count,
                    "overlapping_first_bytes": h.overlapping_first_bytes,
                    "kind": h.kind,
                })
            })
            .collect();

        let schema_stats_json = diag.schema_stats.as_ref().map(|s| {
            let modes: Vec<&str> = s.one_of_modes.iter().map(|m| m.as_str()).collect();
            json!({
                "subset_objects": s.subset_objects,
                "ordered_objects": s.ordered_objects,
                "numeric_constrained_fields": s.numeric_constrained_fields,
                "string_constrained_fields": s.string_constrained_fields,
                "any_of_count": s.any_of_count,
                "one_of_count": s.one_of_count,
                "one_of_modes": modes,
                "ref_count": s.ref_count,
            })
        });

        let sample_json: Vec<Value> = init
            .allowed_sample
            .iter()
            .map(|t| {
                json!({
                    "token_id": t.token_id,
                    "repr": format_token_repr(&t.bytes, t.is_eos),
                    "is_eos": t.is_eos,
                })
            })
            .collect();

        let report = json!({
            "ok": true,
            "vocab_size": g.vocab_size(),
            "eos_token_id": g.eos_token_id(),
            "pda_fingerprint": hex_encode(&g.pda_fingerprint()),
            "num_pda_states": diag.num_pda_states,
            "unique_bitset_rows": diag.unique_bitset_rows,
            "total_byte_edges": diag.total_byte_edges,
            "total_call_edges": diag.total_call_edges,
            "can_pop_states": diag.can_pop_states,
            "dead_state_count": diag.dead_state_count,
            "zero_token_state_count": diag.zero_token_state_count,
            "min_root_stack_need": diag.min_root_stack_need,
            "max_stack_depth_limit": diag.max_stack_depth_limit,
            "conflict_hotspots": hotspots_json,
            "schema_stats": schema_stats_json,
            "initial_state": {
                "active_configs": init.active_configs,
                "max_stack_depth": init.max_stack_depth,
                "allowed_count": init.allowed_count,
                "eos_allowed": init.eos_allowed,
                "allowed_sample": sample_json,
            },
        });
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    } else {
        println!(
            "PDA states: {} (unique_bitset_rows={}, byte_edges={}, call_edges={}, can_pop={})",
            diag.num_pda_states,
            diag.unique_bitset_rows,
            diag.total_byte_edges,
            diag.total_call_edges,
            diag.can_pop_states
        );
        println!(
            "Health: dead_states={} zero_token_states={} min_root_stack_need={} max_stack_depth={}",
            diag.dead_state_count,
            diag.zero_token_state_count,
            diag.min_root_stack_need,
            diag.max_stack_depth_limit
        );
        println!(
            "Vocab: size={} eos_token_id={} pda_fingerprint={}",
            g.vocab_size(),
            g.eos_token_id(),
            hex_encode(&g.pda_fingerprint())
        );
        if let Some(s) = &diag.schema_stats {
            let modes: Vec<&str> = s.one_of_modes.iter().map(|m| m.as_str()).collect();
            println!(
                "Schema lowering: subset_objects={} ordered_objects={} numeric_fields={} string_fields={} anyOf={} oneOf={} refs={} oneOf_modes={:?}",
                s.subset_objects,
                s.ordered_objects,
                s.numeric_constrained_fields,
                s.string_constrained_fields,
                s.any_of_count,
                s.one_of_count,
                s.ref_count,
                modes
            );
        }
        if diag.conflict_hotspots.is_empty() {
            println!("Conflict hotspots: none");
        } else {
            println!("Conflict hotspots ({}):", diag.conflict_hotspots.len());
            for h in diag.conflict_hotspots.iter().take(8) {
                println!(
                    "  state={} kind={} calls={} byte_edges={} overlapping_first_bytes={}",
                    h.state_id, h.kind, h.call_count, h.byte_edge_count, h.overlapping_first_bytes
                );
            }
        }
        let sample_reprs: Vec<String> = init
            .allowed_sample
            .iter()
            .map(|t| format!("{}({})", t.token_id, format_token_repr(&t.bytes, t.is_eos)))
            .collect();
        println!(
            "Initial state: active_configs={} max_stack_depth={} allowed_count={} eos_allowed={} sample=[{}]",
            init.active_configs,
            init.max_stack_depth,
            init.allowed_count,
            init.eos_allowed,
            sample_reprs.join(", ")
        );
    }

    Ok(0)
}
