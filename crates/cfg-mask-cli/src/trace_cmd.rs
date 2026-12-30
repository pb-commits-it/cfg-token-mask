//! `cfg-token-mask trace` subcommand: quiet exit-code verification plus streaming NDJSON,
//! structured JSON, stdin (`--input -`), explicit `--tokens`, and verbose rejection debugger.

use crate::{format_token_repr, load_grammar_source, parse_usize_flag, GrammarSource};
use cfg_mask_core::{AllowedTokenSample, CompileLimits, DEFAULT_MAX_CFGM_DECODED_BYTES};
use serde_json::{json, Value};
use std::fs;
use std::io::{self, BufReader, Read, Write};

fn sample_to_json(samples: &[AllowedTokenSample]) -> Vec<Value> {
    samples
        .iter()
        .map(|t| {
            json!({
                "token_id": t.token_id,
                "repr": format_token_repr(&t.bytes, t.is_eos),
                "is_eos": t.is_eos,
            })
        })
        .collect()
}

fn sample_to_human(samples: &[AllowedTokenSample]) -> String {
    samples
        .iter()
        .map(|t| format!("{}({})", t.token_id, format_token_repr(&t.bytes, t.is_eos)))
        .collect::<Vec<_>>()
        .join(", ")
}

fn parse_token_list(raw: &str) -> Result<Vec<u32>, (i32, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let p = part.trim();
        let tid = p
            .parse::<u32>()
            .map_err(|_| (2, format!("invalid token id '{p}' in --tokens")))?;
        out.push(tid);
    }
    Ok(out)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputMode {
    Quiet,
    Verbose,
    Json,
    Stream,
}

enum InputSpec {
    Bytes(Box<dyn Read>),
    Tokens(Vec<u32>),
}

pub(crate) fn cmd_trace(args: &[String]) -> Result<i32, (i32, String)> {
    let mut vocab_p = None;
    let mut synth = None;
    let mut schema_p = None;
    let mut ebnf_p = None;
    let mut cache_p = None;
    let mut input_p = None;
    let mut tokens_arg = None;
    let mut top_tokens = 8usize;
    let mut max_decoded_bytes = DEFAULT_MAX_CFGM_DECODED_BYTES;
    let mut stream = false;
    let mut emit_json = false;
    let mut verbose = false;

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
            "--input" => {
                i += 1;
                input_p = args.get(i).map(String::as_str);
            }
            "--tokens" => {
                i += 1;
                tokens_arg = args.get(i).map(String::as_str);
            }
            "--top-tokens" => {
                i += 1;
                top_tokens = parse_usize_flag(args.get(i), "--top-tokens")?;
            }
            "--max-decoded-bytes" => {
                i += 1;
                max_decoded_bytes = parse_usize_flag(args.get(i), "--max-decoded-bytes")?;
            }
            "--stream" => stream = true,
            "--json" => emit_json = true,
            "--verbose" => verbose = true,
            flag => return Err((2, format!("unknown flag '{flag}'"))),
        }
        i += 1;
    }

    if stream && emit_json {
        return Err((
            2,
            "specify at most one of --stream (NDJSON) or --json (summary)".into(),
        ));
    }
    let mode = if stream {
        OutputMode::Stream
    } else if emit_json {
        OutputMode::Json
    } else if verbose {
        OutputMode::Verbose
    } else {
        OutputMode::Quiet
    };

    let input_spec = match (input_p, tokens_arg) {
        (Some("-"), None) => InputSpec::Bytes(Box::new(BufReader::new(io::stdin()))),
        (Some(p), None) => {
            let file = fs::File::open(p).map_err(|e| (2, format!("open '{p}': {e}")))?;
            InputSpec::Bytes(Box::new(BufReader::new(file)))
        }
        (None, Some(raw_toks)) => InputSpec::Tokens(parse_token_list(raw_toks)?),
        (Some(_), Some(_)) => {
            return Err((2, "specify only one of --input or --tokens".into()));
        }
        (None, None) => return Err((2, "missing --input <file|-> or --tokens <id,...>".into())),
    };

    let source = match (schema_p, ebnf_p, cache_p) {
        (Some(sp), None, None) => GrammarSource::Schema(sp),
        (None, Some(ep), None) => GrammarSource::Ebnf(ep),
        (None, None, Some(cp)) => GrammarSource::Cache(cp),
        _ => return Err((2, "specify one of --schema, --ebnf, or --cache".into())),
    };

    let loaded = load_grammar_source(
        vocab_p,
        synth,
        source,
        CompileLimits::default(),
        max_decoded_bytes,
    )?;
    let vocab = &loaded.vocab;
    let grammar = &loaded.grammar;

    let mut byte_to_tid = [None::<u32>; 256];
    for tid in 0..vocab.vocab_size() as u32 {
        if tid != vocab.eos_token_id() {
            if let Some(&[b]) = vocab.token_bytes(tid) {
                byte_to_tid[b as usize].get_or_insert(tid);
            }
        }
    }

    let mut state = grammar.new_state();
    let mut step_idx = 0usize;
    let mut byte_offset = 0usize;
    let mut json_steps: Vec<Value> = Vec::new();
    let mut rejection: Option<Value> = None;
    let mut stdout = io::stdout().lock();

    let emit_step = |ev: &Value,
                     mode: OutputMode,
                     json_steps: &mut Vec<Value>,
                     out: &mut io::StdoutLock<'_>| {
        match mode {
            OutputMode::Stream => {
                let _ = writeln!(out, "{ev}");
                let _ = out.flush();
            }
            OutputMode::Json => json_steps.push(ev.clone()),
            OutputMode::Verbose | OutputMode::Quiet => {}
        }
    };

    match input_spec {
        InputSpec::Bytes(mut reader) => {
            let mut buf = [0u8; 4096];
            'read_loop: loop {
                let n = reader
                    .read(&mut buf)
                    .map_err(|e| (2, format!("read input: {e}")))?;
                if n == 0 {
                    break;
                }
                for &b in &buf[..n] {
                    let Some(tid) = byte_to_tid[b as usize] else {
                        let before = state.diagnostics_snapshot(top_tokens);
                        let repr = format_token_repr(&[b], false);
                        let reason =
                            format!("byte 0x{b:02X} has no single-byte token in vocabulary");
                        let rej = json!({
                            "step": step_idx,
                            "offset": byte_offset,
                            "token_id": Value::Null,
                            "token_repr": repr,
                            "accepted": false,
                            "eos": false,
                            "reason": reason,
                            "active_configs": before.active_configs,
                            "max_stack_depth": before.max_stack_depth,
                            "allowed_count": before.allowed_count,
                            "eos_allowed": before.eos_allowed,
                            "expected_sample": sample_to_json(&before.allowed_sample),
                        });
                        if mode == OutputMode::Verbose {
                            let _ = writeln!(
                                stdout,
                                "REJECT step={step_idx} offset={byte_offset} byte=0x{b:02X}: {reason}; expected=[{}]",
                                sample_to_human(&before.allowed_sample)
                            );
                        }
                        emit_step(&rej, mode, &mut json_steps, &mut stdout);
                        rejection = Some(rej);
                        break 'read_loop;
                    };

                    let repr = format_token_repr(&[b], false);
                    match state.advance_token(tid) {
                        Ok(reached_eos) => {
                            if mode != OutputMode::Quiet {
                                let snap = state.diagnostics_snapshot(top_tokens);
                                let ev = json!({
                                    "step": step_idx,
                                    "offset": byte_offset,
                                    "token_id": tid,
                                    "token_repr": repr,
                                    "accepted": true,
                                    "eos": reached_eos,
                                    "active_configs": snap.active_configs,
                                    "max_stack_depth": snap.max_stack_depth,
                                    "allowed_count": snap.allowed_count,
                                    "eos_allowed": snap.eos_allowed,
                                    "allowed_sample": sample_to_json(&snap.allowed_sample),
                                });
                                if mode == OutputMode::Verbose {
                                    let _ = writeln!(
                                        stdout,
                                        "step={step_idx} offset={byte_offset} tok={tid} ({repr}) configs={} depth={} allowed={} eos={}",
                                        snap.active_configs,
                                        snap.max_stack_depth,
                                        snap.allowed_count,
                                        snap.eos_allowed
                                    );
                                }
                                emit_step(&ev, mode, &mut json_steps, &mut stdout);
                            }
                            step_idx += 1;
                            byte_offset += 1;
                        }
                        Err(e) => {
                            let before = state.diagnostics_snapshot(top_tokens);
                            let reason = e.to_string();
                            let rej = json!({
                                "step": step_idx,
                                "offset": byte_offset,
                                "token_id": tid,
                                "token_repr": repr,
                                "accepted": false,
                                "eos": false,
                                "reason": reason,
                                "active_configs": before.active_configs,
                                "max_stack_depth": before.max_stack_depth,
                                "allowed_count": before.allowed_count,
                                "eos_allowed": before.eos_allowed,
                                "expected_sample": sample_to_json(&before.allowed_sample),
                            });
                            if mode == OutputMode::Verbose {
                                let _ = writeln!(
                                    stdout,
                                    "REJECT step={step_idx} offset={byte_offset} tok={tid} ({repr}): {reason}; expected=[{}]",
                                    sample_to_human(&before.allowed_sample)
                                );
                            }
                            emit_step(&rej, mode, &mut json_steps, &mut stdout);
                            rejection = Some(rej);
                            break 'read_loop;
                        }
                    }
                }
            }
        }
        InputSpec::Tokens(toks) => {
            for tid in toks {
                let is_eos_tok = tid == grammar.eos_token_id();
                let tok_bytes = grammar.token_bytes(tid).unwrap_or(&[]);
                let repr = format_token_repr(tok_bytes, is_eos_tok);
                let byte_len = if is_eos_tok { 0 } else { tok_bytes.len() };

                match state.advance_token(tid) {
                    Ok(reached_eos) => {
                        if mode != OutputMode::Quiet {
                            let snap = state.diagnostics_snapshot(top_tokens);
                            let ev = json!({
                                "step": step_idx,
                                "offset": byte_offset,
                                "token_id": tid,
                                "token_repr": repr,
                                "accepted": true,
                                "eos": reached_eos,
                                "active_configs": snap.active_configs,
                                "max_stack_depth": snap.max_stack_depth,
                                "allowed_count": snap.allowed_count,
                                "eos_allowed": snap.eos_allowed,
                                "allowed_sample": sample_to_json(&snap.allowed_sample),
                            });
                            if mode == OutputMode::Verbose {
                                let _ = writeln!(
                                    stdout,
                                    "step={step_idx} offset={byte_offset} tok={tid} ({repr}) configs={} depth={} allowed={} eos={}",
                                    snap.active_configs,
                                    snap.max_stack_depth,
                                    snap.allowed_count,
                                    snap.eos_allowed
                                );
                            }
                            emit_step(&ev, mode, &mut json_steps, &mut stdout);
                        }
                        step_idx += 1;
                        byte_offset += byte_len;
                    }
                    Err(e) => {
                        let before = state.diagnostics_snapshot(top_tokens);
                        let reason = e.to_string();
                        let rej = json!({
                            "step": step_idx,
                            "offset": byte_offset,
                            "token_id": tid,
                            "token_repr": repr,
                            "accepted": false,
                            "eos": is_eos_tok,
                            "reason": reason,
                            "active_configs": before.active_configs,
                            "max_stack_depth": before.max_stack_depth,
                            "allowed_count": before.allowed_count,
                            "eos_allowed": before.eos_allowed,
                            "expected_sample": sample_to_json(&before.allowed_sample),
                        });
                        if mode == OutputMode::Verbose {
                            let _ = writeln!(
                                stdout,
                                "REJECT step={step_idx} offset={byte_offset} tok={tid} ({repr}): {reason}; expected=[{}]",
                                sample_to_human(&before.allowed_sample)
                            );
                        }
                        emit_step(&rej, mode, &mut json_steps, &mut stdout);
                        rejection = Some(rej);
                        break;
                    }
                }
            }
        }
    }

    // Finalize EOS if no rejection occurred and state has not already terminated.
    if rejection.is_none() && !state.is_terminated() {
        let eos_tid = grammar.eos_token_id();
        match state.advance_token(eos_tid) {
            Ok(true) => {
                if mode != OutputMode::Quiet {
                    let ev = json!({
                        "step": step_idx,
                        "offset": byte_offset,
                        "token_id": eos_tid,
                        "token_repr": "<EOS>",
                        "accepted": true,
                        "eos": true,
                        "active_configs": 0,
                        "max_stack_depth": 0,
                        "allowed_count": 0,
                        "eos_allowed": false,
                        "allowed_sample": [],
                    });
                    if mode == OutputMode::Verbose {
                        let _ = writeln!(
                            stdout,
                            "ACCEPT step={step_idx} offset={byte_offset} tok={eos_tid} (<EOS>)"
                        );
                    }
                    emit_step(&ev, mode, &mut json_steps, &mut stdout);
                }
                step_idx += 1;
            }
            Ok(false) | Err(_) => {
                let before = state.diagnostics_snapshot(top_tokens);
                let reason = "premature EOF: EOS is not allowed in current grammar state";
                let rej = json!({
                    "step": step_idx,
                    "offset": byte_offset,
                    "token_id": eos_tid,
                    "token_repr": "<EOS>",
                    "accepted": false,
                    "eos": true,
                    "reason": reason,
                    "active_configs": before.active_configs,
                    "max_stack_depth": before.max_stack_depth,
                    "allowed_count": before.allowed_count,
                    "eos_allowed": before.eos_allowed,
                    "expected_sample": sample_to_json(&before.allowed_sample),
                });
                if mode == OutputMode::Verbose {
                    let _ = writeln!(
                        stdout,
                        "REJECT step={step_idx} offset={byte_offset} tok={eos_tid} (<EOS>): {reason}; expected=[{}]",
                        sample_to_human(&before.allowed_sample)
                    );
                }
                emit_step(&rej, mode, &mut json_steps, &mut stdout);
                rejection = Some(rej);
            }
        }
    }

    let accepted = rejection.is_none() && state.is_terminated();
    if mode == OutputMode::Json {
        let doc = json!({
            "accepted": accepted,
            "total_steps": step_idx,
            "total_bytes": byte_offset,
            "steps": json_steps,
            "rejection": rejection,
        });
        let _ = writeln!(stdout, "{}", serde_json::to_string_pretty(&doc).unwrap());
    }

    Ok(if accepted { 0 } else { 1 })
}
