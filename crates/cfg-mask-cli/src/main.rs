//! `cfg-token-mask` CLI: `compile | trace | conformance | bench`.
//! Exit codes: `0` success, `1` conformance/step rejection, `2` invalid grammar/limits/arguments.
#![forbid(unsafe_code)]

mod bench_cmd;

use bench_cmd::run_bench;
use cfg_mask_core::{CompileLimits, CompiledGrammar, VocabIndex};
use serde_json::{json, Value};
use std::env;
use std::fs;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match dispatch(&args) {
        Ok(code) => ExitCode::from(code as u8),
        Err((code, msg)) => {
            eprintln!("error: {msg}");
            ExitCode::from(code as u8)
        }
    }
}

fn dispatch(args: &[String]) -> Result<i32, (i32, String)> {
    let Some(cmd) = args.first().map(String::as_str) else {
        print_help();
        return Err((
            2,
            "missing subcommand (compile | trace | conformance | bench)".into(),
        ));
    };
    match cmd {
        "-h" | "--help" | "help" => {
            print_help();
            Ok(0)
        }
        "-V" | "--version" => {
            println!("cfg-token-mask {}", env!("CARGO_PKG_VERSION"));
            Ok(0)
        }
        "compile" => cmd_compile(&args[1..]),
        "trace" => cmd_trace(&args[1..]),
        "conformance" => cmd_conformance(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        other => Err((2, format!("unknown subcommand '{other}'"))),
    }
}

fn print_help() {
    println!(
        "cfg-token-mask {} — Pushdown JSON-Schema & EBNF token-mask compiler\n\n\
         USAGE:\n  \
           cfg-token-mask compile (--vocab <tokenizer.json> | --synthetic-vocab <N>) (--schema <s.json> | --ebnf <g.ebnf>) -o <out.ctmk>\n  \
           cfg-token-mask trace   (--vocab <tokenizer.json> | --synthetic-vocab <N>) (--schema <s.json> | --ebnf <g.ebnf> | --cache <c.ctmk>) --input <file>\n  \
           cfg-token-mask conformance --suite <suite.json> [--json]\n  \
           cfg-token-mask bench   (--vocab <tokenizer.json> | --synthetic-vocab <N>) [--schema <s.json> | --ebnf <g.ebnf>] [--steps <N>] [--seed <S>] [--json]",
        env!("CARGO_PKG_VERSION")
    );
}

fn load_vocab(
    vocab_path: Option<&str>,
    synthetic: Option<usize>,
) -> Result<VocabIndex, (i32, String)> {
    match (vocab_path, synthetic) {
        (Some(p), None) => {
            let raw = fs::read(p).map_err(|e| (2, format!("read vocab '{p}': {e}")))?;
            VocabIndex::from_hf_tokenizer_json(&raw).map_err(|e| (2, e.to_string()))
        }
        (None, Some(n)) => VocabIndex::synthetic_bpe(n).map_err(|e| (2, e.to_string())),
        _ => Err((
            2,
            "specify exactly one of --vocab <path> or --synthetic-vocab <N>".into(),
        )),
    }
}

fn cmd_compile(args: &[String]) -> Result<i32, (i32, String)> {
    let (mut vocab_p, mut synth, mut schema_p, mut ebnf_p, mut out_p) =
        (None, None, None, None, None);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--vocab" => {
                i += 1;
                vocab_p = args.get(i).map(String::as_str);
            }
            "--synthetic-vocab" => {
                i += 1;
                synth = Some(
                    args.get(i)
                        .ok_or((2, "missing N".into()))?
                        .parse()
                        .map_err(|_| (2, "bad N".into()))?,
                );
            }
            "--schema" => {
                i += 1;
                schema_p = args.get(i).map(String::as_str);
            }
            "--ebnf" => {
                i += 1;
                ebnf_p = args.get(i).map(String::as_str);
            }
            "-o" | "--output" => {
                i += 1;
                out_p = args.get(i).map(String::as_str);
            }
            flag => return Err((2, format!("unknown flag '{flag}'"))),
        }
        i += 1;
    }
    let out = out_p.ok_or_else(|| (2, "missing -o <out.ctmk>".to_string()))?;
    let vocab = load_vocab(vocab_p, synth)?;
    let lim = CompileLimits::default();
    let grammar = match (schema_p, ebnf_p) {
        (Some(sp), None) => {
            let txt = fs::read_to_string(sp).map_err(|e| (2, format!("read '{sp}': {e}")))?;
            CompiledGrammar::compile_json_schema(&txt, &vocab, lim)
                .map_err(|e| (2, e.to_string()))?
        }
        (None, Some(ep)) => {
            let txt = fs::read_to_string(ep).map_err(|e| (2, format!("read '{ep}': {e}")))?;
            CompiledGrammar::compile_ebnf(&txt, &vocab, lim).map_err(|e| (2, e.to_string()))?
        }
        _ => return Err((2, "specify exactly one of --schema or --ebnf".into())),
    };
    let bytes = grammar.to_cache_bytes();
    fs::write(out, &bytes).map_err(|e| (2, format!("write '{out}': {e}")))?;
    Ok(0)
}

fn cmd_trace(args: &[String]) -> Result<i32, (i32, String)> {
    let (mut vocab_p, mut synth, mut schema_p, mut ebnf_p, mut cache_p, mut input_p) =
        (None, None, None, None, None, None);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--vocab" => {
                i += 1;
                vocab_p = args.get(i).map(String::as_str);
            }
            "--synthetic-vocab" => {
                i += 1;
                synth = Some(
                    args.get(i)
                        .ok_or((2, "missing N".into()))?
                        .parse()
                        .map_err(|_| (2, "bad N".into()))?,
                );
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
            flag => return Err((2, format!("unknown flag '{flag}'"))),
        }
        i += 1;
    }
    let vocab = load_vocab(vocab_p, synth)?;
    let lim = CompileLimits::default();
    let grammar = match (schema_p, ebnf_p, cache_p) {
        (Some(sp), None, None) => CompiledGrammar::compile_json_schema(
            &fs::read_to_string(sp).map_err(|e| (2, e.to_string()))?,
            &vocab,
            lim,
        )
        .map_err(|e| (2, e.to_string()))?,
        (None, Some(ep), None) => CompiledGrammar::compile_ebnf(
            &fs::read_to_string(ep).map_err(|e| (2, e.to_string()))?,
            &vocab,
            lim,
        )
        .map_err(|e| (2, e.to_string()))?,
        (None, None, Some(cp)) => CompiledGrammar::from_cache_bytes(
            &fs::read(cp).map_err(|e| (2, e.to_string()))?,
            vocab.sha256(),
        )
        .map_err(|e| (2, e.to_string()))?,
        _ => return Err((2, "specify one of --schema, --ebnf, or --cache".into())),
    };
    let data =
        fs::read(input_p.ok_or((2, "missing --input".into()))?).map_err(|e| (2, e.to_string()))?;
    let mut byte_to_tid = [None::<u32>; 256];
    for tid in 0..vocab.vocab_size() as u32 {
        if tid != vocab.eos_token_id() {
            if let Some(&[b]) = vocab.token_bytes(tid) {
                byte_to_tid[b as usize].get_or_insert(tid);
            }
        }
    }
    let mut state = grammar.new_state();
    for &b in &data {
        let Some(tid) = byte_to_tid[b as usize] else {
            return Ok(1);
        };
        if state.advance_token(tid).is_err() {
            return Ok(1);
        }
    }
    Ok(if state.advance_token(grammar.eos_token_id()) == Ok(true) {
        0
    } else {
        1
    })
}

fn cmd_conformance(args: &[String]) -> Result<i32, (i32, String)> {
    let (mut suite_p, mut emit_json) = (None, false);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--suite" => {
                i += 1;
                suite_p = args.get(i).map(String::as_str);
            }
            "--json" => emit_json = true,
            flag => return Err((2, format!("unknown flag '{flag}'"))),
        }
        i += 1;
    }
    let raw = fs::read_to_string(suite_p.ok_or((2, "missing --suite".into()))?)
        .map_err(|e| (2, e.to_string()))?;
    let groups: Vec<Value> = serde_json::from_str(&raw).map_err(|e| (2, e.to_string()))?;
    let mut toks = vec![b"<eos>".to_vec()];
    for b in 0u8..=255 {
        toks.push(vec![b]);
    }
    let vocab = VocabIndex::from_byte_tokens(&toks, 0).unwrap();
    let (mut passed, mut failed) = (0usize, 0usize);
    for grp in &groups {
        let g = CompiledGrammar::compile_json_schema(
            &grp["schema"].to_string(),
            &vocab,
            CompileLimits::default(),
        )
        .map_err(|e| (2, e.to_string()))?;
        for tc in grp["tests"]
            .as_array()
            .ok_or((2, "bad tests array".into()))?
        {
            let data = tc["data"].as_str().ok_or((2, "bad data".into()))?;
            let want = tc["valid"].as_bool().ok_or((2, "bad valid".into()))?;
            let mut st = g.new_state();
            let ok = data.bytes().all(|b| st.advance_token(1 + b as u32).is_ok())
                && st.advance_token(0) == Ok(true);
            if ok == want {
                passed += 1;
            } else {
                failed += 1;
            }
        }
    }
    if emit_json {
        println!("{}", json!({ "passed": passed, "failed": failed }));
    } else {
        println!("conformance: passed={passed} failed={failed}");
    }
    Ok(if failed == 0 { 0 } else { 1 })
}

fn cmd_bench(args: &[String]) -> Result<i32, (i32, String)> {
    let (mut vocab_p, mut synth, mut schema_p, mut ebnf_p) = (None, None, None, None);
    let (mut steps, mut seed, mut emit_json) = (10_000usize, 42u64, false);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--vocab" => {
                i += 1;
                vocab_p = args.get(i).map(String::as_str);
            }
            "--synthetic-vocab" => {
                i += 1;
                synth = Some(
                    args.get(i)
                        .ok_or((2, "missing N".into()))?
                        .parse()
                        .map_err(|_| (2, "bad N".into()))?,
                );
            }
            "--schema" => {
                i += 1;
                schema_p = args.get(i).map(String::as_str);
            }
            "--ebnf" => {
                i += 1;
                ebnf_p = args.get(i).map(String::as_str);
            }
            "--steps" => {
                i += 1;
                steps = args
                    .get(i)
                    .ok_or((2, "missing steps".into()))?
                    .parse()
                    .map_err(|_| (2, "bad steps".into()))?;
            }
            "--seed" => {
                i += 1;
                seed = args
                    .get(i)
                    .ok_or((2, "missing seed".into()))?
                    .parse()
                    .map_err(|_| (2, "bad seed".into()))?;
            }
            "--json" => emit_json = true,
            flag => return Err((2, format!("unknown flag '{flag}'"))),
        }
        i += 1;
    }
    let vocab = load_vocab(vocab_p, synth)?;
    let s_txt = schema_p
        .map(|p| fs::read_to_string(p).map_err(|e| (2, e.to_string())))
        .transpose()?;
    let e_txt = ebnf_p
        .map(|p| fs::read_to_string(p).map_err(|e| (2, e.to_string())))
        .transpose()?;
    run_bench(
        &vocab,
        s_txt.as_deref(),
        e_txt.as_deref(),
        steps,
        seed,
        emit_json,
        CompileLimits::default(),
    )
}
