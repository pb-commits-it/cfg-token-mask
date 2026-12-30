//! `cfg-token-mask` CLI: `compile | explain | trace | conformance | bench`.
//! Exit codes: `0` success, `1` conformance/step rejection, `2` invalid grammar/limits/arguments.
#![forbid(unsafe_code)]

mod bench_cmd;
mod explain_cmd;
mod trace_cmd;

use bench_cmd::run_bench;
use cfg_mask_core::{
    CompileLimits, CompiledArtifact, CompiledGrammar, SchemaLoweringStats, VocabIndex,
    DEFAULT_MAX_CFGM_DECODED_BYTES,
};
use explain_cmd::cmd_explain;
use serde_json::{json, Value};
use std::env;
use std::fs;
use std::process::ExitCode;
use trace_cmd::cmd_trace;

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
            "missing subcommand (compile | explain | trace | conformance | bench)".into(),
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
        "explain" => cmd_explain(&args[1..]),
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
           cfg-token-mask compile (--vocab <tokenizer.json> | --synthetic-vocab <N>) (--schema <s.json> | --ebnf <g.ebnf>) -o <out.cfgm|out.ctmk> [--format cfgm|ctmk] [--max-decoded-bytes <B>]\n  \
           cfg-token-mask explain [--vocab <tokenizer.json> | --synthetic-vocab <N>] (--schema <s.json> | --ebnf <g.ebnf> | --cache <c.cfgm|c.ctmk>) [--top-tokens <K>] [--max-decoded-bytes <B>] [--json]\n  \
           cfg-token-mask trace   [--vocab <tokenizer.json> | --synthetic-vocab <N>] (--schema <s.json> | --ebnf <g.ebnf> | --cache <c.cfgm|c.ctmk>) (--input <file|-> | --tokens <id,...>) [--stream | --json | --verbose] [--top-tokens <K>] [--max-decoded-bytes <B>]\n  \
           cfg-token-mask conformance --suite <suite.json> [--json]\n  \
           cfg-token-mask bench   (--vocab <tokenizer.json> | --synthetic-vocab <N>) [--schema <s.json> | --ebnf <g.ebnf>] [--steps <N>] [--seed <S>] [--speculative] [--max-p50-us <FLOAT>] [--json]",
        env!("CARGO_PKG_VERSION")
    );
}

pub(crate) fn parse_usize_flag(arg: Option<&String>, name: &str) -> Result<usize, (i32, String)> {
    arg.ok_or_else(|| (2, format!("missing value for {name}")))?
        .parse::<usize>()
        .map_err(|_| (2, format!("invalid integer for {name}")))
}

pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub(crate) fn format_token_repr(bytes: &[u8], is_eos: bool) -> String {
    if is_eos {
        return "<EOS>".to_string();
    }
    if let Ok(s) = std::str::from_utf8(bytes) {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for ch in s.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 || c == '\x7F' => {
                    use std::fmt::Write as _;
                    let _ = write!(&mut out, "\\u{:04x}", c as u32);
                }
                c => out.push(c),
            }
        }
        out.push('"');
        out
    } else {
        let mut out = String::from("b\"");
        for &b in bytes {
            use std::fmt::Write as _;
            if (0x20..=0x7E).contains(&b) && b != b'"' && b != b'\\' {
                out.push(b as char);
            } else {
                let _ = write!(&mut out, "\\x{b:02x}");
            }
        }
        out.push('"');
        out
    }
}

pub(crate) enum GrammarSource<'a> {
    Schema(&'a str),
    Ebnf(&'a str),
    Cache(&'a str),
}

pub(crate) struct LoadedGrammar {
    pub vocab: VocabIndex,
    pub grammar: CompiledGrammar,
    pub schema_stats: Option<SchemaLoweringStats>,
}

fn load_vocab_opt(
    vocab_path: Option<&str>,
    synthetic: Option<usize>,
) -> Result<Option<VocabIndex>, (i32, String)> {
    match (vocab_path, synthetic) {
        (Some(p), None) => {
            let raw = fs::read(p).map_err(|e| (2, format!("read vocab '{p}': {e}")))?;
            VocabIndex::from_hf_tokenizer_json(&raw)
                .map(Some)
                .map_err(|e| (2, e.to_string()))
        }
        (None, Some(n)) => VocabIndex::synthetic_bpe(n)
            .map(Some)
            .map_err(|e| (2, e.to_string())),
        (None, None) => Ok(None),
        (Some(_), Some(_)) => Err((
            2,
            "specify at most one of --vocab <path> or --synthetic-vocab <N>".into(),
        )),
    }
}

fn load_vocab(
    vocab_path: Option<&str>,
    synthetic: Option<usize>,
) -> Result<VocabIndex, (i32, String)> {
    load_vocab_opt(vocab_path, synthetic)?.ok_or_else(|| {
        (
            2,
            "specify exactly one of --vocab <path> or --synthetic-vocab <N>".into(),
        )
    })
}

pub(crate) fn load_grammar_source(
    vocab_path: Option<&str>,
    synthetic: Option<usize>,
    source: GrammarSource<'_>,
    lim: CompileLimits,
    max_decoded_bytes: usize,
) -> Result<LoadedGrammar, (i32, String)> {
    match source {
        GrammarSource::Schema(sp) => {
            let vocab = load_vocab(vocab_path, synthetic)?;
            let txt = fs::read_to_string(sp).map_err(|e| (2, format!("read '{sp}': {e}")))?;
            let (grammar, stats) =
                CompiledGrammar::compile_json_schema_with_stats(&txt, &vocab, lim)
                    .map_err(|e| (2, e.to_string()))?;
            Ok(LoadedGrammar {
                vocab,
                grammar,
                schema_stats: Some(stats),
            })
        }
        GrammarSource::Ebnf(ep) => {
            let vocab = load_vocab(vocab_path, synthetic)?;
            let txt = fs::read_to_string(ep).map_err(|e| (2, format!("read '{ep}': {e}")))?;
            let grammar =
                CompiledGrammar::compile_ebnf(&txt, &vocab, lim).map_err(|e| (2, e.to_string()))?;
            Ok(LoadedGrammar {
                vocab,
                grammar,
                schema_stats: None,
            })
        }
        GrammarSource::Cache(cp) => {
            let raw = fs::read(cp).map_err(|e| (2, format!("read '{cp}': {e}")))?;
            let vocab_opt = load_vocab_opt(vocab_path, synthetic)?;
            if raw.starts_with(b"CFGM") {
                match vocab_opt {
                    Some(vocab) => {
                        let grammar = CompiledGrammar::from_cfgm_bytes_with_vocab_and_budget(
                            &raw,
                            &vocab,
                            None,
                            max_decoded_bytes,
                        )
                        .map_err(|e| (2, e.to_string()))?;
                        Ok(LoadedGrammar {
                            vocab,
                            grammar,
                            schema_stats: None,
                        })
                    }
                    None => {
                        let art = CompiledArtifact::from_cfgm_bytes_with_budget(
                            &raw,
                            None,
                            None,
                            max_decoded_bytes,
                        )
                        .map_err(|e| (2, e.to_string()))?;
                        Ok(LoadedGrammar {
                            vocab: art.vocab,
                            grammar: art.grammar,
                            schema_stats: None,
                        })
                    }
                }
            } else if raw.starts_with(b"CTMK") {
                let vocab = vocab_opt.ok_or_else(|| {
                    (
                        2,
                        "loading CTMK cache requires --vocab <path> or --synthetic-vocab <N>"
                            .into(),
                    )
                })?;
                let grammar = CompiledGrammar::from_cache_bytes(&raw, vocab.sha256())
                    .map_err(|e| (2, e.to_string()))?;
                Ok(LoadedGrammar {
                    vocab,
                    grammar,
                    schema_stats: None,
                })
            } else {
                Err((2, "cache magic mismatch (expected CTMK or CFGM)".into()))
            }
        }
    }
}

fn cmd_compile(args: &[String]) -> Result<i32, (i32, String)> {
    let mut vocab_p = None;
    let mut synth = None;
    let mut schema_p = None;
    let mut ebnf_p = None;
    let mut out_p = None;
    let mut format_opt: Option<&str> = None;
    let mut max_decoded_bytes: Option<usize> = None;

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
            "-o" | "--output" => {
                i += 1;
                out_p = args.get(i).map(String::as_str);
            }
            "--format" => {
                i += 1;
                format_opt = args.get(i).map(String::as_str);
            }
            "--max-decoded-bytes" => {
                i += 1;
                max_decoded_bytes = Some(parse_usize_flag(args.get(i), "--max-decoded-bytes")?);
            }
            flag => return Err((2, format!("unknown flag '{flag}'"))),
        }
        i += 1;
    }
    let out = out_p.ok_or_else(|| (2, "missing -o <out.cfgm|out.ctmk>".to_string()))?;
    let format = match format_opt {
        Some("cfgm") => "cfgm",
        Some("ctmk") => "ctmk",
        Some(other) => {
            return Err((
                2,
                format!("unsupported --format '{other}' (expected 'cfgm' or 'ctmk')"),
            ))
        }
        None => {
            if out.ends_with(".cfgm") {
                "cfgm"
            } else {
                "ctmk"
            }
        }
    };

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

    let bytes = if format == "cfgm" {
        match max_decoded_bytes {
            Some(budget) => grammar
                .to_cfgm_bytes_with_budget(&vocab, budget)
                .map_err(|e| (2, e.to_string()))?,
            None => grammar
                .to_cfgm_bytes(&vocab)
                .map_err(|e| (2, e.to_string()))?,
        }
    } else {
        let budget = max_decoded_bytes.unwrap_or(DEFAULT_MAX_CFGM_DECODED_BYTES);
        grammar
            .try_to_cache_bytes(budget)
            .map_err(|e| (2, e.to_string()))?
    };

    fs::write(out, &bytes).map_err(|e| (2, format!("write '{out}': {e}")))?;
    Ok(0)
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
    let (mut steps, mut seed, mut emit_json, mut speculative) = (10_000usize, 42u64, false, false);
    let mut max_p50_us: Option<f64> = None;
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
            "--steps" => {
                i += 1;
                steps = parse_usize_flag(args.get(i), "--steps")?;
            }
            "--seed" => {
                i += 1;
                seed = args
                    .get(i)
                    .ok_or((2, "missing seed".into()))?
                    .parse()
                    .map_err(|_| (2, "bad seed".into()))?;
            }
            "--max-p50-us" => {
                i += 1;
                let v: f64 = args
                    .get(i)
                    .ok_or((2, "missing value for --max-p50-us".into()))?
                    .parse()
                    .map_err(|_| (2, "invalid float for --max-p50-us".into()))?;
                if !v.is_finite() || v <= 0.0 {
                    return Err((2, "--max-p50-us must be a finite positive float".into()));
                }
                max_p50_us = Some(v);
            }
            "--speculative" => speculative = true,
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
        speculative,
        max_p50_us,
        CompileLimits::default(),
    )
}
