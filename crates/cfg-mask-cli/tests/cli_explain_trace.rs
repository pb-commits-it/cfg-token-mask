#![forbid(unsafe_code)]

//! Integration tests for CLI `explain`, streaming `trace` (`--input -`, `--stream`, `--json`,
//! `--tokens`, `--verbose`, `--top-tokens`), and `.cfgm` v1 / `CTMK` auto-detection.

use serde_json::Value;
use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_cfg-token-mask")
}

fn temp_test_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("ctmk-cli-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn cli_explain_reports_schema_stats_conflict_hotspots_and_compile_errors() {
    let dir = temp_test_dir("explain");
    let schema_path = dir.join("rich_schema.json");
    let wide_schema_path = dir.join("wide_schema.json");
    let ambig_ebnf_path = dir.join("ambig.ebnf");
    let bad_schema_path = dir.join("bad.json");

    fs::write(
        &schema_path,
        r#"{
          "type": "object",
          "properties": {
            "id": { "type": "integer", "minimum": 1, "maximum": 100, "multipleOf": 5 },
            "tag": { "type": "string", "pattern": "^[a-z]{2,4}$", "minLength": 2, "maxLength": 4 },
            "choice": { "oneOf": [{ "const": "a" }, { "type": "string", "maxLength": 2 }] }
          },
          "required": ["id", "tag", "choice"],
          "additionalProperties": false
        }"#,
    )
    .unwrap();

    // 12-property schema exercises ordered-object lowering stats.
    let mut wide_props = serde_json::Map::new();
    for i in 0..12 {
        wide_props.insert(format!("p{i:02}"), serde_json::json!({ "type": "integer" }));
    }
    fs::write(
        &wide_schema_path,
        serde_json::json!({
            "type": "object",
            "properties": wide_props,
            "additionalProperties": false
        })
        .to_string(),
    )
    .unwrap();

    // Overlapping call rules produce non-empty conflict_hotspots.
    fs::write(
        &ambig_ebnf_path,
        r#"
          root ::= left | right ;
          left ::= "a" "b" ;
          right ::= "a" "c" ;
        "#,
    )
    .unwrap();

    fs::write(
        &bad_schema_path,
        r#"{"oneOf":[{"required":["a"]},{"required":["b"]}]}"#,
    )
    .unwrap();

    // 1. JSON explain on rich schema
    let out_json = Command::new(bin())
        .args([
            "explain",
            "--synthetic-vocab",
            "512",
            "--schema",
            schema_path.to_str().unwrap(),
            "--top-tokens",
            "6",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        out_json.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out_json.stderr)
    );
    let doc: Value = serde_json::from_slice(&out_json.stdout).unwrap();
    assert_eq!(doc["ok"], Value::Bool(true));
    assert!(doc["num_pda_states"].as_u64().unwrap() > 0);
    assert!(doc["unique_bitset_rows"].as_u64().unwrap() > 0);
    assert_eq!(doc["schema_stats"]["subset_objects"], Value::from(1));
    assert_eq!(doc["schema_stats"]["ordered_objects"], Value::from(0));
    assert_eq!(
        doc["schema_stats"]["numeric_constrained_fields"],
        Value::from(1)
    );
    assert!(
        doc["schema_stats"]["string_constrained_fields"]
            .as_u64()
            .unwrap()
            >= 2
    );
    assert_eq!(doc["schema_stats"]["one_of_count"], Value::from(1));
    assert!(!doc["schema_stats"]["one_of_modes"]
        .as_array()
        .unwrap()
        .is_empty());
    assert!(doc["initial_state"]["allowed_count"].as_u64().unwrap() > 0);
    assert!(
        doc["initial_state"]["allowed_sample"]
            .as_array()
            .unwrap()
            .len()
            <= 6
    );

    // 2. Human explain on 12-property ordered schema
    let out_human = Command::new(bin())
        .args([
            "explain",
            "--synthetic-vocab",
            "512",
            "--schema",
            wide_schema_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out_human.status.code(), Some(0));
    let human_txt = String::from_utf8_lossy(&out_human.stdout);
    assert!(
        human_txt.contains("PDA states:"),
        "human output: {human_txt}"
    );
    assert!(
        human_txt.contains("ordered_objects=1"),
        "human output: {human_txt}"
    );

    // 3. Ambiguous EBNF surfaces conflict_hotspots
    let out_ambig = Command::new(bin())
        .args([
            "explain",
            "--synthetic-vocab",
            "512",
            "--ebnf",
            ambig_ebnf_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out_ambig.status.code(), Some(0));
    let ambig_doc: Value = serde_json::from_slice(&out_ambig.stdout).unwrap();
    assert!(
        !ambig_doc["conflict_hotspots"]
            .as_array()
            .unwrap()
            .is_empty(),
        "expected non-empty conflict_hotspots for overlapping call grammar: {ambig_doc}"
    );
    assert!(
        ambig_doc["conflict_hotspots"][0]["overlapping_first_bytes"]
            .as_u64()
            .unwrap()
            >= 1
    );

    // 4. Invalid/unprovably disjoint oneOf emits structured diagnostic JSON and exits 2
    let out_bad = Command::new(bin())
        .args([
            "explain",
            "--synthetic-vocab",
            "512",
            "--schema",
            bad_schema_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out_bad.status.code(), Some(2));
    let bad_doc: Value = serde_json::from_slice(&out_bad.stdout).unwrap();
    assert_eq!(bad_doc["ok"], Value::Bool(false));
    assert!(bad_doc["error"].as_str().unwrap().contains("oneOf"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_trace_streaming_stdin_ndjson_tokens_and_rejection_hints() {
    let dir = temp_test_dir("trace-stream");
    let schema_path = dir.join("schema.json");
    let cfgm_path = dir.join("grammar.cfgm");
    fs::write(
        &schema_path,
        r#"{"type":"object","properties":{"id":{"type":"integer","minimum":0,"maximum":99}},"required":["id"],"additionalProperties":false}"#,
    )
    .unwrap();

    // Compile to .cfgm v1 (auto-inferred from extension)
    let st_comp = Command::new(bin())
        .args([
            "compile",
            "--synthetic-vocab",
            "512",
            "--schema",
            schema_path.to_str().unwrap(),
            "-o",
            cfgm_path.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert_eq!(st_comp.code(), Some(0));
    let raw_cfgm = fs::read(&cfgm_path).unwrap();
    assert_eq!(&raw_cfgm[0..4], b"CFGM");

    // 1. Streaming NDJSON trace from stdin (`--input - --stream`) against standalone `.cfgm` (no --vocab!)
    let mut child = Command::new(bin())
        .args([
            "trace",
            "--cache",
            cfgm_path.to_str().unwrap(),
            "--input",
            "-",
            "--stream",
            "--top-tokens",
            "4",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(br#"{"id":42}"#)
        .unwrap();
    let out_stream = child.wait_with_output().unwrap();
    assert_eq!(
        out_stream.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out_stream.stderr)
    );
    let lines: Vec<&str> = std::str::from_utf8(&out_stream.stdout)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .collect();
    assert!(
        lines.len() >= 10,
        "expected per-byte + EOS NDJSON lines, got {}",
        lines.len()
    );
    for line in &lines {
        let ev: Value = serde_json::from_str(line).expect("each NDJSON line must be valid JSON");
        assert!(ev.get("step").is_some());
        assert!(ev.get("allowed_count").is_some());
    }
    let last_ev: Value = serde_json::from_str(lines.last().unwrap()).unwrap();
    assert_eq!(last_ev["accepted"], Value::Bool(true));
    assert_eq!(last_ev["eos"], Value::Bool(true));

    // 2. Rejection trace with `--input - --json` reports exact failure offset and allowed sample
    let mut child_bad = Command::new(bin())
        .args([
            "trace",
            "--synthetic-vocab",
            "512",
            "--cache",
            cfgm_path.to_str().unwrap(),
            "--input",
            "-",
            "--json",
            "--top-tokens",
            "5",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child_bad
        .stdin
        .as_mut()
        .unwrap()
        .write_all(br#"{"id":"x"}"#)
        .unwrap();
    let out_bad = child_bad.wait_with_output().unwrap();
    assert_eq!(out_bad.status.code(), Some(1));
    let bad_doc: Value = serde_json::from_slice(&out_bad.stdout).unwrap();
    assert_eq!(bad_doc["accepted"], Value::Bool(false));
    assert_eq!(bad_doc["rejection"]["offset"], Value::from(6)); // byte '"' at index 6
    assert!(
        !bad_doc["rejection"]["expected_sample"]
            .as_array()
            .unwrap()
            .is_empty(),
        "rejection must include non-empty expected_sample: {bad_doc}"
    );

    // 3. Explicit `--tokens <id,id,...>` trace accepts valid byte-token sequence + EOS
    let mut tok_ids: Vec<String> =
        br#"{"id":7}"#.iter().map(|&b| (1 + b as u32).to_string()).collect();
    tok_ids.push("0".to_string()); // EOS
    let tok_arg = tok_ids.join(",");
    let out_toks = Command::new(bin())
        .args([
            "trace",
            "--cache",
            cfgm_path.to_str().unwrap(),
            "--tokens",
            &tok_arg,
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out_toks.status.code(), Some(0));
    let tok_doc: Value = serde_json::from_slice(&out_toks.stdout).unwrap();
    assert_eq!(tok_doc["accepted"], Value::Bool(true));

    // 4. Explain on standalone `.cfgm` works without --vocab, and tight --max-decoded-bytes exits 2
    let out_exp_cfgm = Command::new(bin())
        .args(["explain", "--cache", cfgm_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(out_exp_cfgm.status.code(), Some(0));
    let exp_doc: Value = serde_json::from_slice(&out_exp_cfgm.stdout).unwrap();
    assert_eq!(exp_doc["ok"], Value::Bool(true));

    let out_budget = Command::new(bin())
        .args([
            "explain",
            "--cache",
            cfgm_path.to_str().unwrap(),
            "--max-decoded-bytes",
            "64",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out_budget.status.code(), Some(2));

    // 5. Crafted .cfgm with valid CRC-32C and section offset past EOF must exit 2 (never panic/101)
    let mut crafted_cfgm = fs::read(&cfgm_path).unwrap();
    crafted_cfgm[132..140].copy_from_slice(&1_048_576u64.to_le_bytes());
    let crc32c = |data: &[u8]| -> u32 {
        let mut crc = !0u32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = 0u32.wrapping_sub(crc & 1);
                crc = (crc >> 1) ^ (0x82F6_3B78 & mask);
            }
        }
        !crc
    };
    let pcrc = crc32c(&crafted_cfgm[128..]);
    crafted_cfgm[120..124].copy_from_slice(&pcrc.to_le_bytes());
    let hcrc = crc32c(&crafted_cfgm[0..124]);
    crafted_cfgm[124..128].copy_from_slice(&hcrc.to_le_bytes());
    let crafted_path = dir.join("past_eof.cfgm");
    fs::write(&crafted_path, &crafted_cfgm).unwrap();

    let out_exp_oob = Command::new(bin())
        .args([
            "explain",
            "--cache",
            crafted_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out_exp_oob.status.code(), Some(2));

    let mut child_oob = Command::new(bin())
        .args([
            "trace",
            "--cache",
            crafted_path.to_str().unwrap(),
            "--input",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child_oob.stdin.as_mut().unwrap().write_all(b"{}").unwrap();
    let out_tr_oob = child_oob.wait_with_output().unwrap();
    assert_eq!(out_tr_oob.status.code(), Some(2));

    let _ = fs::remove_dir_all(&dir);
}
