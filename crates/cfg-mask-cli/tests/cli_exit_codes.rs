//! Integration tests for `cfg-token-mask` CLI subcommands and exit-code contract (`0`, `1`, `2`).

use std::fs;
use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_cfg-token-mask")
}

#[test]
fn cli_compile_trace_and_exit_codes_0_1_2() {
    let dir = std::env::temp_dir().join(format!("ctmk-cli-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let schema_path = dir.join("schema.json");
    let bad_schema_path = dir.join("bad_schema.json");
    let cache_path = dir.join("out.ctmk");
    let valid_input = dir.join("valid.json");
    let invalid_input = dir.join("invalid.json");

    fs::write(
        &schema_path,
        r#"{"type":"object","properties":{"k":{"type":"integer"}},"required":["k"],"additionalProperties":false}"#,
    )
    .unwrap();
    fs::write(&bad_schema_path, r#"{"type":"not_a_real_type"}"#).unwrap();
    fs::write(&valid_input, br#"{"k": 123}"#).unwrap();
    fs::write(&invalid_input, br#"{"k": "wrong"}"#).unwrap();

    // 1. Invalid schema -> exit code 2
    let st_bad = Command::new(bin())
        .args([
            "compile",
            "--synthetic-vocab",
            "512",
            "--schema",
            bad_schema_path.to_str().unwrap(),
            "-o",
            cache_path.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert_eq!(st_bad.code(), Some(2));

    // 2. Valid compile -> exit code 0
    let st_ok = Command::new(bin())
        .args([
            "compile",
            "--synthetic-vocab",
            "512",
            "--schema",
            schema_path.to_str().unwrap(),
            "-o",
            cache_path.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert_eq!(st_ok.code(), Some(0));
    assert!(cache_path.exists());

    // 3. Valid trace against compiled CTMK\x01 cache -> exit code 0
    let tr_ok = Command::new(bin())
        .args([
            "trace",
            "--synthetic-vocab",
            "512",
            "--cache",
            cache_path.to_str().unwrap(),
            "--input",
            valid_input.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert_eq!(tr_ok.code(), Some(0));

    // 4. Invalid trace against compiled CTMK\x01 cache -> exit code 1
    let tr_reject = Command::new(bin())
        .args([
            "trace",
            "--synthetic-vocab",
            "512",
            "--cache",
            cache_path.to_str().unwrap(),
            "--input",
            invalid_input.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert_eq!(tr_reject.code(), Some(1));
    assert_eq!(&fs::read(&cache_path).unwrap()[0..4], b"CTMK");

    // 5. Compile to .cfgm v1 (auto-inferred) and auto-detect CFGM magic in trace
    let cfgm_path = dir.join("out.cfgm");
    let st_cfgm = Command::new(bin())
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
    assert_eq!(st_cfgm.code(), Some(0));
    assert_eq!(&fs::read(&cfgm_path).unwrap()[0..4], b"CFGM");

    let tr_cfgm_ok = Command::new(bin())
        .args([
            "trace",
            "--synthetic-vocab",
            "512",
            "--cache",
            cfgm_path.to_str().unwrap(),
            "--input",
            valid_input.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert_eq!(tr_cfgm_ok.code(), Some(0));

    let tr_cfgm_reject = Command::new(bin())
        .args([
            "trace",
            "--synthetic-vocab",
            "512",
            "--cache",
            cfgm_path.to_str().unwrap(),
            "--input",
            invalid_input.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert_eq!(tr_cfgm_reject.code(), Some(1));

    let _ = fs::remove_dir_all(&dir);
}
