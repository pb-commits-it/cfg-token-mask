#![forbid(unsafe_code)]

//! Repository hygiene checks covering local-only verification posture,
//! test naming conventions, and self-contained SVG assets.

use std::fs;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("resolve repository root")
}

fn collect_files_with_extensions(dir: &Path, exts: &[&str], out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("failed to read directory {}: {e}", dir.display()));
    for entry in entries {
        let entry = entry.expect("read dir entry");
        let path = entry.path();
        if path.is_dir() {
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if matches!(
                name,
                ".git" | ".venv" | "target" | "dist" | "__pycache__" | ".pytest_cache"
            ) {
                continue;
            }
            collect_files_with_extensions(&path, exts, out);
        } else if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            if exts.contains(&ext) {
                out.push(path);
            }
        }
    }
}

fn collect_test_sources(root: &Path) -> Vec<PathBuf> {
    let self_path = root
        .join("tests/repo_hygiene.rs")
        .canonicalize()
        .expect("canonicalize tests/repo_hygiene.rs");
    let mut files = Vec::new();
    for rel in ["tests", "python/tests", "crates/cfg-mask-cli/tests"] {
        let dir = root.join(rel);
        assert!(dir.is_dir(), "expected test directory {}", dir.display());
        collect_files_with_extensions(&dir, &["rs", "py"], &mut files);
    }
    files.retain(|p| p.canonicalize().ok().as_ref() != Some(&self_path));
    files.sort();
    assert!(!files.is_empty(), "expected at least one test source file");
    files
}

fn collect_svg_assets(root: &Path) -> Vec<PathBuf> {
    let assets_dir = root.join("assets");
    assert!(
        assets_dir.is_dir(),
        "expected assets directory {}",
        assets_dir.display()
    );
    let mut svgs = Vec::new();
    collect_files_with_extensions(&assets_dir, &["svg"], &mut svgs);
    svgs.sort();
    assert!(
        !svgs.is_empty(),
        "expected at least one SVG asset in {}",
        assets_dir.display()
    );
    svgs
}

fn contains_standalone_word(line: &str, word: &str) -> bool {
    let bytes = line.as_bytes();
    let needle = word.as_bytes();
    if needle.is_empty() || bytes.len() < needle.len() {
        return false;
    }
    let is_ident_byte = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut pos = 0;
    while let Some(rel) = line[pos..].find(word) {
        let start = pos + rel;
        let end = start + needle.len();
        let left_ok = start == 0 || !is_ident_byte(bytes[start - 1]);
        let right_ok = end == bytes.len() || !is_ident_byte(bytes[end]);
        if left_ok && right_ok {
            return true;
        }
        pos = end;
    }
    false
}

fn contains_numbered_slice_label(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let needle = "slice";
    let is_ident_byte = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut pos = 0;
    while let Some(rel) = lower[pos..].find(needle) {
        let start = pos + rel;
        let after = start + needle.len();
        let left_ok = start == 0 || !is_ident_byte(bytes[start - 1]);
        if left_ok && after < bytes.len() && bytes[after].is_ascii_whitespace() {
            let mut idx = after;
            while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
                idx += 1;
            }
            if idx < bytes.len() && bytes[idx].is_ascii_digit() {
                return true;
            }
        }
        pos = after;
    }
    false
}

fn has_finding_id_prefix(ident: &str) -> bool {
    let bytes = ident.as_bytes();
    if bytes.len() < 3 {
        return false;
    }
    let lead = bytes[0].to_ascii_lowercase();
    if !matches!(lead, b'b' | b'f' | b'h' | b'm' | b'c' | b'r' | b's' | b'l') {
        return false;
    }
    let mut i = 1;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    i > 1 && i < bytes.len() && bytes[i] == b'_'
}

fn extract_decl_ident<'a>(line: &'a str, keyword: &str) -> Option<&'a str> {
    let trimmed = line.trim_start();
    let rest = if keyword == "fn" {
        let after_vis = trimmed
            .strip_prefix("pub ")
            .or_else(|| trimmed.strip_prefix("pub(crate) "))
            .unwrap_or(trimmed);
        let after_async = after_vis.strip_prefix("async ").unwrap_or(after_vis);
        after_async.strip_prefix("fn ")?
    } else {
        let after_async = trimmed.strip_prefix("async ").unwrap_or(trimmed);
        after_async.strip_prefix("def ")?
    };
    let rest = rest.trim_start();
    let ident_len = rest
        .bytes()
        .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
        .count();
    if ident_len == 0 {
        return None;
    }
    let after_ident = rest[ident_len..].trim_start();
    if after_ident.starts_with('(') || (keyword == "fn" && after_ident.starts_with('<')) {
        Some(&rest[..ident_len])
    } else {
        None
    }
}

fn is_allowed_svg_xmlns(lower: &str, url_start: usize) -> bool {
    const SVG_NS: &str = "http://www.w3.org/2000/svg";
    let Some(rest) = lower.get(url_start..) else {
        return false;
    };
    if !rest.starts_with(SVG_NS) {
        return false;
    }
    let after = rest.as_bytes().get(SVG_NS.len()).copied();
    let prefix = &lower[..url_start];
    (prefix.ends_with("xmlns=\"") && after == Some(b'"'))
        || (prefix.ends_with("xmlns='") && after == Some(b'\''))
}

#[test]
fn no_github_actions_directory_exists() {
    let root = repo_root();
    let github_dir = root.join(".github");
    assert!(
        !github_dir.exists() && github_dir.symlink_metadata().is_err(),
        "unexpected .github directory present at {}",
        github_dir.display()
    );
}

#[test]
fn no_hosted_ci_claims_in_public_docs_or_scripts() {
    let root = repo_root();
    let mut targets = vec![
        root.join("README.md"),
        root.join("benchmarks/optional_gpu_decode.py"),
        root.join("scripts/verify.sh"),
    ];
    targets.extend(collect_svg_assets(&root));

    let mut violations = Vec::new();
    for path in targets {
        let rel = path.strip_prefix(&root).unwrap_or(&path);
        let text = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        for (idx, line) in text.lines().enumerate() {
            let lower = line.to_ascii_lowercase();
            if contains_standalone_word(line, "CI")
                || lower.contains("github actions")
                || lower.contains("actions/checkout")
            {
                violations.push(format!("{}:{}: {}", rel.display(), idx + 1, line.trim()));
            }
        }
    }

    assert!(
        violations.is_empty(),
        "hosted CI references found:\n{}",
        violations.join("\n")
    );
}

#[test]
fn no_slice_plan_or_red_green_residue_in_tests() {
    let root = repo_root();
    let mut violations = Vec::new();
    for path in collect_test_sources(&root) {
        let rel = path.strip_prefix(&root).unwrap_or(&path);
        let text = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        for (idx, line) in text.lines().enumerate() {
            let lower = line.to_ascii_lowercase();
            if contains_numbered_slice_label(line) || lower.contains("red-green") {
                violations.push(format!("{}:{}: {}", rel.display(), idx + 1, line.trim()));
            }
        }
    }

    assert!(
        violations.is_empty(),
        "development process residue found in tests:\n{}",
        violations.join("\n")
    );
}

#[test]
fn no_review_finding_id_prefixes_in_test_names() {
    let root = repo_root();
    let mut violations = Vec::new();
    for path in collect_test_sources(&root) {
        let rel = path.strip_prefix(&root).unwrap_or(&path);
        let is_py = path.extension().and_then(|e| e.to_str()) == Some("py");
        let keyword = if is_py { "def" } else { "fn" };
        let text = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        for (idx, line) in text.lines().enumerate() {
            if let Some(ident) = extract_decl_ident(line, keyword) {
                let flagged = has_finding_id_prefix(ident)
                    || (is_py
                        && ident
                            .strip_prefix("test_")
                            .is_some_and(has_finding_id_prefix));
                if flagged {
                    violations.push(format!("{}:{}: {ident}", rel.display(), idx + 1));
                }
            }
        }
    }

    assert!(
        violations.is_empty(),
        "internal review-finding ID prefixes found in test names:\n{}",
        violations.join("\n")
    );
}

#[test]
fn svg_assets_have_no_external_urls_or_unlicensed_embedded_fonts() {
    let root = repo_root();
    let assets_dir = root.join("assets");
    let has_ofl_license = fs::read_dir(&assets_dir)
        .expect("read assets directory")
        .filter_map(Result::ok)
        .any(|entry| {
            entry.path().is_file()
                && entry
                    .file_name()
                    .to_str()
                    .is_some_and(|name| name.to_ascii_uppercase().contains("OFL"))
        });

    let mut violations = Vec::new();
    for path in collect_svg_assets(&root) {
        let rel = path.strip_prefix(&root).unwrap_or(&path);
        let text = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let lower = text.to_ascii_lowercase();

        for scheme in ["http://", "https://"] {
            let mut pos = 0;
            while let Some(rel_idx) = lower[pos..].find(scheme) {
                let start = pos + rel_idx;
                if !is_allowed_svg_xmlns(&lower, start) {
                    let snippet: String = text[start..].chars().take(48).collect();
                    violations.push(format!(
                        "{}: disallowed external URL near {:?}",
                        rel.display(),
                        snippet
                    ));
                }
                pos = start + scheme.len();
            }
        }

        for external_tag in ["@import", "<link"] {
            if lower.contains(external_tag) {
                violations.push(format!(
                    "{}: disallowed external resource directive {external_tag}",
                    rel.display()
                ));
            }
        }

        if !has_ofl_license {
            for font_marker in ["@font-face", "woff2", "data:font"] {
                if lower.contains(font_marker) {
                    violations.push(format!(
                        "{}: embedded font marker {font_marker} requires an adjacent OFL license file",
                        rel.display()
                    ));
                }
            }
        }
    }

    assert!(
        violations.is_empty(),
        "SVG asset hygiene violations:\n{}",
        violations.join("\n")
    );
}

fn collect_public_text_files(root: &Path) -> Vec<PathBuf> {
    let self_path = root
        .join("tests/repo_hygiene.rs")
        .canonicalize()
        .expect("canonicalize tests/repo_hygiene.rs");
    let mut files = vec![
        root.join("README.md"),
        root.join("Cargo.toml"),
        root.join("pyproject.toml"),
        root.join("scripts/verify.sh"),
    ];
    for rel in ["crates", "tests", "python", "benches", "benchmarks"] {
        let dir = root.join(rel);
        if dir.is_dir() {
            collect_files_with_extensions(&dir, &["rs", "py", "toml", "json", "sh"], &mut files);
        }
    }
    files.retain(|p| p.canonicalize().ok().as_ref() != Some(&self_path));
    files.sort();
    files.dedup();
    files
}

const fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    let mut i = 0usize;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
        i += 1;
    }
    h
}

/// Numeric FNV-1a hashes of common credential prefix tags (kept hashed so this guard file
/// itself contains zero plaintext or rejoinable secret prefixes).
const CREDENTIAL_SEP_PREFIX_HASHES: &[u64] = &[
    0xD508_6118_FACB_45CE,
    0xD508_4C18_FACB_221F,
    0xD508_6618_FACB_4E4D,
    0xD508_6018_FACB_441B,
    0xD508_5F18_FACB_4268,
    0x944D_C554_558D_B8C6,
    0x944D_D354_558D_D090,
    0x944D_C454_558D_B713,
    0x08D9_3507_B579_2D0B,
    0x08D5_3D07_B575_51CC,
    0x5FAD_66D5_C651_2D5F,
];

const CREDENTIAL_CONTIGUOUS_4B_HASHES: &[u64] = &[
    0x5565_B08B_81DA_D85F,
    0x26C6_588B_F8DE_F3D7,
    0x440F_728B_7808_2ADA,
];

fn line_has_pem_private_key_header(line: &str) -> bool {
    let trimmed = line.trim();
    if let Some(rest) = trimmed.strip_prefix("-----") {
        if let Some(inner) = rest.strip_suffix("-----") {
            return inner.starts_with("BEGIN ") && inner.ends_with("PRIVATE KEY");
        }
    }
    false
}

fn line_has_secret_like_token(line: &str) -> bool {
    let bytes = line.as_bytes();
    let is_tok = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-';
    let mut i = 0usize;
    while i < bytes.len() {
        if !is_tok(bytes[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && is_tok(bytes[i]) {
            i += 1;
        }
        let tok = &bytes[start..i];
        // Contiguous high-length credential tokens (20+ chars starting with known 4-byte prefix).
        if tok.len() >= 20
            && tok
                .iter()
                .all(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
            && CREDENTIAL_CONTIGUOUS_4B_HASHES.contains(&fnv1a_64(&tok[..4]))
        {
            return true;
        }
        // Separator-prefixed credential tokens `<prefix>[_-]<20+ body chars>`.
        for plen in 2..=5 {
            if tok.len() >= plen + 1 + 20
                && matches!(tok[plen], b'_' | b'-')
                && CREDENTIAL_SEP_PREFIX_HASHES.contains(&fnv1a_64(&tok[..plen]))
                && tok[plen + 1..]
                    .iter()
                    .all(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
            {
                return true;
            }
        }
    }

    // Detect split/rejoinable quoted credential prefixes such as `concat!("...", "_...")` or `"..." + "_..."`.
    let mut quotes: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        if bytes[pos] == b'"' {
            let s = pos + 1;
            let mut e = s;
            while e < bytes.len() && bytes[e] != b'"' {
                if bytes[e] == b'\\' && e + 1 < bytes.len() {
                    e += 2;
                } else {
                    e += 1;
                }
            }
            if e < bytes.len() {
                quotes.push((s, e));
                pos = e + 1;
                continue;
            }
        }
        pos += 1;
    }
    for pair in quotes.windows(2) {
        let (s1, e1) = pair[0];
        let (s2, e2) = pair[1];
        if s2.saturating_sub(e1) > 12 {
            continue;
        }
        let lit1 = &bytes[s1..e1];
        let lit2 = &bytes[s2..e2];
        if (2..=5).contains(&lit1.len())
            && CREDENTIAL_SEP_PREFIX_HASHES.contains(&fnv1a_64(lit1))
            && lit2.len() >= 10
            && matches!(lit2[0], b'_' | b'-')
            && lit2[1..]
                .iter()
                .all(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
        {
            return true;
        }
    }
    false
}

#[test]
fn verify_script_enforces_offline_locked_cargo_invocations() {
    let root = repo_root();
    let path = root.join("scripts/verify.sh");
    let text = fs::read_to_string(&path).expect("read scripts/verify.sh");
    assert!(
        text.contains("export LC_ALL=C"),
        "scripts/verify.sh must export LC_ALL=C"
    );
    let mut violations = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        for sub in [
            "cargo clippy ",
            "cargo test ",
            "cargo bench ",
            "cargo run ",
            "cargo build ",
            "cargo +1.85.0 check ",
            "maturin develop ",
        ] {
            if trimmed.contains(sub)
                && !trimmed.contains("--version")
                && (!trimmed.contains("--offline") || !trimmed.contains("--locked"))
            {
                violations.push(format!("scripts/verify.sh:{}: {trimmed}", idx + 1));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "scripts/verify.sh cargo/maturin invocations missing --offline --locked:\n{}",
        violations.join("\n")
    );
}

const AI_ATTRIBUTION_WORD_HASHES: &[u64] = &[
    0x2391_9480_3EDF_98F7,
    0xD4C8_0B5A_1BD0_7E8E,
    0x7F7A_7547_86A6_64B8,
    0x2FFB_778D_FAE5_4384,
    0xA113_D274_5D70_6CE3,
    0xF927_453F_BE62_52EF,
    0xFB4D_9072_43D7_3306,
    0x8A1B_8F4A_0A91_3503,
    0x2524_B426_1996_11B3,
];

fn line_has_ai_attribution(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    if lower.contains("co-authored-by:") {
        return true;
    }
    for phrase in ["generated by ", "generated with ", "authored by "] {
        if let Some(idx) = lower.find(phrase) {
            let after = lower[idx + phrase.len()..].trim_start();
            let word: String = after
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric())
                .collect();
            if !word.is_empty() && AI_ATTRIBUTION_WORD_HASHES.contains(&fnv1a_64(word.as_bytes())) {
                return true;
            }
        }
    }
    false
}

#[test]
fn no_ai_attribution_markers_in_public_sources_or_docs() {
    let root = repo_root();
    let mut violations = Vec::new();
    for path in collect_public_text_files(&root) {
        let rel = path.strip_prefix(&root).unwrap_or(&path);
        let text = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        for (idx, line) in text.lines().enumerate() {
            if line_has_ai_attribution(line) {
                violations.push(format!("{}:{}: {}", rel.display(), idx + 1, line.trim()));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "AI attribution markers found in public files:\n{}",
        violations.join("\n")
    );
}

#[test]
fn no_secret_like_literals_or_private_key_blocks_in_public_files() {
    let root = repo_root();
    let mut violations = Vec::new();
    for path in collect_public_text_files(&root) {
        let rel = path.strip_prefix(&root).unwrap_or(&path);
        let text = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        for (idx, line) in text.lines().enumerate() {
            if line_has_pem_private_key_header(line) || line_has_secret_like_token(line) {
                violations.push(format!(
                    "{}:{}: potential secret-like literal or private-key marker",
                    rel.display(),
                    idx + 1
                ));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "secret-like literals found in public files:\n{}",
        violations.join("\n")
    );
}
