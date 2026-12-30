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
