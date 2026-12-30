//! HuggingFace `tokenizer.json` decoder (ByteLevel, ByteFallback/Metaspace, and raw UTF-8).

use crate::errors::VocabError;
use serde_json::Value;

/// Build GPT-2 / Llama-3 / Qwen `ByteLevel` unicode-codepoint -> raw byte inverse lookup.
fn gpt2_unicode_to_byte(ch: char) -> Option<u8> {
    let u = ch as u32;
    if (0x21..=0x7E).contains(&u) || (0xA1..=0xAC).contains(&u) || (0xAE..=0xFF).contains(&u) {
        return Some(u as u8);
    }
    if (0x100..=0x143).contains(&u) {
        let mut idx = 0u32;
        for b in 0u16..=255 {
            let direct = (0x21..=0x7E).contains(&b)
                || (0xA1..=0xAC).contains(&b)
                || (0xAE..=0xFF).contains(&b);
            if !direct {
                if 0x100 + idx == u {
                    return Some(b as u8);
                }
                idx += 1;
            }
        }
    }
    None
}

fn detect_mode(root: &Value) -> (&'static str, bool) {
    let dec = root
        .get("decoder")
        .map(Value::to_string)
        .unwrap_or_default();
    let pre = root
        .get("pre_tokenizer")
        .map(Value::to_string)
        .unwrap_or_default();
    let has_byte_level = dec.contains("ByteLevel") || pre.contains("ByteLevel");
    let has_byte_fallback = dec.contains("ByteFallback") || pre.contains("ByteFallback");
    let has_metaspace = dec.contains("Metaspace") || pre.contains("Metaspace");
    if has_byte_level {
        ("byte_level", false)
    } else if has_byte_fallback || has_metaspace {
        ("sentencepiece", has_metaspace)
    } else {
        ("raw", false)
    }
}

fn decode_token_str(tok: &str, mode: &str, metaspace: bool) -> Vec<u8> {
    match mode {
        "byte_level" => {
            let mut out = Vec::with_capacity(tok.len());
            for ch in tok.chars() {
                if let Some(b) = gpt2_unicode_to_byte(ch) {
                    out.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
            out
        }
        "sentencepiece" => {
            if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                    return vec![b];
                }
            }
            if metaspace && tok.contains('\u{2581}') {
                return tok.replace('\u{2581}', " ").into_bytes();
            }
            tok.as_bytes().to_vec()
        }
        _ => tok.as_bytes().to_vec(),
    }
}

pub(crate) fn parse_hf_tokenizer_json(
    raw_bytes: &[u8],
    eos_override: Option<u32>,
) -> Result<(Vec<Vec<u8>>, u32), VocabError> {
    let root: Value = serde_json::from_slice(raw_bytes)
        .map_err(|e| VocabError::InvalidTokenizerJson(e.to_string()))?;
    let vocab_obj = root
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(Value::as_object)
        .ok_or_else(|| VocabError::InvalidTokenizerJson("missing model.vocab object".into()))?;

    let (mode, metaspace) = detect_mode(&root);
    let mut max_id: Option<usize> = None;
    for v in vocab_obj.values() {
        let raw_id = v
            .as_u64()
            .ok_or_else(|| VocabError::InvalidTokenizerJson("non-integer token id".into()))?;
        if raw_id >= 2_000_000 {
            return Err(VocabError::InvalidTokenizerJson(
                "token id gap exceeds 2M".into(),
            ));
        }
        let id = raw_id as usize;
        max_id = Some(max_id.map_or(id, |m| m.max(id)));
    }
    let added = root.get("added_tokens").and_then(Value::as_array);
    if let Some(arr) = added {
        for item in arr {
            if let Some(raw_id) = item.get("id").and_then(Value::as_u64) {
                if raw_id >= 2_000_000 {
                    return Err(VocabError::InvalidTokenizerJson(
                        "token id gap exceeds 2M".into(),
                    ));
                }
                let idx = raw_id as usize;
                max_id = Some(max_id.map_or(idx, |m| m.max(idx)));
            }
        }
    }
    let total = max_id
        .ok_or(VocabError::EmptyVocabulary)?
        .checked_add(1)
        .ok_or_else(|| VocabError::InvalidTokenizerJson("token id overflow".into()))?;
    if total > 2_000_000 {
        return Err(VocabError::InvalidTokenizerJson(
            "token id gap exceeds 2M".into(),
        ));
    }
    let mut tokens = vec![Vec::new(); total];
    for (tok_str, id_val) in vocab_obj {
        let id = id_val.as_u64().unwrap_or(0) as usize;
        tokens[id] = decode_token_str(tok_str, mode, metaspace);
    }

    let mut detected_eos: Option<u32> = None;
    if let Some(arr) = added {
        for item in arr {
            let Some(id) = item.get("id").and_then(Value::as_u64) else {
                continue;
            };
            let content = item.get("content").and_then(Value::as_str).unwrap_or("");
            let special = item
                .get("special")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if special {
                tokens[id as usize] = Vec::new();
                if matches!(
                    content,
                    "</s>" | "<|endoftext|>" | "<|eot_id|>" | "<eos>" | "<|im_end|>"
                ) && detected_eos.is_none()
                {
                    detected_eos = Some(id as u32);
                }
            } else {
                tokens[id as usize] = content.as_bytes().to_vec();
            }
        }
    }
    if detected_eos.is_none() {
        for cand in ["</s>", "<|endoftext|>", "<|eot_id|>", "<eos>"] {
            if let Some(id) = vocab_obj.get(cand).and_then(Value::as_u64) {
                detected_eos = Some(id as u32);
                break;
            }
        }
    }
    let eos = eos_override.or(detected_eos).unwrap_or((total - 1) as u32);
    Ok((tokens, eos))
}
