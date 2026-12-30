//! 64-byte-aligned byte radix trie (`VocabIndex`).

use crate::errors::VocabError;
use crate::hf_vocab::parse_hf_tokenizer_json;
pub use crate::utf8_carry::Utf8Carry;
use sha2::{Digest, Sha256};

/// Maximum raw byte length of a single vocabulary token (bounds radix-trie recursion depth).
pub const MAX_TOKEN_BYTES: usize = 512;

/// Exact 64-byte cache-line-aligned compressed byte radix trie node.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct CacheAlignedTrieNode {
    pub prefix_offset: u32,
    pub children_offset: u32,
    pub token_offset: u32,
    pub token_count: u32,
    pub prefix_len: u16,
    pub child_count: u16,
    pub carry_from_root: Utf8Carry,
    pub valid_utf8_prefix: u8,
    pub _reserved: [u8; 39],
}

/// Pre-indexed byte radix trie over `0..V` raw byte BPE tokens.
#[derive(Clone, Debug)]
pub struct VocabIndex {
    tokens: Vec<Vec<u8>>,
    eos_token_id: u32,
    sha256: [u8; 32],
    nodes: Vec<CacheAlignedTrieNode>,
    prefix_bytes: Vec<u8>,
    child_bytes: Vec<u8>,
    child_targets: Vec<u32>,
    leaf_tokens: Vec<u32>,
}

impl VocabIndex {
    pub fn from_byte_tokens(tokens: &[Vec<u8>], eos_token_id: u32) -> Result<Self, VocabError> {
        if tokens.is_empty() {
            return Err(VocabError::EmptyVocabulary);
        }
        if tokens.len() > u32::MAX as usize {
            return Err(VocabError::TooManyTokens {
                count: tokens.len(),
            });
        }
        if eos_token_id as usize >= tokens.len() {
            return Err(VocabError::InvalidEosToken {
                eos_token_id,
                vocab_size: tokens.len(),
            });
        }

        let mut hasher = Sha256::new();
        hasher.update((tokens.len() as u64).to_le_bytes());
        hasher.update(eos_token_id.to_le_bytes());
        for (idx, t) in tokens.iter().enumerate() {
            if t.len() > MAX_TOKEN_BYTES {
                return Err(VocabError::TokenTooLong {
                    token_id: idx as u32,
                    len: t.len(),
                    limit: MAX_TOKEN_BYTES,
                });
            }
            hasher.update((t.len() as u32).to_le_bytes());
            hasher.update(t);
        }
        let sha256: [u8; 32] = hasher.finalize().into();

        let mut entries: Vec<(&[u8], u32)> = tokens
            .iter()
            .enumerate()
            .filter_map(|(i, b)| {
                let id = i as u32;
                (id != eos_token_id && !b.is_empty()).then_some((b.as_slice(), id))
            })
            .collect();
        entries.sort_unstable_by(|a, b| a.0.cmp(b.0).then(a.1.cmp(&b.1)));

        let mut builder = TrieBuilder::default();
        builder.build_range(&entries, 0, false, Utf8Carry::complete(), true);

        Ok(Self {
            tokens: tokens.to_vec(),
            eos_token_id,
            sha256,
            nodes: builder.nodes,
            prefix_bytes: builder.prefix_bytes,
            child_bytes: builder.child_bytes,
            child_targets: builder.child_targets,
            leaf_tokens: builder.leaf_tokens,
        })
    }

    pub fn from_hf_tokenizer_json(raw_bytes: &[u8]) -> Result<Self, VocabError> {
        let (tokens, eos) = parse_hf_tokenizer_json(raw_bytes, None)?;
        Self::from_byte_tokens(&tokens, eos)
    }

    pub fn from_hf_tokenizer_json_with_eos(
        raw_bytes: &[u8],
        eos_token_id: Option<u32>,
    ) -> Result<Self, VocabError> {
        let (tokens, eos) = parse_hf_tokenizer_json(raw_bytes, eos_token_id)?;
        Self::from_byte_tokens(&tokens, eos)
    }

    /// Deterministic synthetic byte-level BPE vocabulary for reproducible CPU benchmarks.
    pub fn synthetic_bpe(vocab_size: usize) -> Result<Self, VocabError> {
        if vocab_size == 0 {
            return Err(VocabError::EmptyVocabulary);
        }
        let mut tokens: Vec<Vec<u8>> = Vec::with_capacity(vocab_size);
        tokens.push(b"<|eot_id|>".to_vec());
        for b in 0u8..=255 {
            if tokens.len() >= vocab_size {
                break;
            }
            tokens.push(vec![b]);
        }
        let fragments: &[&[u8]] = &[
            b"{\"",
            b"\"}",
            b"\":",
            b"\": ",
            b"\",\"",
            b"\", \"",
            b":[",
            b"],\"",
            b"null",
            b"true",
            b"false",
            b"0",
            b"1",
            b"42",
            b"-1",
            b"2026",
            b"\"id\":",
            b"\"name\":",
            b"\"kind\":",
            b"\"next\":",
            b"\"items\":",
            b"\"tags\":",
            b"\"ok\"",
            b"\"err\"",
            b"}}",
            b"}]",
            b" [",
            b" {",
            b"\\n",
            b"\\\"",
        ];
        for &frag in fragments {
            if tokens.len() >= vocab_size {
                break;
            }
            tokens.push(frag.to_vec());
        }
        let mut idx = 0u32;
        while tokens.len() < vocab_size {
            let s = match idx % 4 {
                0 => format!("tok_{idx}"),
                1 => format!("\"field_{idx}\""),
                2 => format!("{}", idx % 99_999),
                _ => format!(" w{:04x}", idx & 0xFFFF),
            };
            tokens.push(s.into_bytes());
            idx += 1;
        }
        Self::from_byte_tokens(&tokens, 0)
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }
    #[inline]
    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }
    #[inline]
    pub fn sha256(&self) -> [u8; 32] {
        self.sha256
    }
    #[inline]
    pub fn token_bytes(&self, token_id: u32) -> Option<&[u8]> {
        self.tokens.get(token_id as usize).map(Vec::as_slice)
    }
    #[inline]
    pub fn nodes(&self) -> &[CacheAlignedTrieNode] {
        &self.nodes
    }

    #[inline]
    pub fn node_prefix(&self, node: &CacheAlignedTrieNode) -> &[u8] {
        let s = node.prefix_offset as usize;
        &self.prefix_bytes[s..s + node.prefix_len as usize]
    }

    #[inline]
    pub fn node_children(&self, node: &CacheAlignedTrieNode) -> (&[u8], &[u32]) {
        let s = node.children_offset as usize;
        let c = node.child_count as usize;
        (&self.child_bytes[s..s + c], &self.child_targets[s..s + c])
    }

    #[inline]
    pub fn node_tokens(&self, node: &CacheAlignedTrieNode) -> &[u8_or_u32::TokenId] {
        let s = node.token_offset as usize;
        &self.leaf_tokens[s..s + node.token_count as usize]
    }
}

mod u8_or_u32 {
    pub type TokenId = u32;
}

#[derive(Default)]
struct TrieBuilder {
    nodes: Vec<CacheAlignedTrieNode>,
    prefix_bytes: Vec<u8>,
    child_bytes: Vec<u8>,
    child_targets: Vec<u32>,
    leaf_tokens: Vec<u32>,
}

impl TrieBuilder {
    fn build_range(
        &mut self,
        entries: &[(&[u8], u32)],
        depth: usize,
        allow_compress: bool,
        mut carry: Utf8Carry,
        mut carry_ok: bool,
    ) -> u32 {
        let idx = self.nodes.len() as u32;
        self.nodes.push(CacheAlignedTrieNode {
            prefix_offset: 0,
            children_offset: 0,
            token_offset: 0,
            token_count: 0,
            prefix_len: 0,
            child_count: 0,
            carry_from_root: carry,
            valid_utf8_prefix: u8::from(carry_ok),
            _reserved: [0; 39],
        });
        if entries.is_empty() {
            return idx;
        }
        let cp = if allow_compress {
            let (first, last) = (
                &entries[0].0[depth..],
                &entries[entries.len() - 1].0[depth..],
            );
            first
                .iter()
                .zip(last.iter())
                .take_while(|(a, b)| a == b)
                .count()
                .min(u16::MAX as usize)
        } else {
            0
        };
        let prefix_offset = self.prefix_bytes.len() as u32;
        let pslice = &entries[0].0[depth..depth + cp];
        self.prefix_bytes.extend_from_slice(pslice);
        for &b in pslice {
            if carry_ok {
                match carry.feed_byte(b) {
                    Ok(n) => carry = n,
                    Err(_) => carry_ok = false,
                }
            }
        }
        let next_depth = depth + cp;
        let token_offset = self.leaf_tokens.len() as u32;
        let mut cur = 0;
        while cur < entries.len() && entries[cur].0.len() == next_depth {
            self.leaf_tokens.push(entries[cur].1);
            cur += 1;
        }
        let token_count = self.leaf_tokens.len() as u32 - token_offset;
        let mut kids: Vec<(u8, u32)> = Vec::new();
        while cur < entries.len() {
            let eb = entries[cur].0[next_depth];
            let start = cur;
            while cur < entries.len() && entries[cur].0[next_depth] == eb {
                cur += 1;
            }
            let (mut cc, mut cok) = (carry, carry_ok);
            if cok {
                match cc.feed_byte(eb) {
                    Ok(n) => cc = n,
                    Err(_) => cok = false,
                }
            }
            kids.push((
                eb,
                self.build_range(&entries[start..cur], next_depth + 1, true, cc, cok),
            ));
        }
        let children_offset = self.child_bytes.len() as u32;
        for &(b, cid) in &kids {
            self.child_bytes.push(b);
            self.child_targets.push(cid);
        }
        self.nodes[idx as usize] = CacheAlignedTrieNode {
            prefix_offset,
            children_offset,
            token_offset,
            token_count,
            prefix_len: cp as u16,
            child_count: kids.len() as u16,
            carry_from_root: carry,
            valid_utf8_prefix: u8::from(carry_ok),
            _reserved: [0; 39],
        };
        idx
    }
}
