//! 64-byte-aligned byte radix trie (`VocabIndex`).

use crate::errors::{CacheError, VocabError};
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

    #[inline]
    pub(crate) fn total_token_bytes(&self) -> usize {
        self.tokens.iter().map(Vec::len).sum()
    }

    pub(crate) fn raw_trie_parts(&self) -> RawTrieParts<'_> {
        RawTrieParts {
            nodes: &self.nodes,
            prefix_bytes: &self.prefix_bytes,
            child_bytes: &self.child_bytes,
            child_targets: &self.child_targets,
            leaf_tokens: &self.leaf_tokens,
        }
    }

    /// Validated direct constructor from deserialized `.cfgm` trie tables (zero `TrieBuilder` rebuild).
    /// Verifies node bounds, strict ascending `child_bytes`, single-pass acyclicity + reachability,
    /// UTF-8 carry invariants, token path equivalence, and chunked 16 KiB SHA-256 re-derivation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_validated_trie_parts(
        tokens: Vec<Vec<u8>>,
        eos_token_id: u32,
        expected_sha256: [u8; 32],
        nodes: Vec<CacheAlignedTrieNode>,
        prefix_bytes: Vec<u8>,
        child_bytes: Vec<u8>,
        child_targets: Vec<u32>,
        leaf_tokens: Vec<u32>,
    ) -> Result<Self, CacheError> {
        if tokens.is_empty()
            || eos_token_id as usize >= tokens.len()
            || nodes.is_empty()
            || child_bytes.len() != child_targets.len()
        {
            return Err(CacheError::CorruptPayload("invalid trie header state"));
        }

        // Chunked 16 KiB SHA-256 re-derivation matching `VocabIndex::from_byte_tokens`.
        let mut hasher = Sha256::new();
        let mut chunk = Vec::with_capacity(16_384);
        let flush = |h: &mut Sha256, buf: &mut Vec<u8>| {
            if !buf.is_empty() {
                h.update(&buf[..]);
                buf.clear();
            }
        };
        chunk.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        chunk.extend_from_slice(&eos_token_id.to_le_bytes());
        let mut expected_leaf_count = 0usize;
        for (idx, t) in tokens.iter().enumerate() {
            if t.len() > MAX_TOKEN_BYTES {
                return Err(CacheError::CorruptPayload(
                    "trie token exceeds MAX_TOKEN_BYTES",
                ));
            }
            if idx as u32 != eos_token_id && !t.is_empty() {
                expected_leaf_count += 1;
            }
            if chunk.len() + 4 + t.len() > 16_384 {
                flush(&mut hasher, &mut chunk);
            }
            chunk.extend_from_slice(&(t.len() as u32).to_le_bytes());
            chunk.extend_from_slice(t);
        }
        flush(&mut hasher, &mut chunk);
        let derived_sha: [u8; 32] = hasher.finalize().into();
        if derived_sha != expected_sha256 {
            return Err(CacheError::VocabMismatch);
        }

        // Validate node slice bounds and strict ascending child_bytes.
        let num_nodes = nodes.len();
        for node in &nodes {
            let p_end = (node.prefix_offset as usize)
                .checked_add(node.prefix_len as usize)
                .ok_or(CacheError::CorruptPayload("trie prefix_offset overflow"))?;
            if p_end > prefix_bytes.len() {
                return Err(CacheError::CorruptPayload("trie prefix out of bounds"));
            }
            let c_start = node.children_offset as usize;
            let c_end = c_start
                .checked_add(node.child_count as usize)
                .ok_or(CacheError::CorruptPayload("trie children_offset overflow"))?;
            if c_end > child_bytes.len() {
                return Err(CacheError::CorruptPayload("trie children out of bounds"));
            }
            let cslice = &child_bytes[c_start..c_end];
            if cslice.windows(2).any(|w| w[0] >= w[1]) {
                return Err(CacheError::CorruptPayload(
                    "trie child_bytes not strictly ascending",
                ));
            }
            for &cid in &child_targets[c_start..c_end] {
                if cid as usize >= num_nodes {
                    return Err(CacheError::CorruptPayload(
                        "trie child target out of bounds",
                    ));
                }
            }
            let t_end = (node.token_offset as usize)
                .checked_add(node.token_count as usize)
                .ok_or(CacheError::CorruptPayload("trie token_offset overflow"))?;
            if t_end > leaf_tokens.len() {
                return Err(CacheError::CorruptPayload("trie leaf_tokens out of bounds"));
            }
        }

        // Single-pass iterative DFS verifying tree acyclicity, full reachability (`visited == num_nodes`),
        // Utf8Carry invariants, and exact token-byte correspondence.
        let mut visited = vec![false; num_nodes];
        let mut seen_tokens = vec![false; tokens.len()];
        let mut visited_count = 0usize;
        let mut leaf_count = 0usize;

        enum Frame {
            Enter {
                node_id: usize,
                edge_byte: Option<u8>,
                in_carry: Utf8Carry,
                in_valid: bool,
            },
            Leave {
                pop_bytes: usize,
            },
        }
        let mut dfs: Vec<Frame> = vec![Frame::Enter {
            node_id: 0,
            edge_byte: None,
            in_carry: Utf8Carry::complete(),
            in_valid: true,
        }];
        let mut path: Vec<u8> = Vec::with_capacity(MAX_TOKEN_BYTES);

        while let Some(frame) = dfs.pop() {
            match frame {
                Frame::Leave { pop_bytes } => {
                    let new_len = path.len().saturating_sub(pop_bytes);
                    path.truncate(new_len);
                }
                Frame::Enter {
                    node_id,
                    edge_byte,
                    mut in_carry,
                    mut in_valid,
                } => {
                    if visited[node_id] {
                        return Err(CacheError::CorruptPayload("cyclic or shared trie node"));
                    }
                    visited[node_id] = true;
                    visited_count += 1;

                    let node = &nodes[node_id];
                    let p_start = node.prefix_offset as usize;
                    let p_slice = &prefix_bytes[p_start..p_start + node.prefix_len as usize];
                    let added = usize::from(edge_byte.is_some()) + p_slice.len();
                    if path.len() + added > MAX_TOKEN_BYTES {
                        return Err(CacheError::CorruptPayload(
                            "trie path exceeds MAX_TOKEN_BYTES",
                        ));
                    }
                    if let Some(eb) = edge_byte {
                        path.push(eb);
                    }
                    path.extend_from_slice(p_slice);

                    for &b in p_slice {
                        if in_valid {
                            match in_carry.feed_byte(b) {
                                Ok(n) => in_carry = n,
                                Err(_) => in_valid = false,
                            }
                        }
                    }
                    if node.carry_from_root != in_carry || (node.valid_utf8_prefix != 0) != in_valid
                    {
                        return Err(CacheError::CorruptPayload(
                            "trie node Utf8Carry invariant mismatch",
                        ));
                    }

                    let t_start = node.token_offset as usize;
                    let t_slice = &leaf_tokens[t_start..t_start + node.token_count as usize];
                    for &tid in t_slice {
                        if tid == eos_token_id || (tid as usize) >= tokens.len() {
                            return Err(CacheError::CorruptPayload("invalid trie leaf token_id"));
                        }
                        if seen_tokens[tid as usize]
                            || tokens[tid as usize].as_slice() != path.as_slice()
                        {
                            return Err(CacheError::CorruptPayload(
                                "trie leaf token does not match token table bytes",
                            ));
                        }
                        seen_tokens[tid as usize] = true;
                        leaf_count += 1;
                    }

                    dfs.push(Frame::Leave { pop_bytes: added });
                    let c_start = node.children_offset as usize;
                    let c_end = c_start + node.child_count as usize;
                    for (&eb, &cid) in child_bytes[c_start..c_end]
                        .iter()
                        .zip(child_targets[c_start..c_end].iter())
                        .rev()
                    {
                        let (mut cc, mut cok) = (in_carry, in_valid);
                        if cok {
                            match cc.feed_byte(eb) {
                                Ok(n) => cc = n,
                                Err(_) => cok = false,
                            }
                        }
                        dfs.push(Frame::Enter {
                            node_id: cid as usize,
                            edge_byte: Some(eb),
                            in_carry: cc,
                            in_valid: cok,
                        });
                    }
                }
            }
        }

        if visited_count != num_nodes || leaf_count != expected_leaf_count {
            return Err(CacheError::CorruptPayload(
                "trie has unreachable nodes or missing tokens",
            ));
        }

        Ok(Self {
            tokens,
            eos_token_id,
            sha256: derived_sha,
            nodes,
            prefix_bytes,
            child_bytes,
            child_targets,
            leaf_tokens,
        })
    }
}

pub(crate) struct RawTrieParts<'a> {
    pub nodes: &'a [CacheAlignedTrieNode],
    pub prefix_bytes: &'a [u8],
    pub child_bytes: &'a [u8],
    pub child_targets: &'a [u32],
    pub leaf_tokens: &'a [u32],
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
