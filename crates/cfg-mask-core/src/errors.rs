//! Error types for vocabulary indexing, compilation, binary cache validation, and decoding.

use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VocabError {
    EmptyVocabulary,
    InvalidEosToken {
        eos_token_id: u32,
        vocab_size: usize,
    },
    TooManyTokens {
        count: usize,
    },
    TokenTooLong {
        token_id: u32,
        len: usize,
        limit: usize,
    },
    InvalidTokenizerJson(String),
}

impl fmt::Display for VocabError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyVocabulary => write!(f, "vocabulary must contain at least one token"),
            Self::InvalidEosToken {
                eos_token_id,
                vocab_size,
            } => {
                write!(
                    f,
                    "eos_token_id {eos_token_id} out of bounds for vocab_size {vocab_size}"
                )
            }
            Self::TooManyTokens { count } => write!(f, "vocabulary size {count} exceeds u32::MAX"),
            Self::TokenTooLong {
                token_id,
                len,
                limit,
            } => write!(
                f,
                "token_id {token_id} byte length {len} exceeds limit {limit}"
            ),
            Self::InvalidTokenizerJson(msg) => write!(f, "invalid tokenizer JSON: {msg}"),
        }
    }
}
impl std::error::Error for VocabError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Utf8StepError {
    InvalidLeadByte(u8),
    InvalidContinuation { byte: u8, min: u8, max: u8 },
}

impl fmt::Display for Utf8StepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLeadByte(b) => write!(f, "invalid UTF-8 lead byte 0x{b:02X}"),
            Self::InvalidContinuation { byte, min, max } => {
                write!(
                    f,
                    "invalid UTF-8 continuation 0x{byte:02X} (expected 0x{min:02X}..=0x{max:02X})"
                )
            }
        }
    }
}
impl std::error::Error for Utf8StepError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompileError {
    EmptyGrammar,
    SchemaTooLarge { len: usize, limit: usize },
    DfaStateLimitExceeded { limit: u32 },
    StackDepthLimitExceeded { limit: u16 },
    AmbiguityLimitExceeded { limit: usize },
    RegexSyntax(String),
    EbnfSyntax(String),
    InvalidJsonSchema(String),
    UnproductiveGrammar(String),
    UnguardedRecursion(String),
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyGrammar => write!(f, "grammar has no rules"),
            Self::SchemaTooLarge { len, limit } => {
                write!(f, "input size {len} bytes exceeds limit {limit} bytes")
            }
            Self::DfaStateLimitExceeded { limit } => {
                write!(f, "DFA state count exceeded limit {limit}")
            }
            Self::StackDepthLimitExceeded { limit } => {
                write!(f, "grammar minimum stack depth exceeded limit {limit}")
            }
            Self::AmbiguityLimitExceeded { limit } => {
                write!(
                    f,
                    "grammar active pushdown configuration count exceeded limit {limit}"
                )
            }
            Self::RegexSyntax(m) => write!(f, "regex syntax error: {m}"),
            Self::EbnfSyntax(m) => write!(f, "EBNF syntax error: {m}"),
            Self::InvalidJsonSchema(m) => write!(f, "invalid JSON Schema: {m}"),
            Self::UnproductiveGrammar(m) => write!(f, "unproductive grammar: {m}"),
            Self::UnguardedRecursion(m) => write!(f, "unguarded left/cyclic recursion: {m}"),
        }
    }
}
impl std::error::Error for CompileError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CacheError {
    Truncated,
    BadMagic,
    UnsupportedVersion(u16),
    UnsupportedFlags(u16),
    EndianMismatch(u8),
    VocabMismatch,
    GrammarMismatch,
    ChecksumMismatch,
    DecodedSizeLimitExceeded { required: usize, limit: usize },
    CorruptPayload(&'static str),
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "cache artifact is truncated"),
            Self::BadMagic => write!(f, "cache magic mismatch (expected CTMK or CFGM)"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported cache version {v}"),
            Self::UnsupportedFlags(fl) => write!(f, "unsupported cache flags 0x{fl:04X}"),
            Self::EndianMismatch(e) => write!(f, "unsupported cache endianness tag {e}"),
            Self::VocabMismatch => write!(
                f,
                "cache vocabulary SHA-256 does not match target vocabulary"
            ),
            Self::GrammarMismatch => {
                write!(f, "cache grammar SHA-256 does not match expected grammar")
            }
            Self::ChecksumMismatch => write!(f, "cache CRC-32C checksum mismatch"),
            Self::DecodedSizeLimitExceeded { required, limit } => write!(
                f,
                "decoded artifact footprint {required} bytes exceeds budget {limit} bytes"
            ),
            Self::CorruptPayload(msg) => write!(f, "corrupt cache payload: {msg}"),
        }
    }
}
impl std::error::Error for CacheError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepError {
    TokenOutOfRange { token_id: u32, vocab_size: usize },
    DisallowedToken { token_id: u32 },
    AlreadyTerminated,
    StackDepthExceeded { limit: u16 },
    ConfigLimitExceeded { limit: usize },
    SnapshotGrammarMismatch,
    InvalidSpeculativeTree(&'static str),
}

impl fmt::Display for StepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TokenOutOfRange {
                token_id,
                vocab_size,
            } => {
                write!(
                    f,
                    "token_id {token_id} out of range for vocab_size {vocab_size}"
                )
            }
            Self::DisallowedToken { token_id } => {
                write!(f, "token_id {token_id} is disallowed in current state")
            }
            Self::AlreadyTerminated => write!(f, "matcher has already reached EOS"),
            Self::StackDepthExceeded { limit } => {
                write!(f, "pushdown stack depth exceeded limit {limit}")
            }
            Self::ConfigLimitExceeded { limit } => {
                write!(
                    f,
                    "active pushdown configuration count exceeded limit {limit}"
                )
            }
            Self::SnapshotGrammarMismatch => {
                write!(
                    f,
                    "snapshot PDA fingerprint does not match target compiled grammar"
                )
            }
            Self::InvalidSpeculativeTree(msg) => {
                write!(f, "invalid speculative lookahead tree: {msg}")
            }
        }
    }
}
impl std::error::Error for StepError {}
