//! RFC 3629 cross-token UTF-8 continuation state carried across byte-level BPE token boundaries.

use crate::errors::Utf8StepError;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Utf8Carry {
    /// Number of continuation bytes still required (`0` when on a codepoint boundary).
    pub remaining: u8,
    /// Minimum valid next continuation byte (`0x80`, `0x90`, `0xA0`).
    pub first_min: u8,
    /// Maximum valid next continuation byte (`0x8F`, `0x9F`, `0xBF`).
    pub first_max: u8,
    pub _pad: u8,
}

impl Utf8Carry {
    #[inline]
    pub const fn complete() -> Self {
        Self {
            remaining: 0,
            first_min: 0,
            first_max: 0,
            _pad: 0,
        }
    }

    #[inline]
    pub const fn is_complete(self) -> bool {
        self.remaining == 0
    }

    #[inline]
    pub fn feed_byte(self, b: u8) -> Result<Self, Utf8StepError> {
        if self.remaining == 0 {
            match b {
                0x00..=0x7F => Ok(Self::complete()),
                0xC2..=0xDF => Ok(Self {
                    remaining: 1,
                    first_min: 0x80,
                    first_max: 0xBF,
                    _pad: 0,
                }),
                0xE0 => Ok(Self {
                    remaining: 2,
                    first_min: 0xA0,
                    first_max: 0xBF,
                    _pad: 0,
                }),
                0xE1..=0xEC | 0xEE..=0xEF => Ok(Self {
                    remaining: 2,
                    first_min: 0x80,
                    first_max: 0xBF,
                    _pad: 0,
                }),
                0xED => Ok(Self {
                    remaining: 2,
                    first_min: 0x80,
                    first_max: 0x9F,
                    _pad: 0,
                }),
                0xF0 => Ok(Self {
                    remaining: 3,
                    first_min: 0x90,
                    first_max: 0xBF,
                    _pad: 0,
                }),
                0xF1..=0xF3 => Ok(Self {
                    remaining: 3,
                    first_min: 0x80,
                    first_max: 0xBF,
                    _pad: 0,
                }),
                0xF4 => Ok(Self {
                    remaining: 3,
                    first_min: 0x80,
                    first_max: 0x8F,
                    _pad: 0,
                }),
                _ => Err(Utf8StepError::InvalidLeadByte(b)),
            }
        } else {
            if b < self.first_min || b > self.first_max {
                return Err(Utf8StepError::InvalidContinuation {
                    byte: b,
                    min: self.first_min,
                    max: self.first_max,
                });
            }
            let next_rem = self.remaining - 1;
            if next_rem == 0 {
                Ok(Self::complete())
            } else {
                Ok(Self {
                    remaining: next_rem,
                    first_min: 0x80,
                    first_max: 0xBF,
                    _pad: 0,
                })
            }
        }
    }

    pub fn feed_bytes(mut self, bytes: &[u8]) -> Result<Self, Utf8StepError> {
        for &b in bytes {
            self = self.feed_byte(b)?;
        }
        Ok(self)
    }
}
