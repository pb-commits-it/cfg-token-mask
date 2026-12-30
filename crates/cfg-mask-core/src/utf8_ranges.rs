//! RFC 3629 Unicode scalar interval -> exact UTF-8 byte-range lowering.

/// Convert inclusive `[lo, hi]` Unicode codepoint interval into non-surrogate UTF-8 byte sequences.
pub(crate) fn utf8_byte_sequences(lo: u32, hi: u32, out: &mut Vec<Vec<(u8, u8)>>) {
    if lo > hi || hi > 0x10FFFF {
        return;
    }
    if lo <= 0xD7FF && hi >= 0xD800 {
        utf8_byte_sequences(lo, 0xD7FF, out);
        if hi > 0xDFFF {
            utf8_byte_sequences(0xE000, hi, out);
        }
        return;
    }
    if (0xD800..=0xDFFF).contains(&lo) {
        if hi > 0xDFFF {
            utf8_byte_sequences(0xE000, hi, out);
        }
        return;
    }
    for &boundary in &[0x7Fu32, 0x7FF, 0xFFFF] {
        if lo <= boundary && hi > boundary {
            utf8_byte_sequences(lo, boundary, out);
            utf8_byte_sequences(boundary + 1, hi, out);
            return;
        }
    }
    let mut lo_buf = [0u8; 4];
    let mut hi_buf = [0u8; 4];
    let lo_b = char::from_u32(lo)
        .unwrap()
        .encode_utf8(&mut lo_buf)
        .as_bytes();
    let hi_b = char::from_u32(hi)
        .unwrap()
        .encode_utf8(&mut hi_buf)
        .as_bytes();
    emit_lex_utf8(lo_b, hi_b, out);
}

/// Decompose equal-length UTF-8 byte tuples `[lb..=hb]` within a single surrogate-free width class.
fn emit_lex_utf8(lb: &[u8], hb: &[u8], out: &mut Vec<Vec<(u8, u8)>>) {
    let n = lb.len();
    debug_assert_eq!(n, hb.len());
    if n == 1 {
        out.push(vec![(lb[0], hb[0])]);
        return;
    }
    let lo_full = lb[1..].iter().all(|&b| b == 0x80);
    let hi_full = hb[1..].iter().all(|&b| b == 0xBF);
    if lo_full && hi_full {
        let mut seq = Vec::with_capacity(n);
        seq.push((lb[0], hb[0]));
        seq.resize(n, (0x80, 0xBF));
        out.push(seq);
        return;
    }
    if lb[0] == hb[0] {
        let mut sub = Vec::new();
        emit_lex_utf8(&lb[1..], &hb[1..], &mut sub);
        for mut s in sub {
            s.insert(0, (lb[0], lb[0]));
            out.push(s);
        }
        return;
    }
    let mut first_full = lb[0];
    if !lo_full {
        let max_tail = [0xBFu8; 3];
        let mut sub = Vec::new();
        emit_lex_utf8(&lb[1..], &max_tail[..n - 1], &mut sub);
        for mut s in sub {
            s.insert(0, (lb[0], lb[0]));
            out.push(s);
        }
        first_full = lb[0] + 1;
    }
    let mut last_full = hb[0];
    let mut upper_seqs = Vec::new();
    if !hi_full {
        let min_tail = [0x80u8; 3];
        emit_lex_utf8(&min_tail[..n - 1], &hb[1..], &mut upper_seqs);
        last_full = hb[0] - 1;
    }
    if first_full <= last_full {
        let mut mid = Vec::with_capacity(n);
        mid.push((first_full, last_full));
        mid.resize(n, (0x80, 0xBF));
        out.push(mid);
    }
    for mut s in upper_seqs {
        s.insert(0, (hb[0], hb[0]));
        out.push(s);
    }
}
