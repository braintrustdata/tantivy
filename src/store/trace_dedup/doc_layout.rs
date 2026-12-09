//! Walks serialized documents (see `schema::document::se`) without deserializing them.
//!
//! Everything here is bounds-checked and returns `None` on anything it does not understand.
//! Callers treat that as "not a document I can take apart" and keep the bytes whole.

#[cfg(feature = "mmap")]
use super::hash64;
use crate::schema::document::type_codes;

#[cfg(feature = "mmap")]
const MAX_DEPTH: usize = 64;

/// Variable-length value: text, facet or bytes.
pub(super) const VAR: u8 = 0;
/// Eight-byte integer stored as a delta from the previous row: u64, i64 or date.
pub(super) const DELTA8: u8 = 1;
/// f64.
pub(super) const RAW8: u8 = 2;
/// bool.
pub(super) const RAW1: u8 = 3;
/// IPv6 address.
pub(super) const RAW16: u8 = 4;

pub(super) fn leaf_kind(code: u8) -> Option<u8> {
    match code {
        type_codes::TEXT_CODE | type_codes::HIERARCHICAL_FACET_CODE | type_codes::BYTES_CODE => {
            Some(VAR)
        }
        type_codes::U64_CODE | type_codes::I64_CODE | type_codes::DATE_CODE => Some(DELTA8),
        type_codes::F64_CODE => Some(RAW8),
        type_codes::BOOL_CODE => Some(RAW1),
        type_codes::IP_CODE => Some(RAW16),
        _ => None,
    }
}

pub(super) fn cell_width(kind: u8) -> usize {
    match kind {
        RAW1 => 1,
        RAW16 => 16,
        _ => 8,
    }
}

#[cfg(feature = "mmap")]
fn checked_vint(bytes: &[u8], pos: &mut usize) -> Option<u64> {
    let mut result = 0u64;
    let mut shift = 0u32;
    loop {
        let byte = *bytes.get(*pos)?;
        *pos += 1;
        result |= u64::from(byte & 127) << shift;
        if byte >= 128 {
            return Some(result);
        }
        shift += 7;
        if shift > 63 {
            return None;
        }
    }
}

#[cfg(feature = "mmap")]
fn advance(bytes: &[u8], pos: &mut usize, len: usize) -> Option<()> {
    let end = pos.checked_add(len)?;
    if end > bytes.len() {
        return None;
    }
    *pos = end;
    Some(())
}

#[cfg(feature = "mmap")]
fn skip_value(doc: &[u8], pos: &mut usize, depth: usize) -> Option<()> {
    let code = *doc.get(*pos)?;
    *pos += 1;
    match code {
        type_codes::NULL_CODE => Some(()),
        type_codes::ARRAY_CODE | type_codes::OBJECT_CODE => {
            if depth == MAX_DEPTH {
                return None;
            }
            for _ in 0..checked_vint(doc, pos)? {
                skip_value(doc, pos, depth + 1)?;
            }
            Some(())
        }
        _ => {
            let kind = leaf_kind(code)?;
            let len = if kind == VAR {
                usize::try_from(checked_vint(doc, pos)?).ok()?
            } else {
                cell_width(kind)
            };
            advance(doc, pos, len)
        }
    }
}

#[cfg(feature = "mmap")]
const MAX_SORT_KEY_FIELD_BYTES: usize = 256;

/// Appends the bounded sort-key encoding of the document's `fields` values to `key`, so that
/// comparing keys bytewise sorts documents by those fields, most significant first. A field
/// that is missing, repeated or not a plain value sorts before every present value.
#[cfg(feature = "mmap")]
pub(super) fn append_sort_key(
    doc: &[u8],
    fields: &[u32],
    found: &mut Vec<usize>,
    key: &mut Vec<u8>,
) {
    found.clear();
    found.resize(fields.len(), usize::MAX);
    let mut pos = 0;
    if let Some(count) = checked_vint(doc, &mut pos) {
        for _ in 0..count {
            let Some(id) = doc.get(pos..pos + 4) else {
                break;
            };
            let id = u32::from_le_bytes(id.try_into().unwrap());
            pos += 4;
            let start = pos;
            if skip_value(doc, &mut pos, 0).is_none() {
                break;
            }
            for (slot, &field) in found.iter_mut().zip(fields) {
                if field == id && *slot == usize::MAX {
                    *slot = start;
                }
            }
        }
    }
    for &start in found.iter() {
        if start == usize::MAX {
            key.push(0);
            continue;
        }
        let code = doc[start];
        let body = start + 1;
        match code {
            type_codes::TEXT_CODE
            | type_codes::HIERARCHICAL_FACET_CODE
            | type_codes::BYTES_CODE => {
                let mut pos = body;
                let len = checked_vint(doc, &mut pos).unwrap_or(0) as usize;
                let len = len.min(MAX_SORT_KEY_FIELD_BYTES);
                key.push(1);
                // A zero byte is escaped so that a value sorts before any longer value it
                // prefixes, whatever follows it in the key.
                for &byte in &doc[pos..pos + len] {
                    key.push(byte);
                    if byte == 0 {
                        key.push(0xFF);
                    }
                }
                key.extend_from_slice(&[0, 0]);
            }
            type_codes::I64_CODE | type_codes::DATE_CODE => {
                let value = i64::from_le_bytes(doc[body..body + 8].try_into().unwrap());
                key.push(2);
                key.extend_from_slice(&((value as u64) ^ (1 << 63)).to_be_bytes());
            }
            type_codes::U64_CODE => {
                key.push(3);
                let value = u64::from_le_bytes(doc[body..body + 8].try_into().unwrap());
                key.extend_from_slice(&value.to_be_bytes());
            }
            _ => key.push(0),
        }
    }
}

/// One value of a document: the column it belongs to, and where it sits in the document.
#[cfg(feature = "mmap")]
pub(super) struct Leaf {
    pub column: u64,
    pub kind: u8,
    pub start: u32,
    pub len: u32,
}

#[cfg(feature = "mmap")]
fn mix(path: u64, part: u64) -> u64 {
    (path ^ part)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(29)
}

#[cfg(feature = "mmap")]
fn copy_vint(doc: &[u8], pos: &mut usize, skeleton: &mut Vec<u8>) -> Option<u64> {
    let start = *pos;
    let value = checked_vint(doc, pos)?;
    skeleton.extend_from_slice(&doc[start..*pos]);
    Some(value)
}

#[cfg(feature = "mmap")]
fn split_value(
    doc: &[u8],
    pos: &mut usize,
    path: u64,
    depth: usize,
    skeleton: &mut Vec<u8>,
    leaves: &mut Vec<Leaf>,
) -> Option<()> {
    let code = *doc.get(*pos)?;
    *pos += 1;
    skeleton.push(code);
    match code {
        type_codes::NULL_CODE => Some(()),
        type_codes::ARRAY_CODE => {
            if depth == MAX_DEPTH {
                return None;
            }
            for index in 0..copy_vint(doc, pos, skeleton)? {
                split_value(doc, pos, mix(path, index), depth + 1, skeleton, leaves)?;
            }
            Some(())
        }
        type_codes::OBJECT_CODE => {
            if depth == MAX_DEPTH {
                return None;
            }
            // An object is serialized as alternating keys and values, counted together.
            let mut key = 0;
            for index in 0..copy_vint(doc, pos, skeleton)? {
                if index % 2 == 1 {
                    split_value(doc, pos, mix(path, key), depth + 1, skeleton, leaves)?;
                    continue;
                }
                if *doc.get(*pos)? != type_codes::TEXT_CODE {
                    return None;
                }
                skeleton.push(type_codes::TEXT_CODE);
                *pos += 1;
                let len = usize::try_from(copy_vint(doc, pos, skeleton)?).ok()?;
                let start = *pos;
                advance(doc, pos, len)?;
                skeleton.extend_from_slice(&doc[start..*pos]);
                key = hash64(&doc[start..*pos]);
            }
            Some(())
        }
        _ => {
            let kind = leaf_kind(code)?;
            let len = if kind == VAR {
                usize::try_from(checked_vint(doc, pos)?).ok()?
            } else {
                cell_width(kind)
            };
            let start = *pos;
            advance(doc, pos, len)?;
            leaves.push(Leaf {
                column: mix(path, u64::from(kind)),
                kind,
                start: u32::try_from(start).ok()?,
                len: u32::try_from(len).ok()?,
            });
            Some(())
        }
    }
}

/// Splits a document into its skeleton (everything except the values: field ids, type codes,
/// container lengths and object keys) and its values in document order. The document is the
/// skeleton with each value put back after its type code, see `columnar::PageCursor`.
#[cfg(feature = "mmap")]
pub(super) fn split_doc(doc: &[u8], skeleton: &mut Vec<u8>, leaves: &mut Vec<Leaf>) -> Option<()> {
    skeleton.clear();
    leaves.clear();
    let mut pos = 0;
    let fields = copy_vint(doc, &mut pos, skeleton)?;
    let mut previous = None;
    let mut repeat = 0u64;
    for _ in 0..fields {
        let id = doc.get(pos..pos + 4)?;
        skeleton.extend_from_slice(id);
        let id = u32::from_le_bytes(id.try_into().unwrap());
        pos += 4;
        // A multi-valued field repeats its id. Each occurrence gets its own column.
        repeat = if previous == Some(id) { repeat + 1 } else { 0 };
        previous = Some(id);
        split_value(
            doc,
            &mut pos,
            mix(u64::from(id) << 20, repeat),
            0,
            skeleton,
            leaves,
        )?;
    }
    (pos == doc.len()).then_some(())
}

#[cfg(all(test, feature = "mmap"))]
#[test]
fn sort_key_caps_source_bytes() {
    use super::write_vint;

    let doc = |tail| {
        let mut doc = Vec::new();
        write_vint(&mut doc, 1);
        doc.extend_from_slice(&0u32.to_le_bytes());
        doc.push(type_codes::BYTES_CODE);
        write_vint(&mut doc, 1025);
        doc.resize(doc.len() + 1024, 0);
        doc.push(tail);
        doc
    };
    let mut found = Vec::new();
    let mut left = Vec::new();
    let mut right = Vec::new();
    append_sort_key(&doc(1), &[0], &mut found, &mut left);
    append_sort_key(&doc(2), &[0], &mut found, &mut right);
    assert_eq!(left.len(), 2 * MAX_SORT_KEY_FIELD_BYTES + 3);
    assert_eq!(left, right);
}
