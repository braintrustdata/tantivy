//! Doc store layout for documents that repeat each other, such as the spans of an LLM trace
//! where every model call carries the conversation so far.
//!
//! The block doc store compresses 16 KiB to a few hundred KiB of neighbouring documents
//! together, so content a span shares with an earlier span of its trace is only found when both
//! land in the same block. This layout stores each distinct run of bytes once per segment:
//!
//! - Documents are laid out sorted by the configured `cluster_by` fields (trace id, then creation
//!   time), so documents that share content sit next to each other. Doc ids are unchanged; a
//!   position map translates.
//! - Large documents go to an *extent log*. A document is a list of `(log offset, length)` extents.
//!   Bytes that already appeared in an earlier document are referenced, the rest is appended.
//!   Extents always point at log bytes, never at another document, so a read is one hop. The log is
//!   cut into pages that are compressed independently.
//! - A document may only reference a page it uses at least `MIN_PAGE_USE` bytes of. Content that
//!   would pull in a barely used page is stored again next to the document, which bounds how many
//!   pages a read touches. The most often re-stored content becomes the dictionary the log pages
//!   are compressed with.
//! - Small documents with no long values go to *columnar pages*: the structure of a document (field
//!   ids, types, object keys) is stored once per page, and values are stored in columns keyed by
//!   field path.
//!
//! File layout, in order: columnar pages, log pages, directory blocks (the extents of
//! `DIRECTORY_BLOCK_DOCS` documents each), a metadata block, and the regular doc store
//! footer whose offset points at the metadata block.
//!
//! Writing this format requires the `mmap` feature. Documents that arrive in no particular
//! order are buffered in a temporary file and sorted when the writer is closed. Merges always
//! rewrite. Stores that sort by the same fields are read front to back, merged by sort key, and
//! deduplicated as their documents come, without buffering. Other stores, such as block stores, are
//! read once for the sort keys, which buffers their small documents, and their large documents are
//! read a second time in layout order. Earlier documents are matched against through the log, so
//! the log and those small documents are all a merge keeps.

mod columnar;
mod doc_layout;
#[cfg(feature = "mmap")]
mod extent;
mod reader;
#[cfg(feature = "mmap")]
mod spill;
#[cfg(feature = "mmap")]
mod writer;

pub(crate) use self::reader::{Shared, TraceDedupReader};
pub use self::reader::{TraceDedupExtents, TraceDedupLayout, TraceDedupLocation, TraceDedupPart};
#[cfg(feature = "mmap")]
pub(crate) use self::writer::TraceDedupWriter;

/// Uncompressed size of a log page, and the target size of a columnar page.
#[cfg(feature = "mmap")]
const PAGE_SIZE: usize = 64 << 10;

/// Documents per directory block.
#[cfg(feature = "mmap")]
const DIRECTORY_BLOCK_DOCS: usize = 32;

/// Bytes a document must use from a log page before it may reference it.
#[cfg(feature = "mmap")]
const MIN_PAGE_USE: usize = 4096;

/// Shortest repeated run worth a reference.
#[cfg(feature = "mmap")]
const MIN_MATCH: usize = 256;

/// Documents at least this large always go to the extent log.
#[cfg(feature = "mmap")]
const SMALL_DOC: usize = 8192;

/// Documents with a value longer than this go to the extent log, where a later document that
/// repeats the value can reference it.
#[cfg(feature = "mmap")]
const MAX_COLUMNAR_VALUE: u32 = 1024;

/// A columnar page is closed once the documents in it add up to this many bytes, however
/// small it is. Reading one document decodes the documents before it in its page.
#[cfg(feature = "mmap")]
const MAX_COLUMNAR_PAGE_DOCS_BYTES: usize = 16 * PAGE_SIZE;

/// Upper bound for each of the two dictionaries.
const MAX_DICTIONARY: usize = 1 << 20;

/// Higher levels make the directory under 3% smaller and take many times longer.
#[cfg(feature = "mmap")]
const DIRECTORY_COMPRESSION_LEVEL: i32 = 3;

const FORMAT_VERSION: u8 = 1;

/// Tantivy's variable-length integer: seven bits per byte, low bits first, with the high bit
/// set on the last byte.
fn write_vint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 128 {
        out.push((value & 127) as u8);
        value >>= 7;
    }
    out.push(value as u8 | 128);
}

/// Reads a vint from bytes this module wrote. Panics on truncated input; pages and metadata
/// carry a checksum, so corruption is reported when they are decompressed.
fn read_vint(bytes: &[u8], pos: &mut usize) -> u64 {
    let mut result = 0u64;
    let mut shift = 0;
    loop {
        let byte = bytes[*pos];
        *pos += 1;
        result |= u64::from(byte & 127) << shift;
        if byte >= 128 {
            return result;
        }
        shift += 7;
    }
}

fn invalid_data(message: &'static str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message)
}

fn take_slice<'a>(bytes: &'a [u8], pos: &mut usize, len: usize) -> std::io::Result<&'a [u8]> {
    let slice = bytes
        .get(*pos..)
        .and_then(|remaining| remaining.get(..len))
        .ok_or_else(|| invalid_data("truncated trace_dedup data"))?;
    *pos += len;
    Ok(slice)
}

fn try_read_vint(bytes: &[u8], pos: &mut usize) -> std::io::Result<u64> {
    let mut value = 0;
    for shift in (0..=63).step_by(7) {
        let byte = take_slice(bytes, pos, 1)?[0];
        let payload = byte & 127;
        if shift == 63 && payload > 1 {
            break;
        }
        value |= u64::from(payload) << shift;
        if byte >= 128 {
            return Ok(value);
        }
    }
    Err(invalid_data("overflowing trace_dedup vint"))
}

fn read_size(bytes: &[u8], pos: &mut usize) -> std::io::Result<usize> {
    usize::try_from(try_read_vint(bytes, pos)?)
        .map_err(|_| invalid_data("trace_dedup size does not fit in usize"))
}

#[cfg(feature = "mmap")]
fn zigzag(value: i64) -> u64 {
    ((value << 1) ^ (value >> 63)) as u64
}

fn unzigzag(value: u64) -> i64 {
    (value >> 1) as i64 ^ -((value & 1) as i64)
}

/// 64-bit hash for fingerprints and column keys. Every use either verifies the bytes behind a
/// hit or tolerates a collision, so this only needs to spread well.
#[cfg(feature = "mmap")]
fn hash64(bytes: &[u8]) -> u64 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut hash = (bytes.len() as u64).wrapping_mul(K);
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let word = u64::from_le_bytes(chunk.try_into().unwrap());
        hash = (hash ^ word).wrapping_mul(K);
        hash ^= hash >> 29;
    }
    let mut tail = 0u64;
    for (i, &byte) in chunks.remainder().iter().enumerate() {
        tail |= u64::from(byte) << (8 * i);
    }
    hash = (hash ^ tail).wrapping_mul(K);
    hash ^= hash >> 32;
    hash = hash.wrapping_mul(K);
    hash ^ (hash >> 29)
}

/// Per-byte values for the rolling hashes that pick anchors and chunk boundaries.
#[cfg(feature = "mmap")]
fn gear_table() -> [u64; 256] {
    let mut table = [0u64; 256];
    let mut state = 0x243F_6A88_85A3_08D3u64;
    for entry in &mut table {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        *entry = z ^ (z >> 31);
    }
    table
}

#[cfg(all(test, feature = "mmap"))]
mod tests;
