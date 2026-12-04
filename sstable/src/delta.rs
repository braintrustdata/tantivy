use std::io::{self, BufWriter, Write};
use std::ops::Range;

use common::{ChunkedBytes, CountingWriter, OwnedBytes, MAX_VINT_BYTES};
use zstd::bulk::Compressor;

use super::value::ValueWriter;
use super::{value, vint, BlockReader};

const FOUR_BIT_LIMITS: usize = 1 << 4;
const VINT_MODE: u8 = 1u8;
// The header is either one packed keep/add byte, or one VINT_MODE byte
// followed by both self-delimiting lengths. That single escape selects the
// format for the whole pair; neither length needs another escape tag.
const MAX_KEY_HEADER_BYTES: usize = 1 + 2 * MAX_VINT_BYTES;
const BLOCK_LEN: usize = 4_000;

#[inline(always)]
unsafe fn write_key_vint(mut value: u64, mut dst: *mut u8) -> *mut u8 {
    while value >= 128 {
        dst.write(value as u8 | 0x80);
        dst = dst.add(1);
        value >>= 7;
    }
    dst.write(value as u8);
    dst.add(1)
}

#[inline(always)]
pub(crate) unsafe fn copy_short_nonoverlapping(src: *const u8, dst: *mut u8, len: usize) {
    if len <= 8 {
        if len >= 4 {
            let head = src.cast::<u32>().read_unaligned();
            let tail = src.add(len - 4).cast::<u32>().read_unaligned();
            dst.cast::<u32>().write_unaligned(head);
            dst.add(len - 4).cast::<u32>().write_unaligned(tail);
        } else if len > 0 {
            dst.write(src.read());
            dst.add(len >> 1).write(src.add(len >> 1).read());
            dst.add(len - 1).write(src.add(len - 1).read());
        }
    } else {
        std::ptr::copy_nonoverlapping(src, dst, len);
    }
}

pub struct DeltaWriter<W, TValueWriter>
where W: io::Write
{
    block: Vec<u8>,
    write: CountingWriter<BufWriter<W>>,
    value_writer: TValueWriter,
    // Only here to avoid allocations.
    stateless_buffer: Vec<u8>,
    block_len: usize,
}

impl<W, TValueWriter> DeltaWriter<W, TValueWriter>
where
    W: io::Write,
    TValueWriter: ValueWriter,
{
    pub fn new(wrt: W) -> Self {
        DeltaWriter {
            block: Vec::with_capacity(BLOCK_LEN * 2),
            write: CountingWriter::wrap(BufWriter::new(wrt)),
            value_writer: TValueWriter::default(),
            stateless_buffer: Vec::new(),
            block_len: BLOCK_LEN,
        }
    }

    pub fn set_block_len(&mut self, block_len: usize) {
        self.block_len = block_len
    }

    pub fn flush_block(&mut self) -> io::Result<Option<Range<usize>>> {
        if self.block.is_empty() {
            return Ok(None);
        }
        let start_offset = self.write.written_bytes() as usize;

        let buffer: &mut Vec<u8> = &mut self.stateless_buffer;
        self.value_writer.serialize_block(buffer);
        self.value_writer.clear();

        let block_len = buffer.len() + self.block.len();

        if block_len > 2048 {
            buffer.extend_from_slice(&self.block);
            self.block.clear();

            let max_len = zstd::zstd_safe::compress_bound(buffer.len());
            self.block.reserve(max_len);
            Compressor::new(3)?.compress_to_buffer(buffer, &mut self.block)?;

            // verify compression had a positive impact
            if self.block.len() < buffer.len() {
                self.write
                    .write_all(&(self.block.len() as u32 + 1).to_le_bytes())?;
                self.write.write_all(&[1])?;
                self.write.write_all(&self.block[..])?;
            } else {
                self.write
                    .write_all(&(block_len as u32 + 1).to_le_bytes())?;
                self.write.write_all(&[0])?;
                self.write.write_all(&buffer[..])?;
            }
        } else {
            self.write
                .write_all(&(block_len as u32 + 1).to_le_bytes())?;
            self.write.write_all(&[0])?;
            self.write.write_all(&buffer[..])?;
            self.write.write_all(&self.block[..])?;
        }

        let end_offset = self.write.written_bytes() as usize;
        self.block.clear();
        buffer.clear();
        Ok(Some(start_offset..end_offset))
    }

    pub(crate) fn write_suffix(&mut self, keep_len: usize, suffix: &[u8]) {
        let needed = suffix
            .len()
            .checked_add(MAX_KEY_HEADER_BYTES)
            .expect("SSTable key too long");
        if self.block.capacity() - self.block.len() < needed {
            self.block.reserve(needed.max(1024));
        }
        unsafe {
            let base = self.block.as_mut_ptr();
            let mut ptr = base.add(self.block.len());
            if keep_len < FOUR_BIT_LIMITS && suffix.len() < FOUR_BIT_LIMITS {
                ptr.write((keep_len | suffix.len() << 4) as u8);
                ptr = ptr.add(1);
            } else {
                ptr.write(VINT_MODE);
                ptr = write_key_vint(keep_len as u64, ptr.add(1));
                ptr = write_key_vint(suffix.len() as u64, ptr);
            }
            copy_short_nonoverlapping(suffix.as_ptr(), ptr, suffix.len());
            ptr = ptr.add(suffix.len());
            self.block.set_len(ptr.offset_from(base) as usize);
        }
    }

    pub(crate) fn write_value(&mut self, value: &TValueWriter::Value) {
        self.value_writer.write(value);
    }

    pub fn flush_block_if_required(&mut self) -> io::Result<Option<Range<usize>>> {
        if self.block.len() > self.block_len {
            return self.flush_block();
        }
        Ok(None)
    }

    pub fn finish(self) -> CountingWriter<BufWriter<W>> {
        self.write
    }
}

/// Reusable decoding storage for independent SSTable inputs.
///
/// Each call to `read` initializes the input and cursor state while retaining
/// buffers and the decompression context. The returned reader borrows this
/// decoder exclusively, so another input cannot be installed while it is in use.
/// Partially consumed inputs may be discarded by ending the borrow.
///
/// ```
/// use common::OwnedBytes;
/// use tantivy_sstable::{DeltaDecoder, value::U64MonotonicValueReader};
/// let mut decoder = DeltaDecoder::<U64MonotonicValueReader>::default();
/// assert!(!decoder.read(OwnedBytes::empty()).advance().unwrap());
/// assert!(!decoder.read(OwnedBytes::empty()).advance().unwrap());
/// ```
///
/// ```compile_fail,E0499
/// use common::OwnedBytes;
/// use tantivy_sstable::{DeltaDecoder, value::U64MonotonicValueReader};
/// let mut decoder = DeltaDecoder::<U64MonotonicValueReader>::default();
/// let first = decoder.read(OwnedBytes::empty());
/// let second = decoder.read(OwnedBytes::empty());
/// first.advance().unwrap();
/// ```
pub struct DeltaDecoder<TValueReader> {
    reader: DeltaReader<TValueReader>,
}

impl<TValueReader: value::ValueReader> Default for DeltaDecoder<TValueReader> {
    fn default() -> Self {
        Self {
            reader: DeltaReader::empty(),
        }
    }
}

impl<TValueReader: value::ValueReader> DeltaDecoder<TValueReader> {
    /// Starts an independent input, retaining allocations from previous inputs.
    pub fn read(&mut self, input: impl Into<ChunkedBytes>) -> &mut DeltaReader<TValueReader> {
        self.reader.idx = 0;
        self.reader.common_prefix_len = 0;
        self.reader.suffix_range = 0..0;
        self.reader.block_reader.reset(input);
        &mut self.reader
    }
}

pub struct DeltaReader<TValueReader> {
    common_prefix_len: usize,
    suffix_range: Range<usize>,
    value_reader: TValueReader,
    block_reader: BlockReader,
    idx: usize,
}

impl<TValueReader> DeltaReader<TValueReader>
where TValueReader: value::ValueReader
{
    pub fn new(reader: impl Into<ChunkedBytes>) -> Self {
        DeltaReader {
            idx: 0,
            common_prefix_len: 0,
            suffix_range: 0..0,
            value_reader: TValueReader::default(),
            block_reader: BlockReader::new(reader),
        }
    }

    pub fn empty() -> Self {
        DeltaReader::new(OwnedBytes::empty())
    }

    fn deserialize_vint(&mut self) -> u64 {
        self.block_reader.deserialize_u64()
    }

    fn read_keep_add(&mut self) -> Option<(usize, usize)> {
        let b = {
            let buf = &self.block_reader.buffer();
            if buf.is_empty() {
                return None;
            }
            buf[0]
        };
        self.block_reader.advance(1);
        match b {
            VINT_MODE => {
                let keep = self.deserialize_vint() as usize;
                let add = self.deserialize_vint() as usize;
                Some((keep, add))
            }
            b => {
                let keep = (b & 0b1111) as usize;
                let add = (b >> 4) as usize;
                Some((keep, add))
            }
        }
    }

    fn read_delta_key(&mut self) -> bool {
        let Some((keep, add)) = self.read_keep_add() else {
            return false;
        };
        self.common_prefix_len = keep;
        let suffix_start = self.block_reader.offset();
        self.suffix_range = suffix_start..(suffix_start + add);
        self.block_reader.advance(add);
        true
    }

    pub fn advance(&mut self) -> io::Result<bool> {
        if self.block_reader.buffer().is_empty() {
            if !self.block_reader.read_block()? {
                return Ok(false);
            }
            let consumed_len = self.value_reader.load(self.block_reader.buffer())?;
            self.block_reader.advance(consumed_len);
            self.idx = 0;
        } else {
            self.idx += 1;
        }
        if !self.read_delta_key() {
            return Ok(false);
        }
        Ok(true)
    }

    #[inline(always)]
    pub fn common_prefix_len(&self) -> usize {
        self.common_prefix_len
    }

    #[inline(always)]
    pub fn suffix(&self) -> &[u8] {
        self.block_reader.buffer_from_to(self.suffix_range.clone())
    }

    #[inline(always)]
    pub fn value(&self) -> &TValueReader::Value {
        self.value_reader.value(self.idx)
    }
}

#[cfg(test)]
mod tests {
    use super::{DeltaDecoder, DeltaReader};
    use crate::value::U64MonotonicValueReader;

    #[test]
    fn test_decoder_discards_partial_block_state() {
        use common::OwnedBytes;

        use super::DeltaWriter;
        use crate::value::U64MonotonicValueWriter;

        let encode = |entries: &[(usize, &[u8], u64)]| {
            let mut output = Vec::new();
            let mut writer = DeltaWriter::<_, U64MonotonicValueWriter>::new(&mut output);
            for (keep, suffix, value) in entries {
                writer.write_suffix(*keep, suffix);
                writer.write_value(value);
            }
            writer.flush_block().unwrap();
            drop(writer.finish());
            OwnedBytes::new(output)
        };
        let first = encode(&[(0, b"first", 10), (2, b"nal", 20)]);
        let second = encode(&[(0, b"other", 3), (1, b"wl", 4)]);
        let mut decoder = DeltaDecoder::<U64MonotonicValueReader>::default();
        let reader = decoder.read(first);
        assert!(reader.advance().unwrap());
        assert!(reader.advance().unwrap());
        assert_eq!(reader.common_prefix_len(), 2);
        assert_eq!(*reader.value(), 20);
        let reader = decoder.read(second);
        assert_eq!(reader.common_prefix_len(), 0);
        assert!(reader.suffix().is_empty());
        assert!(reader.advance().unwrap());
        assert_eq!(reader.suffix(), b"other");
        assert_eq!(*reader.value(), 3);
        let reader = decoder.read(OwnedBytes::empty());
        assert!(!reader.advance().unwrap());
        let reader = decoder.read(encode(&[(0, b"last", 1)]));
        assert!(reader.advance().unwrap());
        assert_eq!(reader.suffix(), b"last");
        assert_eq!(*reader.value(), 1);
        assert!(!reader.advance().unwrap());
    }

    #[test]
    fn test_empty() {
        let mut delta_reader: DeltaReader<U64MonotonicValueReader> = DeltaReader::empty();
        assert!(!delta_reader.advance().unwrap());
    }

    #[test]
    fn test_fused_key_encoding_matches_original_bytes() {
        use super::{DeltaWriter, FOUR_BIT_LIMITS, VINT_MODE};
        use crate::value::U64MonotonicValueWriter;
        let mut writer = DeltaWriter::<_, U64MonotonicValueWriter>::new(Vec::new());
        for keep in [0, 1, 7, 14, 15, 16, 127, 128, 16_383, 16_384, usize::MAX] {
            for len in (0..=20).chain([127, 128, 16_383, 16_384]) {
                let suffix: Vec<_> = (0..len).map(|i| i as u8).collect();
                let mut expected = vec![0xa5];
                if keep < FOUR_BIT_LIMITS && len < FOUR_BIT_LIMITS {
                    expected.push((keep | len << 4) as u8);
                } else {
                    expected.push(VINT_MODE);
                    for val in [keep, len] {
                        let mut bytes = [0; 10];
                        let written = crate::vint::serialize(val as u64, &mut bytes);
                        expected.extend_from_slice(&bytes[..written]);
                    }
                }
                expected.extend_from_slice(&suffix);
                writer.block.clear();
                writer.block.push(0xa5);
                writer.write_suffix(keep, &suffix);
                assert_eq!(writer.block, expected);
            }
        }
    }

    #[test]
    fn test_short_copies_respect_source_and_destination_bounds() {
        for len in 0..=65 {
            for offset in 0..8 {
                let input: Vec<_> = (0..len).map(|i| i as u8).collect();
                let mut output = vec![0xa5; len + offset + 8];
                unsafe {
                    super::copy_short_nonoverlapping(
                        input.as_ptr(),
                        output.as_mut_ptr().add(offset),
                        len,
                    );
                }
                assert_eq!(&output[offset..offset + len], input);
                assert!(output[..offset]
                    .iter()
                    .chain(output[offset + len..].iter())
                    .all(|&b| b == 0xa5));
            }
        }
    }
}
