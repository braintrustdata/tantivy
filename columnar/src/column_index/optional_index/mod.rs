use std::io::{self, Seek, Write};
use std::sync::Arc;

mod set;
mod set_block;

use common::{BinarySerializable, ChunkedBytes, OwnedBytes, VInt};
pub use set::{SelectCursor, Set, SetCodec};
use set_block::{DenseBlock, DenseBlockCodec, SparseBlock, SparseBlockCodec};

use crate::iterable::Iterable;
use crate::{DocId, InvalidData, RowId};

/// The threshold for for number of elements after which we switch to dense block encoding.
///
/// We simply pick the value that minimize the size of the blocks.
const DENSE_BLOCK_THRESHOLD: u32 =
    set_block::DENSE_BLOCK_NUM_BYTES / std::mem::size_of::<u16>() as u32; //< 5_120

const ELEMENTS_PER_BLOCK: u32 = u16::MAX as u32 + 1;

#[derive(Copy, Clone, Debug)]
struct BlockMeta {
    non_null_rows_before_block: u32,
    start_byte_offset: u32,
    block_variant: BlockVariant,
}

#[derive(Clone, Copy, Debug)]
enum BlockVariant {
    Dense,
    Sparse { num_vals: u16 },
}

impl BlockVariant {
    pub fn empty() -> Self {
        Self::Sparse { num_vals: 0 }
    }
    pub fn num_bytes_in_block(&self) -> u32 {
        match *self {
            BlockVariant::Dense => set_block::DENSE_BLOCK_NUM_BYTES,
            BlockVariant::Sparse { num_vals } => num_vals as u32 * 2,
        }
    }
}

/// This codec is inspired by roaring bitmaps.
/// In the dense blocks, however, in order to accelerate `select`
/// we interleave an offset over two bytes. (more on this lower)
///
/// The lower 16 bits of doc ids are stored as u16 while the upper 16 bits are given by the block
/// id. Each block contains 1<<16 docids.
///
/// # Serialized Data Layout
/// The data starts with the block data. Each block is either dense or sparse encoded, depending on
/// the number of values in the block. A block is sparse when it contains less than
/// DENSE_BLOCK_THRESHOLD (6144) values.
/// [Sparse data block | dense data block, .. #repeat*; Desc: Either a sparse or dense encoded
/// block]
/// ### Sparse block data
/// [u16 LE, .. #repeat*; Desc: Positions with values in a block]
/// ### Dense block data
/// [Dense codec for the whole block; Desc: Similar to a bitvec(0..ELEMENTS_PER_BLOCK) + Metadata
/// for faster lookups. See dense.rs]
///
/// The data is followed by block metadata, to know which area of the raw block data belongs to
/// which block. Only metadata for blocks with elements is recorded to
/// keep the overhead low for scenarios with many very sparse columns. The block metadata consists
/// of the block index and the number of values in the block. Since we don't store empty blocks
/// num_vals is incremented by 1, e.g. 0 means 1 value.
///
/// The last u16 is storing the number of metadata blocks.
/// [u16 LE, .. #repeat*; Desc: Positions with values in a block][(u16 LE, u16 LE), .. #repeat*;
/// Desc: (Block Id u16, Num Elements u16)][u16 LE; Desc: num blocks with values u16]
///
/// # Opening
/// When opening the data layout, the data is expanded to `Vec<SparseCodecBlockVariant>`, where the
/// index is the block index. For each block `byte_start` and `offset` is computed.
#[derive(Clone)]
pub struct OptionalIndex {
    num_rows: RowId,
    num_non_null_rows: RowId,
    blocks: BlockData,
    block_metas: Arc<[BlockMeta]>,
}

#[derive(Clone)]
enum BlockData {
    Contiguous(OwnedBytes),
    Paged(Arc<[OwnedBytes]>),
}

impl std::fmt::Debug for OptionalIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OptionalIndex")
            .field("num_rows", &self.num_rows)
            .field("num_non_null_rows", &self.num_non_null_rows)
            .finish_non_exhaustive()
    }
}

/// Splits a value address into lower and upper 16bits.
/// The lower 16 bits are the value in the block
/// The upper 16 bits are the block index
#[derive(Copy, Debug, Clone)]
struct RowAddr {
    block_id: u16,
    in_block_row_id: u16,
}

#[inline(always)]
fn row_addr_from_row_id(row_id: RowId) -> RowAddr {
    RowAddr {
        block_id: (row_id / ELEMENTS_PER_BLOCK) as u16,
        in_block_row_id: (row_id % ELEMENTS_PER_BLOCK) as u16,
    }
}

enum BlockSelectCursor<'a> {
    Dense(<DenseBlock<'a> as Set<u16>>::SelectCursor<'a>),
    Sparse(<SparseBlock<'a> as Set<u16>>::SelectCursor<'a>),
}

impl<'a> BlockSelectCursor<'a> {
    fn select(&mut self, rank: u16) -> u16 {
        match self {
            BlockSelectCursor::Dense(dense_select_cursor) => dense_select_cursor.select(rank),
            BlockSelectCursor::Sparse(sparse_select_cursor) => sparse_select_cursor.select(rank),
        }
    }
}
pub struct OptionalIndexSelectCursor<'a> {
    current_block_cursor: BlockSelectCursor<'a>,
    current_block_id: u16,
    // The current block is guaranteed to contain ranks < end_rank.
    current_block_end_rank: RowId,
    optional_index: &'a OptionalIndex,
    block_doc_idx_start: RowId,
    num_null_rows_before_block: RowId,
}

impl<'a> OptionalIndexSelectCursor<'a> {
    fn search_and_load_block(&mut self, rank: RowId) {
        if rank < self.current_block_end_rank {
            // we are already in the right block
            return;
        }
        self.current_block_id = self.optional_index.find_block(rank, self.current_block_id);
        self.current_block_end_rank = self
            .optional_index
            .block_metas
            .get(self.current_block_id as usize + 1)
            .map(|block_meta| block_meta.non_null_rows_before_block)
            .unwrap_or(u32::MAX);
        self.block_doc_idx_start = (self.current_block_id as u32) * ELEMENTS_PER_BLOCK;
        let block_meta = self.optional_index.block_metas[self.current_block_id as usize];
        self.num_null_rows_before_block = block_meta.non_null_rows_before_block;
        let block: Block<'_> = self.optional_index.block(self.current_block_id as usize);
        self.current_block_cursor = match block {
            Block::Dense(dense_block) => BlockSelectCursor::Dense(dense_block.select_cursor()),
            Block::Sparse(sparse_block) => BlockSelectCursor::Sparse(sparse_block.select_cursor()),
        };
    }
}

impl<'a> SelectCursor<RowId> for OptionalIndexSelectCursor<'a> {
    fn select(&mut self, rank: RowId) -> RowId {
        self.search_and_load_block(rank);
        let index_in_block = (rank - self.num_null_rows_before_block) as u16;
        self.current_block_cursor.select(index_in_block) as RowId + self.block_doc_idx_start
    }
}

impl Set<RowId> for OptionalIndex {
    type SelectCursor<'b>
        = OptionalIndexSelectCursor<'b>
    where Self: 'b;
    // Check if value at position is not null.
    #[inline]
    fn contains(&self, row_id: RowId) -> bool {
        let RowAddr {
            block_id,
            in_block_row_id,
        } = row_addr_from_row_id(row_id);
        match self.block(block_id as usize) {
            Block::Dense(dense_block) => dense_block.contains(in_block_row_id),
            Block::Sparse(sparse_block) => sparse_block.contains(in_block_row_id),
        }
    }

    /// Any value doc_id is allowed.
    /// In particular, doc_id = num_rows.
    #[inline]
    fn rank(&self, doc_id: DocId) -> RowId {
        if doc_id >= self.num_docs() {
            return self.num_non_nulls();
        }
        let RowAddr {
            block_id,
            in_block_row_id,
        } = row_addr_from_row_id(doc_id);
        let block_meta = self.block_metas[block_id as usize];
        let block = self.block(block_id as usize);
        let block_offset_row_id = match block {
            Block::Dense(dense_block) => dense_block.rank(in_block_row_id),
            Block::Sparse(sparse_block) => sparse_block.rank(in_block_row_id),
        } as u32;
        block_meta.non_null_rows_before_block + block_offset_row_id
    }

    /// Any value doc_id is allowed.
    /// In particular, doc_id = num_rows.
    #[inline]
    fn rank_if_exists(&self, doc_id: DocId) -> Option<RowId> {
        let RowAddr {
            block_id,
            in_block_row_id,
        } = row_addr_from_row_id(doc_id);
        let block_meta = *self.block_metas.get(block_id as usize)?;
        let block = self.block(block_id as usize);
        let block_offset_row_id = match block {
            Block::Dense(dense_block) => dense_block.rank_if_exists(in_block_row_id),
            Block::Sparse(sparse_block) => sparse_block.rank_if_exists(in_block_row_id),
        }? as u32;
        Some(block_meta.non_null_rows_before_block + block_offset_row_id)
    }

    #[inline]
    fn select(&self, rank: RowId) -> RowId {
        let block_pos = self.find_block(rank, 0);
        let block_doc_idx_start = (block_pos as u32) * ELEMENTS_PER_BLOCK;
        let block_meta = self.block_metas[block_pos as usize];
        let block: Block<'_> = self.block(block_pos as usize);
        let index_in_block = (rank - block_meta.non_null_rows_before_block) as u16;
        let in_block_rank = match block {
            Block::Dense(dense_block) => dense_block.select(index_in_block),
            Block::Sparse(sparse_block) => sparse_block.select(index_in_block),
        };
        block_doc_idx_start + in_block_rank as u32
    }

    fn select_cursor(&self) -> OptionalIndexSelectCursor<'_> {
        OptionalIndexSelectCursor {
            current_block_cursor: BlockSelectCursor::Sparse(
                SparseBlockCodec::open(b"").select_cursor(),
            ),
            current_block_id: 0u16,
            current_block_end_rank: 0u32, //< this is sufficient to force the first load
            optional_index: self,
            block_doc_idx_start: 0u32,
            num_null_rows_before_block: 0u32,
        }
    }
}

pub(crate) struct OptionalIndexCursor<'a> {
    index: &'a OptionalIndex,
    block_id: Option<u16>,
    block: Block<'a>,
    rank_offset: RowId,
    rank: u16,
}

impl<'a> OptionalIndexCursor<'a> {
    #[inline]
    fn load_block(&mut self, block_id: u16) -> bool {
        let Some(previous) = self.block_id else {
            return false;
        };
        if block_id < previous {
            self.block_id = None;
            return false;
        }
        debug_assert!(
            (block_id as usize) < self.index.block_metas.len(),
            "optional cursor requires metadata for every in-range block"
        );
        let meta = self.index.block_metas[block_id as usize];
        self.block = self.index.block(block_id as usize);
        self.block_id = Some(block_id);
        self.rank_offset = meta.non_null_rows_before_block;
        self.rank = 0;
        true
    }

    #[inline]
    pub(crate) fn contains(&mut self, row_id: RowId) -> bool {
        if row_id >= self.index.num_rows {
            return false;
        }
        let addr = row_addr_from_row_id(row_id);
        if self.block_id != Some(addr.block_id) && !self.load_block(addr.block_id) {
            return self.index.contains(row_id);
        }
        match self.block {
            Block::Dense(block) => block.contains(addr.in_block_row_id),
            Block::Sparse(block) => block
                .rank_if_exists_with_cursor(
                    addr.in_block_row_id,
                    &mut self.rank,
                    &mut self.block_id,
                )
                .is_some(),
        }
    }

    #[inline]
    pub(crate) fn rank_if_exists(&mut self, row_id: RowId) -> Option<RowId> {
        if row_id >= self.index.num_rows {
            return None;
        }
        let addr = row_addr_from_row_id(row_id);
        if self.block_id != Some(addr.block_id) && !self.load_block(addr.block_id) {
            return self.index.rank_if_exists(row_id);
        }
        let rank = match self.block {
            Block::Dense(block) => block.rank_if_exists(addr.in_block_row_id),
            Block::Sparse(block) => block.rank_if_exists_with_cursor(
                addr.in_block_row_id,
                &mut self.rank,
                &mut self.block_id,
            ),
        }?;
        Some(self.rank_offset + u32::from(rank))
    }
}

impl OptionalIndex {
    pub(crate) fn cursor_for_sparse_blocks(&self) -> Option<OptionalIndexCursor<'_>> {
        self.block_metas.iter().any(|meta| matches!(meta.block_variant, BlockVariant::Sparse { num_vals } if num_vals > 0)).then(|| self.cursor())
    }

    pub(crate) fn cursor(&self) -> OptionalIndexCursor<'_> {
        debug_assert_eq!(
            self.block_metas.len(),
            ((u64::from(self.num_rows) + u64::from(ELEMENTS_PER_BLOCK) - 1)
                / u64::from(ELEMENTS_PER_BLOCK)) as usize,
            "optional index metadata must include trailing empty blocks"
        );
        let meta = self.block_metas.first().copied();
        OptionalIndexCursor {
            index: self,
            block_id: Some(0),
            block: meta
                .map(|_| self.block(0))
                .unwrap_or_else(|| Block::Sparse(SparseBlockCodec::open(b""))),
            rank_offset: meta
                .map(|meta| meta.non_null_rows_before_block)
                .unwrap_or(0),
            rank: 0,
        }
    }

    /// Calls `f` with each present document's offset and returns `rank(start)`.
    /// `len` must be at most 64.
    #[inline]
    pub(crate) fn present_in_range(&self, start: DocId, len: u32, mut f: impl FnMut(u32)) -> RowId {
        debug_assert!(len <= 64);
        let start_row = self.rank(start);
        let end = start.saturating_add(len).min(self.num_docs());
        let mut doc = start;
        while doc < end {
            let RowAddr {
                block_id,
                in_block_row_id,
            } = row_addr_from_row_id(doc);
            let block_end = (u32::from(block_id) + 1) * ELEMENTS_PER_BLOCK;
            let sub_len = end.min(block_end) - doc;
            let offset = doc - start;
            match self.block(block_id as usize) {
                Block::Dense(block) => {
                    let mut bits = block.bits_from(in_block_row_id);
                    if sub_len < 64 {
                        bits &= (1u64 << sub_len) - 1;
                    }
                    while bits != 0 {
                        f(offset + bits.trailing_zeros());
                        bits &= bits - 1;
                    }
                }
                Block::Sparse(block) => {
                    block.for_each_in_range(in_block_row_id, sub_len, |in_range| {
                        f(offset + in_range)
                    })
                }
            }
            doc += sub_len;
        }
        start_row
    }

    pub fn for_test(num_rows: RowId, row_ids: &[RowId]) -> OptionalIndex {
        assert!(row_ids
            .last()
            .copied()
            .map(|last_row_id| last_row_id < num_rows)
            .unwrap_or(true));
        let mut buffer = Vec::new();
        serialize_optional_index(&row_ids, num_rows, &mut buffer).unwrap();
        let bytes = OwnedBytes::new(buffer);
        open_optional_index(bytes).unwrap()
    }

    pub fn num_docs(&self) -> RowId {
        self.num_rows
    }

    pub fn num_non_nulls(&self) -> RowId {
        self.num_non_null_rows
    }

    pub fn iter_rows(&self) -> impl Iterator<Item = RowId> + '_ {
        // TODO optimize
        let mut select_batch = self.select_cursor();
        (0..self.num_non_null_rows).map(move |rank| select_batch.select(rank))
    }
    pub fn select_batch(&self, ranks: &mut [RowId]) {
        let mut select_cursor = self.select_cursor();
        for rank in ranks.iter_mut() {
            *rank = select_cursor.select(*rank);
        }
    }

    #[inline]
    fn block(&self, block_id: usize) -> Block<'_> {
        let meta = self.block_metas[block_id];
        let bytes = match &self.blocks {
            BlockData::Contiguous(bytes) => {
                let start = meta.start_byte_offset as usize;
                &bytes[start..start + meta.block_variant.num_bytes_in_block() as usize]
            }
            BlockData::Paged(blocks) => blocks[block_id].as_slice(),
        };
        match meta.block_variant {
            BlockVariant::Dense => Block::Dense(DenseBlockCodec::open(bytes)),
            BlockVariant::Sparse { .. } => Block::Sparse(SparseBlockCodec::open(bytes)),
        }
    }

    #[inline]
    fn find_block(&self, dense_idx: u32, start_block_pos: u16) -> u16 {
        for block_pos in start_block_pos..self.block_metas.len() as u16 {
            let offset = self.block_metas[block_pos as usize].non_null_rows_before_block;
            if offset > dense_idx {
                return block_pos - 1u16;
            }
        }
        self.block_metas.len() as u16 - 1u16
    }

    // TODO Add a good API for the codec_idx to original_idx translation.
    // The Iterator API is a probably a bad idea
}

#[derive(Copy, Clone)]
enum Block<'a> {
    Dense(DenseBlock<'a>),
    Sparse(SparseBlock<'a>),
}

#[derive(Debug, Copy, Clone)]
enum OptionalIndexCodec {
    Dense = 0,
    Sparse = 1,
}

impl OptionalIndexCodec {
    fn to_code(self) -> u8 {
        self as u8
    }

    fn try_from_code(code: u8) -> Result<Self, InvalidData> {
        match code {
            0 => Ok(Self::Dense),
            1 => Ok(Self::Sparse),
            _ => Err(InvalidData),
        }
    }
}

impl BinarySerializable for OptionalIndexCodec {
    fn serialize<W: Write + ?Sized>(&self, writer: &mut W) -> io::Result<()> {
        writer.write_all(&[self.to_code()])
    }

    fn deserialize<R: io::Read>(reader: &mut R) -> io::Result<Self> {
        let optional_codec_code = u8::deserialize(reader)?;
        let optional_codec = Self::try_from_code(optional_codec_code)?;
        Ok(optional_codec)
    }
}

fn serialize_optional_index_block(block_els: &[u16], out: &mut impl io::Write) -> io::Result<()> {
    let is_sparse = is_sparse(block_els.len() as u32);
    if is_sparse {
        SparseBlockCodec::serialize(block_els.iter().copied(), out)?;
    } else {
        DenseBlockCodec::serialize(block_els.iter().copied(), out)?;
    }
    Ok(())
}

pub fn serialize_optional_index<W: io::Write>(
    non_null_rows: &dyn Iterable<RowId>,
    num_rows: RowId,
    output: &mut W,
) -> io::Result<()> {
    VInt(num_rows as u64).serialize(output)?;

    let mut rows_it = non_null_rows.boxed_iter();
    let mut block_metadata: Vec<SerializedBlockMeta> = Vec::new();
    let mut current_block = Vec::new();

    // This if-statement for the first element ensures that
    // `block_metadata` is not empty in the loop below.
    let Some(idx) = rows_it.next() else {
        output.write_all(&0u16.to_le_bytes())?;
        return Ok(());
    };

    let row_addr = row_addr_from_row_id(idx);

    let mut current_block_id = row_addr.block_id;
    current_block.push(row_addr.in_block_row_id);

    for idx in rows_it {
        let value_addr = row_addr_from_row_id(idx);
        if current_block_id != value_addr.block_id {
            serialize_optional_index_block(&current_block[..], output)?;
            block_metadata.push(SerializedBlockMeta {
                block_id: current_block_id,
                num_non_null_rows: current_block.len() as u32,
            });
            current_block.clear();
            current_block_id = value_addr.block_id;
        }
        current_block.push(value_addr.in_block_row_id);
    }

    // handle last block
    serialize_optional_index_block(&current_block[..], output)?;

    block_metadata.push(SerializedBlockMeta {
        block_id: current_block_id,
        num_non_null_rows: current_block.len() as u32,
    });

    for block in &block_metadata {
        output.write_all(&block.to_bytes())?;
    }

    output.write_all((block_metadata.len() as u16).to_le_bytes().as_ref())?;

    Ok(())
}

const SERIALIZED_BLOCK_META_NUM_BYTES: usize = 4;

#[derive(Clone, Copy, Debug)]
struct SerializedBlockMeta {
    block_id: u16,
    num_non_null_rows: u32, //< takes values in 1..=u16::MAX
}

// TODO unit tests
impl SerializedBlockMeta {
    #[inline]
    fn from_bytes(bytes: [u8; SERIALIZED_BLOCK_META_NUM_BYTES]) -> SerializedBlockMeta {
        let block_id = u16::from_le_bytes(bytes[0..2].try_into().unwrap());
        let num_non_null_rows: u32 =
            u16::from_le_bytes(bytes[2..4].try_into().unwrap()) as u32 + 1u32;
        SerializedBlockMeta {
            block_id,
            num_non_null_rows,
        }
    }

    #[inline]
    fn to_bytes(self) -> [u8; SERIALIZED_BLOCK_META_NUM_BYTES] {
        assert!(self.num_non_null_rows > 0);
        let mut bytes = [0u8; SERIALIZED_BLOCK_META_NUM_BYTES];
        bytes[0..2].copy_from_slice(&self.block_id.to_le_bytes());
        // We don't store empty blocks, therefore we can subtract 1.
        // This way we will be able to use u16 when the number of elements is 1 << 16 or u16::MAX+1
        bytes[2..4].copy_from_slice(&((self.num_non_null_rows - 1u32) as u16).to_le_bytes());
        bytes
    }
}

#[inline]
fn is_sparse(num_rows_in_block: u32) -> bool {
    num_rows_in_block < DENSE_BLOCK_THRESHOLD
}

fn deserialize_optional_index_block_metadatas(
    data: &[u8],
    num_rows: u32,
) -> (Box<[BlockMeta]>, u32) {
    let num_blocks = data.len() / SERIALIZED_BLOCK_META_NUM_BYTES;
    let mut block_metas = Vec::with_capacity(num_blocks + 1);
    let mut start_byte_offset = 0;
    let mut non_null_rows_before_block = 0;
    for block_meta_bytes in data.chunks_exact(SERIALIZED_BLOCK_META_NUM_BYTES) {
        let block_meta_bytes: [u8; SERIALIZED_BLOCK_META_NUM_BYTES] =
            block_meta_bytes.try_into().unwrap();
        let SerializedBlockMeta {
            block_id,
            num_non_null_rows,
        } = SerializedBlockMeta::from_bytes(block_meta_bytes);
        block_metas.resize(
            block_id as usize,
            BlockMeta {
                non_null_rows_before_block,
                start_byte_offset,
                block_variant: BlockVariant::empty(),
            },
        );
        let block_variant = if is_sparse(num_non_null_rows) {
            BlockVariant::Sparse {
                num_vals: num_non_null_rows as u16,
            }
        } else {
            BlockVariant::Dense
        };
        block_metas.push(BlockMeta {
            non_null_rows_before_block,
            start_byte_offset,
            block_variant,
        });
        start_byte_offset += block_variant.num_bytes_in_block();
        non_null_rows_before_block += num_non_null_rows;
    }
    block_metas.resize(
        ((num_rows + ELEMENTS_PER_BLOCK - 1) / ELEMENTS_PER_BLOCK) as usize,
        BlockMeta {
            non_null_rows_before_block,
            start_byte_offset,
            block_variant: BlockVariant::empty(),
        },
    );
    (block_metas.into_boxed_slice(), non_null_rows_before_block)
}

pub fn open_optional_index(bytes: impl Into<ChunkedBytes>) -> io::Result<OptionalIndex> {
    let bytes = bytes.into();
    let body_len = bytes.len() - 2;
    let num_non_empty_blocks =
        u16::deserialize(&mut bytes.slice(body_len..bytes.len()).into_reader())?;
    let mut body = bytes.slice(0..body_len).into_reader();
    let num_rows = VInt::deserialize_u64(&mut body)? as u32;
    let block_data_start = body.stream_position()? as usize;
    let block_metas_start =
        body_len - num_non_empty_blocks as usize * SERIALIZED_BLOCK_META_NUM_BYTES;
    let (block_metas, num_non_null_rows) = deserialize_optional_index_block_metadatas(
        bytes
            .slice(block_metas_start..body_len)
            .into_contiguous()
            .as_slice(),
        num_rows,
    );
    let data = crate::column_values::compact_column_bytes(
        bytes.slice(block_data_start..block_metas_start),
    );
    let blocks = if data.contiguous_slice(0..data.len()).is_some() {
        BlockData::Contiguous(data.into_contiguous())
    } else {
        BlockData::Paged(
            block_metas
                .iter()
                .map(|block_meta| {
                    let start = block_meta.start_byte_offset as usize;
                    let end = start + block_meta.block_variant.num_bytes_in_block() as usize;
                    crate::column_values::compact_column_bytes(data.slice(start..end))
                        .into_contiguous()
                })
                .collect(),
        )
    };
    Ok(OptionalIndex {
        num_rows,
        num_non_null_rows,
        blocks,
        block_metas: block_metas.into(),
    })
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod cursor_tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn block_transitions_and_bounds() {
        let rows: Vec<u32> = (0..100)
            .chain(65536..65536 + 6000)
            .chain(131072..131072 + 5119)
            .chain(196608..196608 + 5120)
            .chain(327680..327780)
            .collect();
        let index = OptionalIndex::for_test(400000, &rows);
        assert_eq!(index.block_metas.len(), 7);
        let mut cursor = index.cursor();
        let mut independent = index.cursor();
        let queries = [
            u32::MAX,
            400000,
            399999,
            327700,
            262200,
            50,
            70000,
            131100,
            80000,
            50,
            65534,
            65535,
            65536,
            65537,
            65537,
            65536,
            65535,
            65534,
        ];
        for row in queries
            .into_iter()
            .chain(rows.iter().copied())
            .chain(rows.iter().rev().copied())
        {
            assert_eq!(cursor.rank_if_exists(row), index.rank_if_exists(row));
            assert_eq!(cursor.contains(row), index.rank_if_exists(row).is_some());
            assert_eq!(
                independent.contains(row),
                index.rank_if_exists(row).is_some()
            );
            assert_eq!(independent.rank_if_exists(row), index.rank_if_exists(row));
        }
        let empty = OptionalIndex::for_test(0, &[]);
        assert_eq!(empty.cursor().rank_if_exists(0), None);
    }

    #[test]
    fn trailing_empty_blocks_are_materialized() {
        for rows in [&[50][..], &[][..]] {
            let index = OptionalIndex::for_test(100000, rows);
            assert_eq!(index.block_metas.len(), 2);
            assert!(matches!(
                index.block_metas[1].block_variant,
                BlockVariant::Sparse { num_vals: 0 }
            ));
            let mut rank_cursor = index.cursor();
            let mut contains_cursor = index.cursor();
            for row in [50, 70000, 99999, 50, 70000] {
                let expected = rows.binary_search(&row).ok().map(|rank| rank as u32);
                assert_eq!(rank_cursor.rank_if_exists(row), expected);
                assert_eq!(contains_cursor.contains(row), expected.is_some());
            }
            assert!(rank_cursor.block_id.is_none());
            assert!(contains_cursor.block_id.is_none());
        }
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "optional index metadata must include trailing empty blocks")]
    fn cursor_rejects_unpadded_metadata() {
        let mut index = OptionalIndex::for_test(100000, &[50]);
        index.block_metas = Arc::from(&index.block_metas[..1]);
        let _ = index.cursor();
    }

    #[test]
    fn backward_seeks_switch_to_stateless() {
        let rows: Vec<_> = (0..100)
            .chain(65536..71536)
            .chain([131073, 131080])
            .collect();
        let index = OptionalIndex::for_test(132000, &rows);
        let mut cursor = index.cursor();
        assert_eq!(cursor.rank_if_exists(50), Some(50));
        assert_eq!(cursor.rank_if_exists(65540), Some(104));
        assert_eq!(cursor.rank_if_exists(131073), Some(6100));
        assert_eq!(cursor.rank_if_exists(131073), Some(6100));
        assert_eq!(cursor.rank_if_exists(131080), Some(6101));
        assert_eq!(cursor.rank_if_exists(131080), Some(6101));
        assert!(cursor.block_id.is_some());
        assert_eq!(cursor.rank_if_exists(131073), Some(6100));
        assert!(cursor.block_id.is_none());
        assert_eq!(cursor.rank_if_exists(65540), Some(104));
        assert_eq!(cursor.rank_if_exists(0), Some(0));
        assert!(!cursor.contains(u32::MAX));
        assert_eq!(cursor.rank_if_exists(u32::MAX), None);
        let mut cursor = index.cursor();
        assert!(cursor.contains(70000));
        assert!(cursor.block_id.is_some());
        assert!(cursor.contains(50));
        assert!(cursor.block_id.is_none());
    }

    #[test]
    fn sparse_cursor_selection() {
        let sparse: Vec<_> = (0..5119).collect();
        let dense: Vec<_> = (0..5120).collect();
        assert!(OptionalIndex::for_test(65536, &sparse)
            .cursor_for_sparse_blocks()
            .is_some());
        assert!(OptionalIndex::for_test(65536, &dense)
            .cursor_for_sparse_blocks()
            .is_none());
        let mixed: Vec<_> = dense.into_iter().chain([65536]).collect();
        assert!(OptionalIndex::for_test(65537, &mixed)
            .cursor_for_sparse_blocks()
            .is_some());
        assert!(OptionalIndex::for_test(65536, &[])
            .cursor_for_sparse_blocks()
            .is_none());
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]
        #[test]
        fn wrapper_matches_stateless(
            rows in proptest::collection::btree_set(0u32..200000, 0..1000),
            queries in proptest::collection::vec(0u32..250000, 0..1000),
        ) {
            let rows: Vec<_> = rows.into_iter().collect();
            let index = OptionalIndex::for_test(200000, &rows);
            let mut cursor = index.cursor();
            for row in queries.into_iter().chain(rows.iter().copied()).chain(rows.iter().rev().copied()) {
                let expected = index.rank_if_exists(row);
                prop_assert_eq!(cursor.contains(row), expected.is_some());
                prop_assert_eq!(cursor.rank_if_exists(row), expected);
            }
        }
    }
}
