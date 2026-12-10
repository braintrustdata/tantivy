use std::io::{self, Read};
use std::ops::Range;
use std::sync::{Arc, Mutex};

use common::{HasLen, OwnedBytes};
use lru::LruCache;

#[cfg(feature = "mmap")]
use super::columnar::MergeShape;
use super::columnar::PageCursor;
use super::{
    invalid_data, read_size, take_slice, try_read_vint, unzigzag, FORMAT_VERSION,
    MAX_COLUMNAR_PAGE_DOCS_BYTES, MAX_DICTIONARY, MAX_DOCUMENT_SIZE, PAGE_SIZE, SMALL_DOC,
};
use crate::directory::FileSlice;
use crate::error::DataCorruption;
use crate::fastfield::AliveBitSet;
use crate::store::reader::BlockCache;
use crate::store::DecompressionContext;
use crate::DocId;

#[cfg(feature = "mmap")]
#[derive(Clone)]
pub(super) struct MergeDoc {
    pub bytes: OwnedBytes,
    pub shape: Option<Arc<MergeShape>>,
}

/// Decompressed bytes an iteration over the whole store keeps around. Documents are visited in
/// id order, which is not the order they are laid out in, so pages are revisited.
const SCAN_CACHE_BYTES: usize = 64 << 20;

/// Zstd's bundled presets stay within this window. Encoder overrides for metadata and
/// directory blocks must keep the window within the same limit.
const MAX_PLAIN_WINDOW_LOG: u32 = 27;

#[derive(Clone, Copy)]
enum Kind {
    Columnar,
    Log,
    Directory,
}

/// Where a document of a `trace_dedup` doc store is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TraceDedupLocation {
    /// A small document, stored in a columnar page.
    Columnar {
        /// The columnar page.
        page: usize,
        /// Which of the page's documents this is.
        row: usize,
    },
    /// A document stored as extents of the log.
    Extents {
        /// The directory block that holds the document's extents.
        block: usize,
        /// Which of the block's documents this is.
        index: usize,
    },
}

use TraceDedupLocation as Location;

/// A part of a `trace_dedup` doc store that is read and decompressed on its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TraceDedupPart {
    /// A page of small documents, stored column by column.
    ColumnarPage(usize),
    /// A page of the extent log.
    LogPage(usize),
    /// The extents of a run of documents.
    DirectoryBlock(usize),
}

impl TraceDedupPart {
    fn kind(self) -> (Kind, usize) {
        match self {
            TraceDedupPart::ColumnarPage(index) => (Kind::Columnar, index),
            TraceDedupPart::LogPage(index) => (Kind::Log, index),
            TraceDedupPart::DirectoryBlock(index) => (Kind::Directory, index),
        }
    }
}

/// The extents of one document, read from its directory block.
pub struct TraceDedupExtents {
    extents: Vec<(u64, usize)>,
    pages: Vec<usize>,
}

impl TraceDedupExtents {
    /// The log pages the document is put together from, ascending.
    pub fn log_pages(&self) -> &[usize] {
        &self.pages
    }
}

/// What is known about a store once its metadata block has been read. Shared by every reader of
/// a segment.
pub(crate) struct Shared {
    num_docs: u32,
    page_size: u64,
    log_len: u64,
    directory_block_docs: usize,
    /// Ids of the fields the documents are laid out sorted by.
    #[cfg(feature = "mmap")]
    cluster_fields: Vec<u32>,
    /// Layout position of each document, or empty if documents are laid out in id order.
    positions: Vec<u32>,
    /// One bit per layout position, set for documents stored in columnar pages. Empty if there
    /// are none.
    columnar: Vec<u64>,
    /// Number of columnar documents before each word of `columnar`.
    columnar_rank: Vec<u32>,
    /// Number of documents in the columnar pages before each page, plus the total.
    columnar_doc_starts: Vec<u32>,
    /// File offset of each columnar page, log page and directory block, plus the end of the
    /// last one.
    columnar_offsets: Vec<u64>,
    log_offsets: Vec<u64>,
    directory_offsets: Vec<u64>,
    columnar_context: DecompressionContext,
    log_context: DecompressionContext,
    plain_context: DecompressionContext,
}

fn decompress(
    compressed: &[u8],
    context: &DecompressionContext,
    limit: Option<usize>,
) -> io::Result<OwnedBytes> {
    let mut pos = 0;
    let len = u32::from_le_bytes(take_slice(compressed, &mut pos, 4)?.try_into().unwrap());
    let frame = &compressed[pos..];
    let frame_len = zstd::zstd_safe::get_frame_content_size(frame)
        .map_err(|_| invalid_data("invalid trace_dedup zstd frame header"))?;
    if frame_len != Some(u64::from(len)) || limit.is_some_and(|limit| len as usize > limit) {
        return Err(invalid_data("invalid trace_dedup decompressed block size"));
    }
    let mut block = Vec::new();
    // Metadata and directories have no dictionary. Stream large blocks so their
    // advertised size alone cannot trigger an equally large allocation.
    if limit.is_none() && len > 1 << 20 {
        let mut decoder = zstd::stream::read::Decoder::new(frame)?;
        decoder.window_log_max(MAX_PLAIN_WINDOW_LOG)?;
        decoder.take(u64::from(len) + 1).read_to_end(&mut block)?;
        if block.len() != len as usize {
            return Err(invalid_data("trace_dedup block size mismatch"));
        }
    } else {
        context.decompress_zstd(compressed, &mut block)?;
    }
    Ok(OwnedBytes::new(block))
}

fn read_offsets(
    metadata: &[u8],
    pos: &mut usize,
    start: u64,
    mut each: impl FnMut(&mut usize) -> io::Result<()>,
) -> io::Result<Vec<u64>> {
    let count = read_size(metadata, pos)?;
    if count > metadata.len() - *pos {
        return Err(invalid_data("truncated trace_dedup offset table"));
    }
    let mut offsets = vec![start];
    let mut offset = start;
    for _ in 0..count {
        let len = try_read_vint(metadata, pos)?;
        offset = offset
            .checked_add(len)
            .filter(|&end| end > offset && usize::try_from(end).is_ok())
            .ok_or_else(|| invalid_data("invalid trace_dedup block length"))?;
        offsets.push(offset);
        each(pos)?;
    }
    Ok(offsets)
}

fn read_dictionary(metadata: &[u8], pos: &mut usize) -> io::Result<DecompressionContext> {
    let len = read_size(metadata, pos)?;
    if len > MAX_DICTIONARY {
        return Err(invalid_data(
            "trace_dedup dictionary exceeds its size limit",
        ));
    }
    let dictionary = take_slice(metadata, pos, len)?;
    Ok(DecompressionContext::new(
        (len > 0).then(|| Arc::from(dictionary)),
    ))
}

fn read_flag(metadata: &[u8], pos: &mut usize) -> io::Result<bool> {
    match take_slice(metadata, pos, 1)?[0] {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(invalid_data("invalid trace_dedup metadata flag")),
    }
}

impl Shared {
    fn open(metadata: &FileSlice) -> io::Result<Shared> {
        Shared::parse(&metadata.read_bytes()?)
    }

    fn parse(metadata: &[u8]) -> io::Result<Shared> {
        let plain_context = DecompressionContext::new(None);
        let metadata = decompress(metadata, &plain_context, None)?;
        let metadata = metadata.as_slice();
        if metadata.first() != Some(&FORMAT_VERSION) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported trace_dedup doc store version {:?}, expected {FORMAT_VERSION}",
                    metadata.first()
                ),
            ));
        }
        let mut pos = 1;
        let num_docs = u32::try_from(try_read_vint(metadata, &mut pos)?)
            .map_err(|_| invalid_data("invalid trace_dedup document count"))?;
        let page_size = try_read_vint(metadata, &mut pos)?;
        let log_len = try_read_vint(metadata, &mut pos)?;
        let directory_block_docs = read_size(metadata, &mut pos)?;
        if page_size != PAGE_SIZE as u64 || directory_block_docs == 0 {
            return Err(invalid_data("invalid trace_dedup page or directory size"));
        }
        let fields = read_size(metadata, &mut pos)?;
        #[cfg(feature = "mmap")]
        let mut cluster_fields = Vec::new();
        for _ in 0..fields {
            let field = u32::try_from(try_read_vint(metadata, &mut pos)?)
                .map_err(|_| invalid_data("invalid trace_dedup cluster field id"))?;
            #[cfg(feature = "mmap")]
            cluster_fields.push(field);
            #[cfg(not(feature = "mmap"))]
            let _ = field;
        }
        let mut columnar_doc_starts = vec![0u32];
        let columnar_offsets = read_offsets(metadata, &mut pos, 0, |pos| {
            let docs = u32::try_from(try_read_vint(metadata, pos)?)
                .map_err(|_| invalid_data("invalid trace_dedup columnar document count"))?;
            let total = columnar_doc_starts
                .last()
                .unwrap()
                .checked_add(docs)
                .filter(|&total| docs > 0 && total <= num_docs)
                .ok_or_else(|| invalid_data("invalid trace_dedup columnar document count"))?;
            columnar_doc_starts.push(total);
            Ok(())
        })?;
        let log_offsets = read_offsets(
            metadata,
            &mut pos,
            *columnar_offsets.last().unwrap(),
            |_| Ok(()),
        )?;
        let directory_offsets =
            read_offsets(metadata, &mut pos, *log_offsets.last().unwrap(), |_| Ok(()))?;
        let columnar_docs = *columnar_doc_starts.last().unwrap();
        let extent_docs = (num_docs - columnar_docs) as usize;
        if extent_docs.div_ceil(directory_block_docs) != directory_offsets.len() - 1
            || log_len.div_ceil(page_size) != (log_offsets.len() - 1) as u64
        {
            return Err(invalid_data(
                "invalid trace_dedup log or directory block count",
            ));
        }
        let mut positions = Vec::new();
        if read_flag(metadata, &mut pos)? {
            let count = num_docs as usize;
            if count > metadata.len() - pos {
                return Err(invalid_data("truncated trace_dedup position map"));
            }
            let mut seen = vec![false; count];
            let mut previous = -1i64;
            positions.reserve_exact(count);
            for _ in 0..count {
                let delta = unzigzag(try_read_vint(metadata, &mut pos)?);
                previous = (previous + 1)
                    .checked_add(delta)
                    .filter(|&position| (0..i64::from(num_docs)).contains(&position))
                    .ok_or_else(|| invalid_data("invalid trace_dedup layout position"))?;
                if std::mem::replace(&mut seen[previous as usize], true) {
                    return Err(invalid_data("duplicate trace_dedup layout position"));
                }
                positions.push(previous as u32);
            }
        }
        let mut columnar = Vec::new();
        let mut columnar_rank = Vec::new();
        let mut rank = 0u64;
        if read_flag(metadata, &mut pos)? {
            let count = (num_docs as usize).div_ceil(64);
            for (index, word) in take_slice(metadata, &mut pos, 8 * count)?
                .chunks_exact(8)
                .enumerate()
            {
                let word = u64::from_le_bytes(word.try_into().unwrap());
                if index + 1 == count && num_docs % 64 != 0 && word >> (num_docs % 64) != 0 {
                    return Err(invalid_data(
                        "trace_dedup columnar bitmap has unused bits set",
                    ));
                }
                columnar.push(word);
                columnar_rank.push(rank as u32);
                rank += u64::from(word.count_ones());
            }
        }
        if rank != u64::from(columnar_docs) {
            return Err(invalid_data("trace_dedup columnar bitmap count mismatch"));
        }
        let columnar_context = read_dictionary(metadata, &mut pos)?;
        let log_context = read_dictionary(metadata, &mut pos)?;
        if pos != metadata.len() {
            return Err(invalid_data("trailing trace_dedup metadata"));
        }
        Ok(Shared {
            num_docs,
            page_size,
            log_len,
            directory_block_docs,
            #[cfg(feature = "mmap")]
            cluster_fields,
            positions,
            columnar,
            columnar_rank,
            columnar_doc_starts,
            columnar_offsets,
            log_offsets,
            directory_offsets,
            columnar_context,
            log_context,
            plain_context,
        })
    }

    fn locate(&self, doc: DocId) -> crate::Result<Location> {
        if doc >= self.num_docs {
            return Err(crate::TantivyError::InvalidArgument(format!(
                "Failed to lookup Doc #{doc}."
            )));
        }
        let position = match self.positions.get(doc as usize) {
            Some(&position) => position as usize,
            None => doc as usize,
        };
        let (word, bit) = (position / 64, position % 64);
        let Some(&bits) = self.columnar.get(word) else {
            return Ok(Location::Extents {
                block: position / self.directory_block_docs,
                index: position % self.directory_block_docs,
            });
        };
        let columnar_before =
            self.columnar_rank[word] as usize + (bits & ((1u64 << bit) - 1)).count_ones() as usize;
        if bits >> bit & 1 == 1 {
            let page = self
                .columnar_doc_starts
                .partition_point(|&start| start as usize <= columnar_before)
                - 1;
            return Ok(Location::Columnar {
                page,
                row: columnar_before - self.columnar_doc_starts[page] as usize,
            });
        }
        let index = position - columnar_before;
        Ok(Location::Extents {
            block: index / self.directory_block_docs,
            index: index % self.directory_block_docs,
        })
    }

    fn offsets(&self, kind: Kind) -> &[u64] {
        match kind {
            Kind::Columnar => &self.columnar_offsets,
            Kind::Log => &self.log_offsets,
            Kind::Directory => &self.directory_offsets,
        }
    }

    fn range(&self, kind: Kind, index: usize) -> Range<usize> {
        let offsets = self.offsets(kind);
        offsets[index] as usize..offsets[index + 1] as usize
    }

    fn context(&self, kind: Kind) -> &DecompressionContext {
        match kind {
            Kind::Columnar => &self.columnar_context,
            Kind::Log => &self.log_context,
            Kind::Directory => &self.plain_context,
        }
    }

    fn decompress(&self, kind: Kind, compressed: &[u8]) -> io::Result<OwnedBytes> {
        let limit = match kind {
            Kind::Log => Some(PAGE_SIZE),
            Kind::Columnar => Some(4 * (MAX_COLUMNAR_PAGE_DOCS_BYTES + SMALL_DOC)),
            Kind::Directory => None,
        };
        decompress(compressed, self.context(kind), limit)
    }

    fn load_columnar(&self, page: usize, bytes: &[u8], cursor: &mut PageCursor) -> io::Result<()> {
        cursor.load(bytes)?;
        let docs = self.columnar_doc_starts[page + 1] - self.columnar_doc_starts[page];
        if cursor.rows() != docs as usize {
            return Err(invalid_data(
                "trace_dedup columnar page document count mismatch",
            ));
        }
        Ok(())
    }

    /// Reads the extents of the `index`-th document of a directory block, and returns the log
    /// pages they touch, sorted.
    fn plan(
        &self,
        directory: &[u8],
        index: usize,
        extents: &mut Vec<(u64, usize)>,
    ) -> io::Result<Vec<usize>> {
        if index >= self.directory_block_docs {
            return Err(invalid_data(
                "trace_dedup document is outside the directory block",
            ));
        }
        let mut pos = 0;
        for _ in 0..index {
            let len = read_size(directory, &mut pos)?;
            take_slice(directory, &mut pos, len)?;
        }
        let len = read_size(directory, &mut pos)?;
        let recipe = take_slice(directory, &mut pos, len)?;
        let mut pos = 0;
        let mut ranges = Vec::new();
        let mut previous_end = 0u64;
        let mut document_len = 0usize;
        while pos < recipe.len() {
            let delta = unzigzag(try_read_vint(recipe, &mut pos)?);
            let offset = previous_end
                .checked_add_signed(delta)
                .ok_or_else(|| invalid_data("invalid trace_dedup extent offset"))?;
            let len = read_size(recipe, &mut pos)?;
            previous_end = offset
                .checked_add(len as u64)
                .filter(|&end| len > 0 && end <= self.log_len)
                .ok_or_else(|| invalid_data("invalid trace_dedup extent length"))?;
            document_len = document_len
                .checked_add(len)
                .filter(|&len| len <= MAX_DOCUMENT_SIZE)
                .ok_or_else(|| invalid_data("trace_dedup document exceeds its size limit"))?;
            extents.push((offset, len));
            ranges.push((
                (offset / self.page_size) as usize,
                ((previous_end - 1) / self.page_size) as usize + 1,
            ));
        }
        ranges.sort_unstable();
        let mut pages = Vec::new();
        let mut covered = 0;
        for (start, end) in ranges {
            pages.extend(start.max(covered)..end);
            covered = covered.max(end);
        }
        Ok(pages)
    }

    /// Puts a document together from the log pages `plan` listed.
    fn assemble(
        &self,
        extents: &[(u64, usize)],
        pages: &[usize],
        blocks: &[OwnedBytes],
    ) -> crate::Result<OwnedBytes> {
        if blocks.len() != pages.len() {
            return Err(invalid_data("incorrect number of trace_dedup log pages").into());
        }
        let page_size = self.page_size as usize;
        let piece = |offset: u64, len: usize| {
            let block = pages
                .binary_search(&((offset / self.page_size) as usize))
                .ok()
                .and_then(|at| blocks.get(at));
            let start = (offset % self.page_size) as usize;
            let end = start.checked_add(len);
            block
                .zip(end)
                .filter(|(block, end)| *end <= block.len())
                .map(|(block, end)| (block, start..end))
                .ok_or_else(|| {
                    DataCorruption::comment_only(
                        "trace_dedup doc store extent points outside its log page",
                    )
                })
        };
        if let [(offset, len)] = *extents {
            if len <= page_size - (offset % self.page_size) as usize {
                let (block, range) = piece(offset, len)?;
                return Ok(block.slice(range));
            }
        }
        let len = extents
            .iter()
            .try_fold(0usize, |total, &(_, len)| total.checked_add(len))
            .ok_or_else(|| invalid_data("trace_dedup document length overflow"))?;
        let mut doc = Vec::new();
        doc.try_reserve_exact(len)
            .map_err(|_| invalid_data("cannot allocate trace_dedup document"))?;
        for &(mut offset, mut left) in extents {
            while left > 0 {
                let take = left.min(page_size - (offset % self.page_size) as usize);
                let (block, range) = piece(offset, take)?;
                doc.extend_from_slice(&block[range]);
                offset += take as u64;
                left -= take;
            }
        }
        Ok(OwnedBytes::new(doc))
    }
}

trait PageCache {
    fn get(&self, key: usize) -> Option<OwnedBytes>;
    fn put(&self, key: usize, block: OwnedBytes);
}

impl PageCache for BlockCache {
    fn get(&self, key: usize) -> Option<OwnedBytes> {
        self.get_from_cache(key)
    }

    fn put(&self, key: usize, block: OwnedBytes) {
        self.put_into_cache(key, block)
    }
}

struct NoCache;

impl PageCache for NoCache {
    fn get(&self, _key: usize) -> Option<OwnedBytes> {
        None
    }

    fn put(&self, _key: usize, _block: OwnedBytes) {}
}

/// Cache for a layout-order scan, bounded by bytes across all source stores.
pub(super) struct ScanCache {
    blocks: Mutex<(LruCache<(usize, usize), OwnedBytes>, usize)>,
}

impl Default for ScanCache {
    fn default() -> Self {
        Self {
            blocks: Mutex::new((LruCache::unbounded(), 0)),
        }
    }
}

struct ScanSourceCache<'a> {
    cache: &'a ScanCache,
    source: usize,
}

impl PageCache for ScanSourceCache<'_> {
    fn get(&self, key: usize) -> Option<OwnedBytes> {
        self.cache
            .blocks
            .lock()
            .unwrap()
            .0
            .get(&(self.source, key))
            .cloned()
    }

    fn put(&self, key: usize, block: OwnedBytes) {
        if block.len() > SCAN_CACHE_BYTES {
            return;
        }
        let mut guard = self.cache.blocks.lock().unwrap();
        let (blocks, bytes) = &mut *guard;
        *bytes += block.len();
        if let Some(replaced) = blocks.put((self.source, key), block) {
            *bytes -= replaced.len();
        }
        while *bytes > SCAN_CACHE_BYTES {
            let (_, evicted) = blocks.pop_lru().expect("a nonempty cache is over budget");
            *bytes -= evicted.len();
        }
    }
}

/// Locates and decodes the documents of a `trace_dedup` doc store for a caller that reads the
/// file itself, for example to batch reads or to decompress off the thread that waits for them.
///
/// To read a document, [`locate`](Self::locate) it. A columnar document is decoded from its page
/// with [`append_columnar_documents`](Self::append_columnar_documents). Any other document is
/// described by its directory block: [`extents`](Self::extents) lists the log pages it needs and
/// [`assemble`](Self::assemble) puts it together from them. Every part is read at its
/// [`byte_range`](Self::byte_range) and passed through [`decompress`](Self::decompress) first.
#[derive(Clone)]
pub struct TraceDedupLayout {
    shared: Arc<Shared>,
}

impl TraceDedupLayout {
    /// `metadata` is the store file from the offset its footer records up to the footer.
    pub fn open(metadata: &[u8]) -> io::Result<TraceDedupLayout> {
        Ok(TraceDedupLayout {
            shared: Arc::new(Shared::parse(metadata)?),
        })
    }

    /// Number of documents in the store, deleted ones included.
    pub fn num_docs(&self) -> u32 {
        self.shared.num_docs
    }

    /// Where `doc` is, or an error if the store has no such document.
    pub fn locate(&self, doc: DocId) -> crate::Result<TraceDedupLocation> {
        self.shared.locate(doc)
    }

    /// Where `part` is in the store file.
    pub fn byte_range(&self, part: TraceDedupPart) -> io::Result<Range<usize>> {
        let (kind, index) = part.kind();
        if index >= self.shared.offsets(kind).len() - 1 {
            return Err(invalid_data("trace_dedup part is outside the store"));
        }
        Ok(self.shared.range(kind, index))
    }

    /// `compressed` is the bytes of the store file at [`byte_range`](Self::byte_range).
    pub fn decompress(&self, part: TraceDedupPart, compressed: &[u8]) -> io::Result<OwnedBytes> {
        self.byte_range(part)?;
        self.shared.decompress(part.kind().0, compressed)
    }

    /// Reads the extents of the `index`-th document of a decompressed directory block.
    pub fn extents(&self, directory_block: &[u8], index: usize) -> io::Result<TraceDedupExtents> {
        let mut extents = Vec::new();
        let pages = self.shared.plan(directory_block, index, &mut extents)?;
        Ok(TraceDedupExtents { extents, pages })
    }

    /// Puts a document together. `log_pages` are the decompressed pages
    /// [`TraceDedupExtents::log_pages`] lists, in that order.
    pub fn assemble(
        &self,
        extents: &TraceDedupExtents,
        log_pages: &[OwnedBytes],
    ) -> crate::Result<OwnedBytes> {
        self.shared
            .assemble(&extents.extents, &extents.pages, log_pages)
    }

    /// Appends the documents at `rows` of a decompressed columnar page to `output`, and returns
    /// where each of them ends in `output`. `rows` must be strictly ascending.
    pub fn append_columnar_documents(
        &self,
        page: &[u8],
        rows: &[usize],
        output: &mut Vec<u8>,
    ) -> io::Result<Vec<usize>> {
        let mut cursor = PageCursor::default();
        cursor.load(page)?;
        let start = output.len();
        let result: io::Result<Vec<_>> = rows
            .iter()
            .map(|&row| {
                cursor.skip_to(page, row)?;
                cursor.emit_next(page, output)?;
                if output.len() - start >= MAX_COLUMNAR_PAGE_DOCS_BYTES + SMALL_DOC {
                    return Err(invalid_data(
                        "trace_dedup columnar output exceeds page limit",
                    ));
                }
                Ok(output.len())
            })
            .collect();
        if result.is_err() {
            output.truncate(start);
        }
        result
    }
}

pub(crate) struct TraceDedupReader {
    shared: Arc<Shared>,
    data: FileSlice,
    /// The columnar page a document was last read from, by file offset, and where that read
    /// stopped. Reading the documents of a page in order then decodes each of them once.
    cursor: Mutex<(Option<usize>, PageCursor)>,
}

impl TraceDedupReader {
    /// `data` holds the pages and directory blocks, `metadata` the metadata block.
    pub fn open(
        data: FileSlice,
        metadata: &FileSlice,
        context: &DecompressionContext,
    ) -> io::Result<Self> {
        let open = || Shared::open(metadata).map(Arc::new);
        let shared = match context.trace_dedup_slot() {
            Some(slot) => slot.get_or_try_init(open)?.clone(),
            None => open()?,
        };
        if *shared.directory_offsets.last().unwrap() != data.len() as u64 {
            return Err(invalid_data(
                "trace_dedup part lengths do not match the store",
            ));
        }
        Ok(TraceDedupReader {
            shared,
            data,
            cursor: Mutex::default(),
        })
    }

    /// Looks `indexes` up in the cache. Returns what was found and the runs of `indexes` that
    /// are missing and adjacent in the file, each of which is one read.
    fn lookup(
        &self,
        kind: Kind,
        indexes: &[usize],
        cache: &dyn PageCache,
    ) -> (Vec<Option<OwnedBytes>>, Vec<Range<usize>>) {
        let blocks: Vec<Option<OwnedBytes>> = indexes
            .iter()
            .map(|&index| cache.get(self.shared.range(kind, index).start))
            .collect();
        let mut runs = Vec::new();
        let mut at = 0;
        while at < indexes.len() {
            let start = at;
            at += 1;
            if blocks[start].is_some() {
                continue;
            }
            while at < indexes.len() && blocks[at].is_none() && indexes[at] == indexes[at - 1] + 1 {
                at += 1;
            }
            runs.push(start..at);
        }
        (blocks, runs)
    }

    fn run_range(&self, kind: Kind, indexes: &[usize], run: &Range<usize>) -> Range<usize> {
        self.shared.range(kind, indexes[run.start]).start
            ..self.shared.range(kind, indexes[run.end - 1]).end
    }

    fn unpack(
        &self,
        kind: Kind,
        indexes: &[usize],
        run: Range<usize>,
        bytes: &[u8],
        blocks: &mut [Option<OwnedBytes>],
        cache: &dyn PageCache,
    ) -> io::Result<()> {
        let base = self.shared.range(kind, indexes[run.start]).start;
        for at in run {
            let range = self.shared.range(kind, indexes[at]);
            let compressed = bytes
                .get(range.start - base..range.end - base)
                .ok_or_else(|| invalid_data("truncated trace_dedup block read"))?;
            let block = self.shared.decompress(kind, compressed)?;
            cache.put(range.start, block.clone());
            blocks[at] = Some(block);
        }
        Ok(())
    }

    fn fetch(
        &self,
        kind: Kind,
        indexes: &[usize],
        cache: &dyn PageCache,
    ) -> io::Result<Vec<OwnedBytes>> {
        let (mut blocks, runs) = self.lookup(kind, indexes, cache);
        for run in runs {
            let bytes = self
                .data
                .slice(self.run_range(kind, indexes, &run))
                .read_bytes()?;
            self.unpack(kind, indexes, run, &bytes, &mut blocks, cache)?;
        }
        Ok(blocks.into_iter().flatten().collect())
    }

    fn fetch_one(&self, kind: Kind, index: usize, cache: &dyn PageCache) -> io::Result<OwnedBytes> {
        Ok(self.fetch(kind, &[index], cache)?.swap_remove(0))
    }

    fn columnar_doc(&self, page: usize, row: usize, bytes: &[u8]) -> io::Result<OwnedBytes> {
        let key = self.shared.range(Kind::Columnar, page).start;
        let mut fresh = (None, PageCursor::default());
        let mut shared = self.cursor.try_lock().ok();
        let (loaded, cursor) = shared.as_deref_mut().unwrap_or(&mut fresh);
        let previous = loaded.take();
        if previous != Some(key) || cursor.next_row() > row {
            self.shared.load_columnar(page, bytes, cursor)?;
        }
        cursor.skip_to(bytes, row)?;
        let mut doc = Vec::new();
        cursor.emit_next(bytes, &mut doc)?;
        *loaded = Some(key);
        Ok(OwnedBytes::new(doc))
    }

    pub(in crate::store) fn get(
        &self,
        doc: DocId,
        cache: &BlockCache,
    ) -> crate::Result<OwnedBytes> {
        match self.shared.locate(doc)? {
            Location::Columnar { page, row } => {
                let bytes = self.fetch_one(Kind::Columnar, page, cache)?;
                Ok(self.columnar_doc(page, row, &bytes)?)
            }
            Location::Extents { block, index } => self.extents_doc(block, index, cache),
        }
    }

    #[cfg(feature = "mmap")]
    pub fn num_docs(&self) -> u32 {
        self.shared.num_docs
    }

    /// Ids of the fields the documents are laid out sorted by, then by document id.
    #[cfg(feature = "mmap")]
    pub fn cluster_fields(&self) -> &[u32] {
        &self.shared.cluster_fields
    }

    /// Every live document with its id, in the order documents are laid out. Pages are then
    /// read front to back, so this is the cheapest way to read a whole store.
    #[cfg(feature = "mmap")]
    pub(super) fn iter_in_layout_order<'a>(
        &'a self,
        is_live: impl Fn(DocId) -> bool + 'a,
        cache: &'a ScanCache,
        source: usize,
    ) -> impl Iterator<Item = crate::Result<(DocId, MergeDoc)>> + 'a {
        let num_docs = self.shared.num_docs;
        let mut doc_at = vec![0u32; self.shared.positions.len()];
        for (doc, &position) in self.shared.positions.iter().enumerate() {
            doc_at[position as usize] = doc as u32;
        }
        let cache = ScanSourceCache { cache, source };
        let mut page: Option<(usize, OwnedBytes)> = None;
        let mut cursor = PageCursor::default();
        let mut previous_len = 0;
        (0..num_docs)
            .map(move |position| doc_at.get(position as usize).copied().unwrap_or(position))
            .filter(move |&doc| is_live(doc))
            .map(move |doc| {
                let bytes = match self.shared.locate(doc)? {
                    Location::Columnar { page: index, row } => {
                        let bytes = match page.take() {
                            Some((loaded, bytes)) if loaded == index => bytes,
                            _ => {
                                let bytes = self.fetch_one(Kind::Columnar, index, &NoCache)?;
                                self.shared.load_columnar(index, &bytes, &mut cursor)?;
                                bytes
                            }
                        };
                        cursor.skip_to(&bytes, row)?;
                        let mut doc = Vec::with_capacity(previous_len);
                        let shape = cursor.emit_merge_row(&bytes, &mut doc)?;
                        page = Some((index, bytes));
                        previous_len = doc.len();
                        MergeDoc {
                            bytes: OwnedBytes::new(doc),
                            shape: Some(shape),
                        }
                    }
                    Location::Extents { block, index } => MergeDoc {
                        bytes: self.extents_doc(block, index, &cache)?,
                        shape: None,
                    },
                };
                Ok((doc, bytes))
            })
    }

    fn extents_doc(
        &self,
        block: usize,
        index: usize,
        cache: &dyn PageCache,
    ) -> crate::Result<OwnedBytes> {
        let directory = self.fetch_one(Kind::Directory, block, cache)?;
        let mut extents = Vec::new();
        let pages = self.shared.plan(&directory, index, &mut extents)?;
        let blocks = self.fetch(Kind::Log, &pages, cache)?;
        self.shared.assemble(&extents, &pages, &blocks)
    }

    /// Reads a document during a pass over the whole store in document id order. Columnar
    /// pages are decoded once, into every document they hold followed by where each one
    /// starts, and cached that way.
    fn scan(&self, doc: DocId, cache: &dyn PageCache) -> crate::Result<OwnedBytes> {
        match self.shared.locate(doc)? {
            Location::Columnar { page, row } => {
                let key = self.shared.range(Kind::Columnar, page).start;
                let docs = (self.shared.columnar_doc_starts[page + 1]
                    - self.shared.columnar_doc_starts[page]) as usize;
                let decoded = match cache.get(key) {
                    Some(decoded) => decoded,
                    None => {
                        let bytes = self.fetch_one(Kind::Columnar, page, &NoCache)?;
                        let mut cursor = PageCursor::default();
                        self.shared.load_columnar(page, &bytes, &mut cursor)?;
                        let mut decoded = Vec::new();
                        let mut starts = Vec::new();
                        for _ in 0..docs {
                            starts.extend_from_slice(&(decoded.len() as u32).to_le_bytes());
                            cursor.emit_next(&bytes, &mut decoded)?;
                            if decoded.len() >= MAX_COLUMNAR_PAGE_DOCS_BYTES + SMALL_DOC {
                                return Err(invalid_data(
                                    "trace_dedup columnar output exceeds page limit",
                                )
                                .into());
                            }
                        }
                        starts.extend_from_slice(&(decoded.len() as u32).to_le_bytes());
                        decoded.extend_from_slice(&starts);
                        let decoded = OwnedBytes::new(decoded);
                        cache.put(key, decoded.clone());
                        decoded
                    }
                };
                let starts = decoded.len() - 4 * (docs + 1);
                let start = |row: usize| {
                    let at = starts + 4 * row;
                    u32::from_le_bytes(decoded[at..at + 4].try_into().unwrap()) as usize
                };
                Ok(decoded.slice(start(row)..start(row + 1)))
            }
            Location::Extents { block, index } => self.extents_doc(block, index, cache),
        }
    }

    /// Every live document, in document id order.
    pub fn iter_raw<'a: 'b, 'b>(
        &'b self,
        alive_bitset: Option<&'a AliveBitSet>,
    ) -> impl Iterator<Item = crate::Result<OwnedBytes>> + 'b {
        let cache = ScanCache::default();
        (0..self.shared.num_docs)
            .filter(move |&doc| alive_bitset.map_or(true, |bitset| bitset.is_alive(doc)))
            .map(move |doc| {
                self.scan(
                    doc,
                    &ScanSourceCache {
                        cache: &cache,
                        source: 0,
                    },
                )
            })
    }
}

#[cfg(feature = "quickwit")]
impl TraceDedupReader {
    /// Like `fetch`, with the reads of all missing runs in flight at once.
    async fn fetch_async(
        &self,
        kind: Kind,
        indexes: &[usize],
        cache: &dyn PageCache,
    ) -> io::Result<Vec<OwnedBytes>> {
        let (mut blocks, runs) = self.lookup(kind, indexes, cache);
        let slices: Vec<FileSlice> = runs
            .iter()
            .map(|run| self.data.slice(self.run_range(kind, indexes, run)))
            .collect();
        let reads =
            futures_util::future::try_join_all(slices.iter().map(FileSlice::read_bytes_async))
                .await?;
        for (run, bytes) in runs.into_iter().zip(reads) {
            self.unpack(kind, indexes, run, &bytes, &mut blocks, cache)?;
        }
        Ok(blocks.into_iter().flatten().collect())
    }

    pub(in crate::store) async fn get_async(
        &self,
        doc: DocId,
        cache: &BlockCache,
    ) -> crate::Result<OwnedBytes> {
        match self.shared.locate(doc)? {
            Location::Columnar { page, row } => {
                let bytes = self
                    .fetch_async(Kind::Columnar, &[page], cache)
                    .await?
                    .swap_remove(0);
                Ok(self.columnar_doc(page, row, &bytes)?)
            }
            Location::Extents { block, index } => {
                let directory = self
                    .fetch_async(Kind::Directory, &[block], cache)
                    .await?
                    .swap_remove(0);
                let mut extents = Vec::new();
                let pages = self.shared.plan(&directory, index, &mut extents)?;
                let blocks = self.fetch_async(Kind::Log, &pages, cache).await?;
                self.shared.assemble(&extents, &pages, &blocks)
            }
        }
    }
}
