use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;

use common::{BinarySerializable, CountingWriter, OwnedBytes, TerminatingWrite};
use zstd::bulk::Compressor;
use zstd::zstd_safe::CParameter;

use super::columnar::{MergeShape, PageBuilder};
use super::doc_layout::{append_sort_key, split_doc, Leaf};
use super::extent::{restored_dictionary, ExtentWriter};
use super::reader::{MergeDoc, ScanCache, TraceDedupReader};
use super::spill::{read_exact_at, TempFileScratch};
use super::{
    write_vint, zigzag, DIRECTORY_BLOCK_DOCS, DIRECTORY_COMPRESSION_LEVEL, FORMAT_VERSION,
    MAX_COLUMNAR_PAGE_DOCS_BYTES, MAX_COLUMNAR_VALUE, MAX_DICTIONARY, MAX_DOCUMENT_SIZE, PAGE_SIZE,
    SMALL_DOC,
};
use crate::directory::WritePtr;
use crate::fastfield::AliveBitSet;
use crate::store::footer::DocStoreFooter;
use crate::store::{compression_zstd_block, Decompressor, StoreReader, ZstdEncoderParameters};
use crate::DocId;

/// Bytes of buffered documents, and separately of log and of columnar pages, held in memory
/// before they move to a temporary file. An index writer counts the documents held in memory
/// towards its memory budget, and several merges can be writing at once.

/// Documents with more values than this go to the extent log. Assigning columns to a new
/// skeleton is quadratic in its values.
const MAX_COLUMNAR_VALUES: usize = 1024;

/// A columnar dictionary is only built once there are this many pages to sample from.
const MIN_PAGES_FOR_DICTIONARY: usize = 64;

/// Pages whose content seeds the columnar dictionary.
const DICTIONARY_SAMPLE_PAGES: usize = 16;

const METADATA_COMPRESSION_LEVEL: i32 = 9;

/// A document of a block store that is at least this large, and at least half of its block,
/// is read from the store again when it is laid out. That decompresses its block, so at most
/// twice the document. The other documents are buffered.
const MIN_REREAD_DOC: usize = 16 << 10;

/// Stands in for the store of a document that is buffered.
const BUFFERED: u32 = u32::MAX;

fn compressor(
    level: Option<i32>,
    dictionary: &[u8],
    parameters: &ZstdEncoderParameters,
) -> io::Result<Compressor<'static>> {
    let dictionary = (!dictionary.is_empty()).then_some(dictionary);
    let mut compressor = compression_zstd_block::new_compressor(level, dictionary, parameters)?;
    compressor.set_parameter(CParameter::ChecksumFlag(true))?;
    Ok(compressor)
}

fn write_block(
    out: &mut CountingWriter<WritePtr>,
    raw: &[u8],
    compressor: &mut Compressor<'static>,
    buffer: &mut Vec<u8>,
) -> io::Result<u64> {
    compression_zstd_block::compress(raw, buffer, compressor)?;
    out.write_all(buffer)?;
    Ok(buffer.len() as u64)
}

fn invalid_input(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

/// The live documents of a store that is being merged, in the order it keeps them, each under
/// the id it gets in the merged segment when the store's documents start at `first_id`.
fn renumbered<'a>(
    reader: &'a TraceDedupReader,
    alive_bitset: Option<&'a AliveBitSet>,
    first_id: DocId,
    remap: Option<&'a [Option<DocId>]>,
    cache: &'a ScanCache,
    source: usize,
) -> impl Iterator<Item = crate::Result<(DocId, MergeDoc)>> + 'a {
    let live_before = alive_bitset.filter(|_| remap.is_none()).map(|bitset| {
        let mut live = 0;
        (0..reader.num_docs())
            .map(|doc| {
                let before = live;
                live += DocId::from(bitset.is_alive(doc));
                before
            })
            .collect::<Vec<_>>()
    });
    reader
        .iter_in_layout_order(
            move |doc| match remap {
                Some(map) => map[doc as usize].is_some(),
                None => alive_bitset.map_or(true, |bitset| bitset.is_alive(doc)),
            },
            cache,
            source,
        )
        .map(move |doc| {
            let (doc, bytes) = doc?;
            let id = match remap {
                Some(map) => {
                    map[doc as usize].expect("the layout iterator skips deleted documents")
                }
                None => first_id + live_before.as_ref().map_or(doc, |live| live[doc as usize]),
            };
            Ok((id, bytes))
        })
}

/// Documents by their index in arrival order, in the order they are laid out: by sort key,
/// then by id. `sort_key_ends` is empty when documents are not sorted by any field.
fn layout_order(
    num_docs: usize,
    id: impl Fn(u32) -> DocId,
    sort_keys: &[u8],
    sort_key_ends: &[u64],
) -> Vec<u32> {
    let key = |doc: u32| {
        if sort_key_ends.is_empty() {
            return &sort_keys[..0];
        }
        let doc = doc as usize;
        let start = if doc == 0 { 0 } else { sort_key_ends[doc - 1] };
        &sort_keys[start as usize..sort_key_ends[doc] as usize]
    };
    let mut order: Vec<u32> = (0..num_docs as u32).collect();
    order.sort_unstable_by(|&a, &b| key(a).cmp(key(b)).then(id(a).cmp(&id(b))));
    order
}

/// A document that waits to be laid out.
struct Waiting {
    id: DocId,
    /// The store to read the document from, or [`BUFFERED`].
    store: u32,
    /// The document's id in that store, or where it starts in the buffer.
    at: u64,
    len: u32,
}

/// The documents of stores that do not keep them in the order the writer lays them out.
/// Sorting takes every sort key, so each store is read front to back once. Small documents
/// are buffered on the way. Large ones are read from their store a second time, in layout
/// order, which keeps most of the bytes of a store of large documents out of the buffer.
struct Unsorted<'a> {
    cluster_fields: &'a [u32],
    stores: Vec<&'a StoreReader>,
    buffer: TempFileScratch,
    docs: Vec<Waiting>,
    sort_keys: Vec<u8>,
    sort_key_ends: Vec<u64>,
    found: Vec<usize>,
}

impl<'a> Unsorted<'a> {
    fn new(cluster_fields: &'a [u32], temp_dir: Option<Arc<Path>>) -> Self {
        Unsorted {
            cluster_fields,
            stores: Vec::new(),
            buffer: TempFileScratch::new(temp_dir),
            docs: Vec::new(),
            sort_keys: Vec::new(),
            sort_key_ends: Vec::new(),
            found: Vec::new(),
        }
    }

    /// Takes a document, which is buffered unless `read_again` says which store to read it
    /// from, and under which id.
    fn push(&mut self, id: DocId, doc: &[u8], read_again: Option<(u32, DocId)>) -> io::Result<()> {
        if doc.len() > MAX_DOCUMENT_SIZE {
            return Err(invalid_input(
                "document too large for the trace_dedup doc store",
            ));
        }
        let (store, at) = match read_again {
            Some((store, doc)) => (store, u64::from(doc)),
            None => {
                let at = self.buffer.len();
                self.buffer.write(doc)?;
                (BUFFERED, at)
            }
        };
        self.docs.push(Waiting {
            id,
            store,
            at,
            len: doc.len() as u32,
        });
        if !self.cluster_fields.is_empty() {
            append_sort_key(
                doc,
                self.cluster_fields,
                &mut self.found,
                &mut self.sort_keys,
            );
            self.sort_key_ends.push(self.sort_keys.len() as u64);
        }
        Ok(())
    }

    /// Takes the live documents of a block store, which get the ids from `first_id` on.
    /// Returns the id after the last of them.
    fn add_block_store(
        &mut self,
        store: &'a StoreReader,
        alive_bitset: Option<&AliveBitSet>,
        first_id: DocId,
        remap: Option<&[Option<DocId>]>,
    ) -> crate::Result<DocId> {
        let index = self.stores.len() as u32;
        self.stores.push(store);
        let mut id = first_id;
        for block in store.iter_blocks() {
            let (checkpoint, block) = block?;
            for doc in checkpoint.doc_range.clone() {
                let new_id = match remap {
                    Some(map) => map[doc as usize],
                    None => alive_bitset
                        .map_or(true, |bitset| bitset.is_alive(doc))
                        .then_some(id),
                };
                if let Some(new_id) = new_id {
                    let bytes = StoreReader::get_document_bytes_from_block(
                        block.clone(),
                        doc,
                        &checkpoint,
                    )?;
                    let read_again =
                        bytes.len() >= MIN_REREAD_DOC && 2 * bytes.len() >= block.len();
                    self.push(new_id, &bytes, read_again.then_some((index, doc)))?;
                    id += 1;
                }
            }
        }
        Ok(id)
    }

    /// The documents with their ids, in the order they are laid out.
    fn into_sorted(
        self,
    ) -> io::Result<impl Iterator<Item = crate::Result<(DocId, MergeDoc)>> + 'a> {
        let order = layout_order(
            self.docs.len(),
            |doc| self.docs[doc as usize].id,
            &self.sort_keys,
            &self.sort_key_ends,
        );
        let Unsorted {
            stores,
            buffer,
            docs,
            ..
        } = self;
        let mut buffer = buffer.into_reader()?;
        Ok(order.into_iter().map(move |doc| {
            let doc = &docs[doc as usize];
            let bytes = if doc.store == BUFFERED {
                let mut bytes = vec![0; doc.len as usize];
                read_exact_at(&mut buffer, doc.at, &mut bytes)?;
                OwnedBytes::new(bytes)
            } else {
                stores[doc.store as usize].get_document_bytes(doc.at as DocId)?
            };
            Ok((doc.id, MergeDoc { bytes, shape: None }))
        }))
    }
}

/// Takes documents in the order they are laid out and routes each to the columnar pages or
/// the extent log. Holds pages and log, never the documents.
struct Layout {
    num_docs: usize,
    /// One bit per layout position, set for documents stored in columnar pages.
    is_columnar: Vec<u64>,
    builder: PageBuilder,
    /// Bytes of the documents in the page being built.
    page_docs_bytes: usize,
    columnar_pages: TempFileScratch,
    /// Per columnar page: uncompressed length and document count.
    columnar_sizes: Vec<(usize, usize)>,
    skeleton: Vec<u8>,
    leaves: Vec<Leaf>,
    extents: ExtentWriter,
}

impl Layout {
    fn new(temp_dir: Option<Arc<Path>>) -> Self {
        Layout {
            num_docs: 0,
            is_columnar: Vec::new(),
            builder: PageBuilder::default(),
            page_docs_bytes: 0,
            columnar_pages: TempFileScratch::new(temp_dir.clone()),
            columnar_sizes: Vec::new(),
            skeleton: Vec::new(),
            leaves: Vec::new(),
            extents: ExtentWriter::new(temp_dir),
        }
    }

    fn finish_page(&mut self) -> io::Result<()> {
        self.page_docs_bytes = 0;
        let docs = self.builder.docs();
        let page = self.builder.finish();
        self.columnar_sizes.push((page.len(), docs));
        self.columnar_pages.write(&page)
    }

    fn add(&mut self, doc: &[u8], shape: Option<&MergeShape>) -> io::Result<()> {
        let position = self.num_docs;
        self.num_docs += 1;
        if position % 64 == 0 {
            self.is_columnar.push(0);
        }
        // Small documents without long values go to columnar pages, the rest to the log.
        let fits = match shape {
            Some(shape) if self.builder.add_from_shape(doc, shape)? => true,
            _ => {
                doc.len() < SMALL_DOC
                    && split_doc(doc, &mut self.skeleton, &mut self.leaves).is_some()
                    && self.leaves.len() <= MAX_COLUMNAR_VALUES
                    && self
                        .leaves
                        .iter()
                        .all(|leaf| leaf.len <= MAX_COLUMNAR_VALUE)
                    && self.builder.add(doc, &self.skeleton, &self.leaves)
            }
        };
        if !fits {
            return self.extents.add(doc);
        }
        self.is_columnar[position / 64] |= 1 << (position % 64);
        self.page_docs_bytes += doc.len();
        if self.builder.bytes() >= PAGE_SIZE || self.page_docs_bytes >= MAX_COLUMNAR_PAGE_DOCS_BYTES
        {
            self.finish_page()?;
        }
        Ok(())
    }
}

pub(crate) struct TraceDedupWriter {
    out: CountingWriter<WritePtr>,
    level: Option<i32>,
    parameters: ZstdEncoderParameters,
    /// Ids of the fields documents are sorted by, most significant first.
    cluster_fields: Vec<u32>,
    temp_dir: Option<Arc<Path>>,
    /// Documents that arrived in no particular order, kept until `close` can sort them.
    docs: TempFileScratch,
    /// Where each buffered document starts in `docs`, plus the total length.
    offsets: Vec<u64>,
    sort_keys: Vec<u8>,
    sort_key_ends: Vec<u64>,
    found: Vec<usize>,
    /// The id of each document: of buffered documents in the order they arrived, and of
    /// documents that were given in layout order in that order.
    ids: Vec<u32>,
    layout: Layout,
    /// Sort key of the last document that was given in layout order.
    last_key: Vec<u8>,
}

impl TraceDedupWriter {
    pub fn new(
        out: WritePtr,
        level: Option<i32>,
        cluster_fields: Vec<u32>,
        parameters: ZstdEncoderParameters,
    ) -> Self {
        TraceDedupWriter {
            out: CountingWriter::wrap(out),
            level,
            parameters,
            cluster_fields,
            docs: TempFileScratch::default(),
            offsets: vec![0],
            sort_keys: Vec::new(),
            sort_key_ends: Vec::new(),
            found: Vec::new(),
            ids: Vec::new(),
            layout: Layout::new(None),
            last_key: Vec::new(),
            temp_dir: None,
        }
    }

    /// Creates this writer's temporary files in `dir` instead of the system's temporary
    /// directory. The writer must not hold any document yet.
    pub fn with_temp_dir(mut self, dir: &Path) -> Self {
        debug_assert!(self.is_empty());
        self.temp_dir = Some(dir.into());
        self.docs = TempFileScratch::new(self.temp_dir.clone());
        self.layout = Layout::new(self.temp_dir.clone());
        self
    }

    pub fn mem_usage(&self) -> usize {
        self.docs.memory_usage()
            + self.sort_keys.capacity()
            + (self.offsets.capacity() + self.sort_key_ends.capacity()) * 8
            + self.ids.capacity() * 4
    }

    pub fn num_docs(&self) -> u32 {
        self.ids.len() as u32
    }

    fn check_fits(&self, doc: &[u8]) -> io::Result<()> {
        if doc.len() > MAX_DOCUMENT_SIZE || self.ids.len() >= u32::MAX as usize {
            return Err(invalid_input(
                "document or segment too large for the trace_dedup doc store",
            ));
        }
        Ok(())
    }

    /// Buffers a document. Its id is the number of documents added before it.
    pub fn add(&mut self, doc: &[u8]) -> io::Result<()> {
        self.add_as(self.num_docs(), doc)
    }

    /// Buffers a document under the given id. Documents may arrive in any order, as long as
    /// the ids are `0..n` without gaps or repeats by the time the writer is closed.
    pub fn add_as(&mut self, id: u32, doc: &[u8]) -> io::Result<()> {
        self.check_fits(doc)?;
        if self.layout.num_docs > 0 {
            return Err(invalid_input(
                "a trace_dedup doc store that was given documents in layout order cannot buffer \
                 further ones",
            ));
        }
        self.docs.write(doc)?;
        self.offsets.push(self.docs.len());
        self.ids.push(id);
        if !self.cluster_fields.is_empty() {
            append_sort_key(
                doc,
                &self.cluster_fields,
                &mut self.found,
                &mut self.sort_keys,
            );
            self.sort_key_ends.push(self.sort_keys.len() as u64);
        }
        Ok(())
    }

    /// Writes a document that comes next in layout order, which is by sort key and then by
    /// id. Such documents are deduplicated as they arrive and are not buffered.
    fn add_next(&mut self, id: u32, key: &[u8], doc: &MergeDoc) -> io::Result<()> {
        self.check_fits(&doc.bytes)?;
        let in_order = self.offsets.len() == 1
            && self
                .ids
                .last()
                .map_or(true, |&last| (self.last_key.as_slice(), last) < (key, id));
        if !in_order {
            return Err(invalid_input(
                "trace_dedup documents were not given in layout order",
            ));
        }
        self.last_key.clear();
        self.last_key.extend_from_slice(key);
        self.ids.push(id);
        self.layout.add(&doc.bytes, doc.shape.as_deref())
    }

    /// Whether the writer has been given no document yet.
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Appends the live documents of `reader`, keeping their order. The documents are
    /// buffered.
    pub fn copy(
        &mut self,
        reader: &TraceDedupReader,
        alive_bitset: Option<&AliveBitSet>,
    ) -> crate::Result<()> {
        let cache = ScanCache::default();
        for doc in renumbered(reader, alive_bitset, self.num_docs(), None, &cache, 0) {
            let (id, doc) = doc?;
            self.add_as(id, &doc.bytes)?;
        }
        Ok(())
    }

    /// Appends the live documents of each of `sources`, one source after the other in
    /// document id order, and lays them out. The writer must be empty, and cannot buffer
    /// documents afterwards.
    ///
    /// Stores that sort by this writer's fields are read front to back. The documents of the
    /// other stores are sorted first, see [`Unsorted`]. All of them are then merged by sort
    /// key and written as they come.
    pub fn merge(
        &mut self,
        sources: &[(&StoreReader, Option<&AliveBitSet>)],
        remaps: Option<&[Vec<Option<DocId>>]>,
    ) -> crate::Result<()> {
        let cluster_fields = self.cluster_fields.clone();
        let mut first_id = self.num_docs();
        let cache = ScanCache::default();
        let mut streams: Vec<Box<dyn Iterator<Item = crate::Result<(DocId, MergeDoc)>> + '_>> =
            Vec::with_capacity(sources.len() + 1);
        let mut unsorted = Unsorted::new(&cluster_fields, self.temp_dir.clone());
        for (source, &(store, alive_bitset)) in sources.iter().enumerate() {
            let remap = remaps.map(|maps| maps[source].as_slice());
            let Some(reader) = store.trace_dedup() else {
                first_id = unsorted.add_block_store(store, alive_bitset, first_id, remap)?;
                continue;
            };
            let documents = renumbered(reader, alive_bitset, first_id, remap, &cache, source);
            first_id +=
                alive_bitset.map_or(reader.num_docs(), |bitset| bitset.num_alive_docs() as DocId);
            if reader.cluster_fields() == cluster_fields {
                streams.push(Box::new(documents));
            } else {
                for doc in documents {
                    let (id, doc) = doc?;
                    unsorted.push(id, &doc.bytes, None)?;
                }
            }
        }
        if !unsorted.docs.is_empty() {
            streams.push(Box::new(unsorted.into_sorted()?));
        }
        if streams.len() <= 1 {
            for doc in streams.into_iter().flatten() {
                let (id, doc) = doc?;
                self.check_fits(&doc.bytes)?;
                self.ids.push(id);
                self.layout.add(&doc.bytes, doc.shape.as_deref())?;
            }
            return Ok(());
        }
        let mut found = Vec::new();
        // The next document of each source, and those documents by sort key and id.
        let mut next: Vec<Option<MergeDoc>> = vec![None; streams.len()];
        let mut heap = BinaryHeap::with_capacity(streams.len());
        let mut advance = |source: usize,
                           mut key: Vec<u8>,
                           next: &mut Vec<Option<MergeDoc>>,
                           heap: &mut BinaryHeap<Reverse<(Vec<u8>, DocId, usize)>>|
         -> crate::Result<()> {
            if let Some(doc) = streams[source].next() {
                let (id, doc) = doc?;
                key.clear();
                if !cluster_fields.is_empty() {
                    append_sort_key(&doc.bytes, &cluster_fields, &mut found, &mut key);
                }
                next[source] = Some(doc);
                heap.push(Reverse((key, id, source)));
            }
            Ok(())
        };
        for source in 0..next.len() {
            advance(source, Vec::new(), &mut next, &mut heap)?;
        }
        while let Some(Reverse((key, id, source))) = heap.pop() {
            let doc = next[source].take().expect("a queued source has a document");
            self.add_next(id, &key, &doc)?;
            advance(source, key, &mut next, &mut heap)?;
        }
        Ok(())
    }

    /// Lays out and deduplicates the buffered documents, then writes everything and the
    /// footer.
    pub fn close(mut self) -> io::Result<()> {
        if self.offsets.len() > 1 {
            let order = layout_order(
                self.ids.len(),
                |doc| self.ids[doc as usize],
                &self.sort_keys,
                &self.sort_key_ends,
            );
            let mut docs = std::mem::take(&mut self.docs).into_reader()?;
            let mut bytes = Vec::new();
            for &doc in &order {
                let doc = doc as usize;
                let start = self.offsets[doc];
                let len = self.offsets[doc + 1] - start;
                bytes.resize(len as usize, 0);
                read_exact_at(&mut docs, start, &mut bytes)?;
                self.layout.add(&bytes, None)?;
            }
            self.ids = order.iter().map(|&doc| self.ids[doc as usize]).collect();
        }
        if self.layout.builder.docs() > 0 {
            self.layout.finish_page()?;
        }
        let TraceDedupWriter {
            mut out,
            level,
            parameters,
            cluster_fields,
            ids,
            layout,
            ..
        } = self;
        let Layout {
            is_columnar,
            columnar_pages,
            columnar_sizes,
            extents,
            ..
        } = layout;
        let num_docs = ids.len();
        // Document id -> layout position.
        let mut positions = vec![u32::MAX; num_docs];
        for (position, &id) in ids.iter().enumerate() {
            match positions.get_mut(id as usize) {
                Some(slot) if *slot == u32::MAX => *slot = position as u32,
                _ => {
                    return Err(invalid_input(
                        "trace_dedup doc store was given a document id twice, or one past the \
                         number of documents",
                    ))
                }
            }
        }
        drop(ids);
        let mut buffer = Vec::new();
        let frame_compressor =
            |level, dictionary: &[u8]| compressor(level, dictionary, &parameters);

        let mut columnar_dictionary = Vec::new();
        let mut columnar_lens = Vec::with_capacity(columnar_sizes.len());
        if let Some(mut file) = columnar_pages.into_reader()? {
            if columnar_sizes.len() >= MIN_PAGES_FOR_DICTIONARY {
                let stride = columnar_sizes.len() / DICTIONARY_SAMPLE_PAGES;
                let pages = columnar_sizes.iter().scan(0u64, |offset, &(len, _)| {
                    let start = *offset;
                    *offset += len as u64;
                    Some((start, len))
                });
                for (start, len) in pages.step_by(stride).take(DICTIONARY_SAMPLE_PAGES) {
                    let old_len = columnar_dictionary.len();
                    if old_len + len > MAX_DICTIONARY {
                        break;
                    }
                    columnar_dictionary.resize(old_len + len, 0);
                    file.seek(SeekFrom::Start(start))?;
                    file.read_exact(&mut columnar_dictionary[old_len..])?;
                }
            }
            file.rewind()?;
            let mut pages = BufReader::with_capacity(1 << 20, file);
            let mut page = Vec::new();
            let mut page_compressor = frame_compressor(level, &columnar_dictionary)?;
            for &(len, _) in &columnar_sizes {
                page.resize(len, 0);
                pages.read_exact(&mut page)?;
                columnar_lens.push(write_block(
                    &mut out,
                    &page,
                    &mut page_compressor,
                    &mut buffer,
                )?);
            }
        }

        let (log, recipes, restored) = extents.finish();
        let log_dictionary = restored_dictionary(&restored, &log, MAX_DICTIONARY);
        drop(restored);
        let mut page_compressor = frame_compressor(level, &log_dictionary)?;
        let mut log_lens = Vec::with_capacity((log.len() / PAGE_SIZE as u64) as usize + 1);
        for page in log.pages(PAGE_SIZE) {
            log_lens.push(write_block(
                &mut out,
                page,
                &mut page_compressor,
                &mut buffer,
            )?);
        }
        let log_len = log.len();
        drop(log);

        // Directory: the extents of each large document, in layout order. Offsets are stored
        // relative to the end of the previous extent, which is zero for most of them.
        let mut directory_compressor = frame_compressor(Some(DIRECTORY_COMPRESSION_LEVEL), &[])?;
        let mut directory_lens = Vec::with_capacity(recipes.len() / DIRECTORY_BLOCK_DOCS + 1);
        let (mut block, mut recipe) = (Vec::new(), Vec::new());
        for first in (0..recipes.len()).step_by(DIRECTORY_BLOCK_DOCS) {
            block.clear();
            for doc in first..recipes.len().min(first + DIRECTORY_BLOCK_DOCS) {
                recipe.clear();
                let mut previous_end = 0i64;
                for &(offset, len) in recipes.of(doc) {
                    write_vint(&mut recipe, zigzag(offset as i64 - previous_end));
                    write_vint(&mut recipe, u64::from(len));
                    previous_end = offset as i64 + i64::from(len);
                }
                write_vint(&mut block, recipe.len() as u64);
                block.extend_from_slice(&recipe);
            }
            directory_lens.push(write_block(
                &mut out,
                &block,
                &mut directory_compressor,
                &mut buffer,
            )?);
        }
        drop(recipes);

        let mut metadata = vec![FORMAT_VERSION];
        write_vint(&mut metadata, num_docs as u64);
        write_vint(&mut metadata, PAGE_SIZE as u64);
        write_vint(&mut metadata, log_len);
        write_vint(&mut metadata, DIRECTORY_BLOCK_DOCS as u64);
        write_vint(&mut metadata, cluster_fields.len() as u64);
        for &field in &cluster_fields {
            write_vint(&mut metadata, u64::from(field));
        }
        write_vint(&mut metadata, columnar_lens.len() as u64);
        for (&len, &(_, docs_in_page)) in columnar_lens.iter().zip(&columnar_sizes) {
            write_vint(&mut metadata, len);
            write_vint(&mut metadata, docs_in_page as u64);
        }
        write_vint(&mut metadata, log_lens.len() as u64);
        for &len in &log_lens {
            write_vint(&mut metadata, len);
        }
        write_vint(&mut metadata, directory_lens.len() as u64);
        for &len in &directory_lens {
            write_vint(&mut metadata, len);
        }
        // The position map is left out when documents are laid out in id order.
        let reordered = positions
            .iter()
            .enumerate()
            .any(|(id, &position)| id != position as usize);
        metadata.push(u8::from(reordered));
        if reordered {
            let mut previous = -1i64;
            for &position in &positions {
                write_vint(&mut metadata, zigzag(i64::from(position) - previous - 1));
                previous = i64::from(position);
            }
        }
        metadata.push(u8::from(!columnar_lens.is_empty()));
        if !columnar_lens.is_empty() {
            for word in &is_columnar {
                metadata.extend_from_slice(&word.to_le_bytes());
            }
        }
        write_vint(&mut metadata, columnar_dictionary.len() as u64);
        metadata.extend_from_slice(&columnar_dictionary);
        write_vint(&mut metadata, log_dictionary.len() as u64);
        metadata.extend_from_slice(&log_dictionary);

        let metadata_offset = out.written_bytes();
        let mut metadata_compressor = frame_compressor(Some(METADATA_COMPRESSION_LEVEL), &[])?;
        write_block(&mut out, &metadata, &mut metadata_compressor, &mut buffer)?;
        DocStoreFooter::new(metadata_offset, Decompressor::TraceDedup, false)
            .serialize(&mut out)?;
        out.terminate()
    }
}
