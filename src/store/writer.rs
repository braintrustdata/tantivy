use std::io;
use std::path::Path;
use std::sync::Arc;

use common::BinarySerializable;

use super::compressors::Compressor;
use super::StoreReader;
use crate::directory::WritePtr;
use crate::fastfield::AliveBitSet;
use crate::schema::document::{BinaryDocumentSerializer, Document};
use crate::schema::Schema;
use crate::store::store_compressor::BlockCompressor;
use crate::DocId;

/// Write tantivy's [`Store`](./index.html)
///
/// Contrary to the other components of `tantivy`,
/// the store is written to disc as document as being added,
/// as opposed to when the segment is getting finalized.
///
/// The skip list index on the other hand, is built in memory.
pub struct StoreWriter {
    compressor: Compressor,
    block_size: usize,
    num_docs_in_current_block: DocId,
    current_block: Vec<u8>,
    doc_pos: Vec<u32>,
    sink: Sink,
}

enum Sink {
    Blocks(BlockCompressor),
    /// The store is not made of blocks. `current_block` is only the buffer a document is
    /// serialized into before it is handed over.
    #[cfg(all(feature = "zstd-compression", feature = "mmap"))]
    TraceDedup(super::trace_dedup::TraceDedupWriter),
}

impl StoreWriter {
    /// Create a store writer.
    ///
    /// The store writer will writes blocks on disc as
    /// document are added.
    pub fn new(
        writer: WritePtr,
        compressor: Compressor,
        block_size: usize,
        dedicated_thread: bool,
        dictionary: Option<Arc<[u8]>>,
    ) -> io::Result<StoreWriter> {
        Self::new_with_zstd_parameters(
            writer,
            compressor,
            block_size,
            dedicated_thread,
            dictionary,
            &Default::default(),
        )
    }

    /// Creates a writer with runtime encoder overrides, without changing store metadata.
    /// Invalid Zstd parameters are returned as errors during compressor construction.
    pub fn new_with_zstd_parameters(
        writer: WritePtr,
        compressor: Compressor,
        block_size: usize,
        dedicated_thread: bool,
        dictionary: Option<Arc<[u8]>>,
        parameters: &super::ZstdEncoderParameters,
    ) -> io::Result<StoreWriter> {
        Self::new_with_optional_schema(
            writer,
            compressor,
            block_size,
            dedicated_thread,
            dictionary,
            parameters,
            None,
        )
    }

    /// Creates a writer that knows the schema of the documents it will store.
    /// [`Compressor::TraceDedup`] requires the `mmap` feature to write and uses the schema
    /// to find the fields it sorts documents by.
    pub fn new_with_schema(
        writer: WritePtr,
        compressor: Compressor,
        block_size: usize,
        dedicated_thread: bool,
        dictionary: Option<Arc<[u8]>>,
        parameters: &super::ZstdEncoderParameters,
        schema: &Schema,
    ) -> io::Result<StoreWriter> {
        Self::new_with_optional_schema(
            writer,
            compressor,
            block_size,
            dedicated_thread,
            dictionary,
            parameters,
            Some(schema),
        )
    }

    /// Creates the temporary files of a [`Compressor::TraceDedup`] writer in `dir` instead of
    /// the system's temporary directory. Other writers have none. Call it before adding
    /// documents.
    pub fn with_temp_dir(mut self, _dir: &Path) -> Self {
        self.sink = match self.sink {
            #[cfg(all(feature = "zstd-compression", feature = "mmap"))]
            Sink::TraceDedup(writer) => Sink::TraceDedup(writer.with_temp_dir(_dir)),
            sink => sink,
        };
        self
    }

    fn new_with_optional_schema(
        writer: WritePtr,
        compressor: Compressor,
        block_size: usize,
        dedicated_thread: bool,
        dictionary: Option<Arc<[u8]>>,
        parameters: &super::ZstdEncoderParameters,
        _schema: Option<&Schema>,
    ) -> io::Result<StoreWriter> {
        let sink = match &compressor {
            #[cfg(all(feature = "zstd-compression", feature = "mmap"))]
            Compressor::TraceDedup(settings) => {
                let cluster_fields = match _schema {
                    Some(schema) => settings.cluster_fields(schema)?,
                    None if settings.cluster_by.is_empty() => Vec::new(),
                    None => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "a trace_dedup doc store with cluster_by fields needs the schema, use \
                             StoreWriter::new_with_schema",
                        ))
                    }
                };
                Sink::TraceDedup(super::trace_dedup::TraceDedupWriter::new(
                    writer,
                    settings.compression_level,
                    cluster_fields,
                    parameters.clone(),
                ))
            }
            #[cfg(all(feature = "zstd-compression", not(feature = "mmap")))]
            Compressor::TraceDedup(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "writing trace_dedup stores requires the mmap feature",
                ));
            }
            _ => Sink::Blocks(BlockCompressor::new(
                compressor.clone(),
                writer,
                dedicated_thread,
                dictionary,
                parameters,
            )?),
        };
        Ok(StoreWriter {
            compressor,
            block_size,
            num_docs_in_current_block: 0,
            doc_pos: Vec::new(),
            current_block: Vec::new(),
            sink,
        })
    }

    pub(crate) fn compressor(&self) -> Compressor {
        self.compressor.clone()
    }

    /// Whether this writes a [`Compressor::TraceDedup`] store.
    pub(crate) fn is_trace_dedup(&self) -> bool {
        match &self.sink {
            Sink::Blocks(_) => false,
            #[cfg(all(feature = "zstd-compression", feature = "mmap"))]
            Sink::TraceDedup(_) => true,
        }
    }

    /// The memory used (inclusive childs)
    pub fn mem_usage(&self) -> usize {
        let buffered = match &self.sink {
            Sink::Blocks(_) => 0,
            #[cfg(all(feature = "zstd-compression", feature = "mmap"))]
            Sink::TraceDedup(writer) => writer.mem_usage(),
        };
        buffered
            + self.current_block.capacity()
            + self.doc_pos.capacity() * std::mem::size_of::<u32>()
    }

    /// Checks if the current block is full, and if so, compresses and flushes it.
    fn check_flush_block(&mut self) -> io::Result<()> {
        // this does not count the VInt storing the index lenght itself, but it is negligible in
        // front of everything else.
        let index_len = self.doc_pos.len() * std::mem::size_of::<usize>();
        if self.current_block.len() + index_len > self.block_size {
            self.send_current_block_to_compressor()?;
        }
        Ok(())
    }

    /// Flushes current uncompressed block and sends to compressor.
    fn send_current_block_to_compressor(&mut self) -> io::Result<()> {
        let block_compressor = match &mut self.sink {
            Sink::Blocks(block_compressor) => block_compressor,
            #[cfg(all(feature = "zstd-compression", feature = "mmap"))]
            Sink::TraceDedup(_) => return Ok(()),
        };
        // We don't do anything if the current block is empty to begin with.
        if self.current_block.is_empty() {
            return Ok(());
        }

        let size_of_u32 = std::mem::size_of::<u32>();
        self.current_block
            .reserve((self.doc_pos.len() + 1) * size_of_u32);

        for pos in self.doc_pos.iter() {
            pos.serialize(&mut self.current_block)?;
        }
        (self.doc_pos.len() as u32).serialize(&mut self.current_block)?;

        block_compressor
            .compress_block_and_write(&self.current_block, self.num_docs_in_current_block)?;
        self.doc_pos.clear();
        self.current_block.clear();
        self.num_docs_in_current_block = 0;
        Ok(())
    }

    /// Store a new document.
    ///
    /// The document id is implicitly the current number
    /// of documents.
    pub fn store<D: Document>(&mut self, document: &D, schema: &Schema) -> io::Result<()> {
        #[cfg(all(feature = "zstd-compression", feature = "mmap"))]
        if let Sink::TraceDedup(writer) = &mut self.sink {
            self.current_block.clear();
            BinaryDocumentSerializer::new(&mut self.current_block, schema)
                .serialize_doc(document)?;
            return writer.add(&self.current_block);
        }
        self.doc_pos.push(self.current_block.len() as u32);

        let mut serializer = BinaryDocumentSerializer::new(&mut self.current_block, schema);
        serializer.serialize_doc(document)?;

        self.num_docs_in_current_block += 1;
        self.check_flush_block()?;
        Ok(())
    }

    /// Store bytes of a serialized document.
    ///
    /// The document id is implicitly the current number
    /// of documents.
    pub fn store_bytes(&mut self, serialized_document: &[u8]) -> io::Result<()> {
        #[cfg(all(feature = "zstd-compression", feature = "mmap"))]
        if let Sink::TraceDedup(writer) = &mut self.sink {
            return writer.add(serialized_document);
        }
        self.doc_pos.push(self.current_block.len() as u32);
        self.current_block.extend_from_slice(serialized_document);
        self.num_docs_in_current_block += 1;
        self.check_flush_block()?;
        Ok(())
    }

    /// Stacks a store reader on top of the documents written so far.
    /// This method is an optimization compared to iterating over the documents
    /// in the store and adding them one by one, as the store's data will
    /// not be decompressed and then recompressed.
    ///
    /// A [`Compressor::TraceDedup`] store has no blocks to stack. If this writer or
    /// `store_reader` is one, the documents are added one by one.
    pub fn stack(&mut self, store_reader: StoreReader) -> io::Result<()> {
        // We flush the current block first before stacking
        self.send_current_block_to_compressor()?;
        match &mut self.sink {
            Sink::Blocks(block_compressor) if !store_reader.is_trace_dedup() => {
                block_compressor.stack_reader(store_reader)?;
            }
            _ => self.copy(&store_reader, None).map_err(io::Error::other)?,
        }
        Ok(())
    }

    /// Appends every live document of `store_reader`, keeping their order.
    pub(crate) fn copy(
        &mut self,
        store_reader: &StoreReader,
        alive_bitset: Option<&AliveBitSet>,
    ) -> crate::Result<()> {
        // Between two trace_dedup stores, documents are handed over in the order the source
        // keeps them, which is much cheaper to read than document id order.
        #[cfg(all(feature = "zstd-compression", feature = "mmap"))]
        if let (Sink::TraceDedup(writer), Some(reader)) =
            (&mut self.sink, store_reader.trace_dedup())
        {
            return writer.copy(reader, alive_bitset);
        }
        for doc_bytes in store_reader.iter_raw(alive_bitset) {
            self.store_bytes(&doc_bytes?)?;
        }
        Ok(())
    }

    /// Appends the live documents of every store in `sources`, one store after the other.
    ///
    /// An empty [`Compressor::TraceDedup`] writer lays the documents out as it reads them and
    /// takes no further documents afterwards. Stores that sort their documents by the same
    /// fields as it does are read front to back. The others are read once to sort their
    /// documents, and their large documents a second time, in place of buffering them.
    pub fn copy_all(
        &mut self,
        sources: &[(&StoreReader, Option<&AliveBitSet>)],
    ) -> crate::Result<()> {
        self.copy_all_with_mapping(sources, None)
    }

    pub(crate) fn copy_all_with_mapping(
        &mut self,
        sources: &[(&StoreReader, Option<&AliveBitSet>)],
        remaps: Option<&[Vec<Option<DocId>>]>,
    ) -> crate::Result<()> {
        #[cfg(all(feature = "zstd-compression", feature = "mmap"))]
        if let Sink::TraceDedup(writer) = &mut self.sink {
            if writer.is_empty() {
                return writer.merge(sources, remaps);
            }
        }
        if remaps.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "doc id remapping requires an empty trace_dedup writer",
            )
            .into());
        }
        for &(source, alive_bitset) in sources {
            self.copy(source, alive_bitset)?;
        }
        Ok(())
    }

    /// Finalized the store writer.
    ///
    /// Compress the last unfinished block if any,
    /// and serializes the skip list index on disc.
    pub fn close(mut self) -> io::Result<()> {
        self.send_current_block_to_compressor()?;
        match self.sink {
            Sink::Blocks(block_compressor) => block_compressor.close(),
            #[cfg(all(feature = "zstd-compression", feature = "mmap"))]
            Sink::TraceDedup(writer) => writer.close(),
        }
    }
}
