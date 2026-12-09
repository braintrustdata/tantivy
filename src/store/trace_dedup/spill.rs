//! Append-only scratch space that moves from memory to an unnamed temporary file once it
//! outgrows its limit.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::ops::Deref;
use std::path::Path;
use std::sync::Arc;

/// When scratch space moves from memory to disk, and where its files go.
#[derive(Clone)]
pub(super) struct Spill {
    /// The number of bytes a buffer keeps in memory before it moves to disk. Builds without
    /// the `mmap` feature never spill.
    pub limit: usize,
    /// The directory the unnamed temporary files are created in, or the system's when `None`.
    pub dir: Option<Arc<Path>>,
}

fn temp_file(dir: Option<&Path>) -> io::Result<File> {
    match dir {
        Some(dir) => tempfile::tempfile_in(dir),
        None => tempfile::tempfile(),
    }
}

pub(super) struct TempFileScratch {
    dir: Option<Arc<Path>>,
    file: Option<BufWriter<File>>,
    len: u64,
}

impl TempFileScratch {
    pub fn new(dir: Option<Arc<Path>>) -> Self {
        Self {
            dir,
            file: None,
            len: 0,
        }
    }

    pub fn write(&mut self, bytes: &[u8]) -> io::Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let file = match &mut self.file {
            Some(file) => file,
            None => self.file.insert(BufWriter::with_capacity(
                1 << 20,
                temp_file(self.dir.as_deref())?,
            )),
        };
        file.write_all(bytes)?;
        self.len += bytes.len() as u64;
        Ok(())
    }

    pub fn into_reader(self) -> io::Result<Option<File>> {
        self.file
            .map(|file| file.into_inner().map_err(|error| error.into_error()))
            .transpose()
    }
}

pub(super) struct SpillBuffer {
    memory: Vec<u8>,
    spill: Spill,
    len: u64,
    #[cfg(feature = "mmap")]
    file: Option<io::BufWriter<std::fs::File>>,
}

impl SpillBuffer {
    pub fn new(spill: Spill) -> Self {
        SpillBuffer {
            memory: Vec::new(),
            spill,
            len: 0,
            #[cfg(feature = "mmap")]
            file: None,
        }
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn memory_usage(&self) -> usize {
        self.memory.capacity()
    }

    pub fn write(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.len += bytes.len() as u64;
        #[cfg(feature = "mmap")]
        {
            if self.file.is_none() && self.memory.len() + bytes.len() > self.spill.limit {
                let mut file =
                    io::BufWriter::with_capacity(1 << 20, temp_file(self.spill.dir.as_deref())?);
                file.write_all(&self.memory)?;
                self.memory = Vec::new();
                self.file = Some(file);
            }
            if let Some(file) = &mut self.file {
                return file.write_all(bytes);
            }
        }
        self.memory.extend_from_slice(bytes);
        Ok(())
    }

    pub fn freeze(self) -> io::Result<Frozen> {
        #[cfg(feature = "mmap")]
        if let Some(file) = self.file {
            let file = file.into_inner().map_err(|error| error.into_error())?;
            // The file is unnamed and owned by this process, so nothing else can change it
            // while it is mapped.
            let map = unsafe { memmap2::Mmap::map(&file)? };
            return Ok(Frozen::Mapped(map));
        }
        Ok(Frozen::Memory(self.memory))
    }
}

pub(super) enum Frozen {
    Memory(Vec<u8>),
    #[cfg(feature = "mmap")]
    Mapped(memmap2::Mmap),
}

// Neither a vector's buffer nor a mapping moves when the value that owns it does.
unsafe impl common::StableDeref for Frozen {}

impl Deref for Frozen {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Frozen::Memory(bytes) => bytes,
            #[cfg(feature = "mmap")]
            Frozen::Mapped(map) => map,
        }
    }
}

const CHUNK: usize = if cfg!(test) { 64 << 10 } else { 16 << 20 };

pub(super) struct MappedLog {
    #[cfg(feature = "mmap")]
    chunks: Vec<memmap2::MmapMut>,
    #[cfg(not(feature = "mmap"))]
    chunks: Vec<Vec<u8>>,
    len: u64,
    #[cfg(feature = "mmap")]
    spill: Spill,
    #[cfg(feature = "mmap")]
    file: Option<std::fs::File>,
}

impl MappedLog {
    pub fn new(_spill: Spill) -> Self {
        Self {
            chunks: Vec::new(),
            len: 0,
            #[cfg(feature = "mmap")]
            spill: _spill,
            #[cfg(feature = "mmap")]
            file: None,
        }
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    #[cfg(feature = "mmap")]
    fn extend(&mut self) -> io::Result<()> {
        let file = match &self.file {
            Some(file) => file,
            None => self.file.insert(temp_file(self.spill.dir.as_deref())?),
        };
        let offset = self.len;
        file.set_len(offset + CHUNK as u64)?;
        // The unnamed file is private to this log. It only grows, and the new range has
        // no overlap with any existing mapping.
        let map = unsafe {
            memmap2::MmapOptions::new()
                .offset(offset)
                .len(CHUNK)
                .map_mut(file)?
        };
        self.chunks.push(map);
        Ok(())
    }

    pub fn write(&mut self, mut bytes: &[u8]) -> io::Result<()> {
        while !bytes.is_empty() {
            let filled = (self.len % CHUNK as u64) as usize;
            if filled == 0 {
                #[cfg(feature = "mmap")]
                self.extend()?;
                #[cfg(not(feature = "mmap"))]
                self.chunks.push(Vec::new());
            }
            let take = bytes.len().min(CHUNK - filled);
            let chunk = self.chunks.last_mut().unwrap();
            #[cfg(feature = "mmap")]
            chunk[filled..filled + take].copy_from_slice(&bytes[..take]);
            #[cfg(not(feature = "mmap"))]
            chunk.extend_from_slice(&bytes[..take]);
            self.len += take as u64;
            bytes = &bytes[take..];
        }
        Ok(())
    }

    fn chunk(&self, index: usize) -> &[u8] {
        let filled = (self.len - index as u64 * CHUNK as u64).min(CHUNK as u64);
        &self.chunks[index][..filled as usize]
    }

    /// The bytes at `offset`: `len` of them, or fewer if they run into the next chunk.
    pub fn slice(&self, offset: u64, len: usize) -> &[u8] {
        let chunk = self.chunk((offset / CHUNK as u64) as usize);
        let start = (offset % CHUNK as u64) as usize;
        &chunk[start..chunk.len().min(start + len)]
    }

    /// The bytes that end at `end`: `len` of them, or fewer if they start in the previous
    /// chunk. `end` must not be zero.
    pub fn slice_before(&self, end: u64, len: usize) -> &[u8] {
        let chunk = self.chunk(((end - 1) / CHUNK as u64) as usize);
        let stop = ((end - 1) % CHUNK as u64) as usize + 1;
        &chunk[stop.saturating_sub(len)..stop]
    }

    pub fn copy_to(&self, mut offset: u64, mut len: usize, out: &mut Vec<u8>) {
        while len > 0 {
            let bytes = self.slice(offset, len);
            out.extend_from_slice(bytes);
            offset += bytes.len() as u64;
            len -= bytes.len();
        }
    }

    /// The content cut into pages of `page_size` bytes, which must divide the chunk size.
    pub fn pages(&self, page_size: usize) -> impl Iterator<Item = &[u8]> {
        debug_assert_eq!(CHUNK % page_size, 0);
        (0..self.chunks.len()).flat_map(move |index| self.chunk(index).chunks(page_size))
    }
}
