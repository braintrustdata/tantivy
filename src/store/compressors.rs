use std::io;

use serde::{Deserialize, Deserializer, Serialize};

/// Compressor can be used on `IndexSettings` to choose
/// the compressor used to compress the doc store.
///
/// The default is Lz4Block, but also depends on the enabled feature flags.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Compressor {
    /// No compression
    None,
    /// Use the lz4 compressor (block format)
    #[cfg(feature = "lz4-compression")]
    Lz4,
    /// Use the zstd compressor
    #[cfg(feature = "zstd-compression")]
    Zstd(ZstdCompressor),
    /// Stores each distinct run of bytes once per segment, for documents that repeat each
    /// other, such as the spans of an LLM trace. See [`TraceDedupCompressor`].
    #[cfg(feature = "zstd-compression")]
    TraceDedup(TraceDedupCompressor),
}

impl Serialize for Compressor {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where S: serde::Serializer {
        match self {
            Compressor::None => serializer.serialize_str("none"),
            #[cfg(feature = "lz4-compression")]
            Compressor::Lz4 => serializer.serialize_str("lz4"),
            #[cfg(feature = "zstd-compression")]
            Compressor::Zstd(zstd) => {
                if let Some(dictionary) = &zstd.dictionary {
                    if !ZstdDictionary::is_safe_and_encodable_relative_path(dictionary.path()) {
                        return Err(serde::ser::Error::custom(format!(
                            "dictionary_path must be a plain path relative to the index directory \
                             (no leading '/', no '..' components, and no ','), got {:?}",
                            dictionary.path()
                        )));
                    }
                }
                serializer.serialize_str(&zstd.ser_to_string())
            }
            #[cfg(feature = "zstd-compression")]
            Compressor::TraceDedup(trace_dedup) => serializer.serialize_str(
                &trace_dedup
                    .ser_to_string()
                    .map_err(serde::ser::Error::custom)?,
            ),
        }
    }
}

impl<'de> Deserialize<'de> for Compressor {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where D: Deserializer<'de> {
        let buf = String::deserialize(deserializer)?;
        let compressor = match buf.as_str() {
            "none" => Compressor::None,
            #[cfg(feature = "lz4-compression")]
            "lz4" => Compressor::Lz4,
            #[cfg(not(feature = "lz4-compression"))]
            "lz4" => {
                return Err(serde::de::Error::custom(
                    "unsupported variant `lz4`, please enable Tantivy's `lz4-compression` feature",
                ))
            }
            #[cfg(feature = "zstd-compression")]
            _ if buf.starts_with("trace_dedup") => Compressor::TraceDedup(
                TraceDedupCompressor::deser_from_str(&buf).map_err(serde::de::Error::custom)?,
            ),
            #[cfg(not(feature = "zstd-compression"))]
            _ if buf.starts_with("trace_dedup") => {
                return Err(serde::de::Error::custom(
                    "unsupported variant `trace_dedup`, please enable Tantivy's \
                     `zstd-compression` feature",
                ))
            }
            #[cfg(feature = "zstd-compression")]
            _ if buf.starts_with("zstd") => Compressor::Zstd(
                ZstdCompressor::deser_from_str(&buf).map_err(serde::de::Error::custom)?,
            ),
            #[cfg(not(feature = "zstd-compression"))]
            _ if buf.starts_with("zstd") => {
                return Err(serde::de::Error::custom(
                    "unsupported variant `zstd`, please enable Tantivy's `zstd-compression` \
                     feature",
                ))
            }
            _ => {
                return Err(serde::de::Error::unknown_variant(
                    &buf,
                    &[
                        "none",
                        #[cfg(feature = "lz4-compression")]
                        "lz4",
                        #[cfg(feature = "zstd-compression")]
                        "zstd",
                        #[cfg(feature = "zstd-compression")]
                        "zstd(compression_level=5)",
                        #[cfg(feature = "zstd-compression")]
                        "trace_dedup",
                        #[cfg(feature = "zstd-compression")]
                        "trace_dedup(compression_level=3,cluster_by=trace_id+created)",
                    ],
                ));
            }
        };

        Ok(compressor)
    }
}

/// A zstd dictionary a doc store was (or should be) compressed with. Owns everything about how a
/// dictionary is stored, named, and resolved -- callers hand over raw bytes (`seed`) or a
/// recorded path (via `meta.json`, deserialized as `Path`); they never need to know the on-disk
/// naming convention or write the file themselves.
///
/// The dictionary's raw bytes are never part of `meta.json` -- only a `Directory`-relative path
/// is ever persisted (see `Serialize`/`Deserialize` below), resolved via `Directory::atomic_read`.
///
/// The path itself *is* content-addressed (SHA-256 of the raw bytes, see `seed`): two different
/// dictionaries must never compare equal as `IndexSettings` (`PartialEq` here is path-based),
/// since merges rely on that equality to detect a real mismatch instead of silently combining
/// incompatible segments. `seed` is the *only* way to produce a `Loaded` value -- no
/// `from_bytes`-style constructor exists, since one would let path and bytes be paired
/// inconsistently, defeating that guarantee. A `Path`, which can come from anywhere (`meta.json`,
/// direct construction), must at least be named like one (see `load_cached`).
///
/// `SegmentUpdater::list_files` protects `path()` from garbage collection for any `Directory` that
/// routes GC through it (i.e. anything wrapped in `ManagedDirectory`, which is every `Index`).
/// Directory implementations that run their own GC outside of that path are not covered and must
/// protect the dictionary file themselves.
#[derive(Clone, Debug)]
pub enum ZstdDictionary {
    /// Not yet resolved to bytes; `path` is where to load them from via `Directory::atomic_read`.
    /// This is what deserializing from `meta.json` always produces.
    Path(String),
    /// Bytes already known, always via `seed`, which computes `path` from `bytes` itself so the
    /// two can never disagree.
    ///
    /// Wraps a private-field struct rather than named fields directly: enum variant fields
    /// always share the enum's own `pub` visibility (Rust has no per-field visibility on enum
    /// variants), so `path`/`bytes` living right on `Loaded` would make it publicly
    /// constructible with a mismatched pair -- unlike `Path` above, that mismatch is never
    /// checked (`load` returns `bytes` straight through, see below), so it would silently
    /// defeat the invariant this type exists to hold. Routing through `LoadedZstdDictionary`,
    /// whose fields are private to this module, makes `seed` the only way to produce one.
    Loaded(LoadedZstdDictionary),
}

/// The bytes-known payload of `ZstdDictionary::Loaded`, split out into its own type purely so
/// `path`/`bytes` can be private -- enum fields can't be, but struct fields can. `seed` (below)
/// is the only code with module-private access, and it's the only place a value of this type is
/// ever built, so `path` and `bytes` can never disagree.
#[derive(Clone, Debug)]
pub struct LoadedZstdDictionary {
    path: String,
    bytes: std::sync::Arc<[u8]>,
}

// Not feature-gated: `ZstdDictionary` sits behind `Option<ZstdDictionary>` on the never-gated
// `ZstdCompressor` struct, whose derived `PartialEq`/`Eq`/`Serialize`/`Deserialize` therefore
// need `ZstdDictionary` to implement those traits (and thus need `path()`) unconditionally, not
// just when the `zstd-compression` feature happens to be enabled.
impl ZstdDictionary {
    /// The `Directory`-relative path of this dictionary's file, regardless of whether the bytes
    /// have been loaded yet.
    pub fn path(&self) -> &str {
        match self {
            ZstdDictionary::Path(path) => path,
            ZstdDictionary::Loaded(loaded) => &loaded.path,
        }
    }
}

#[cfg(feature = "zstd-compression")]
impl ZstdDictionary {
    /// Rejects absolute paths, `..`/`.` components (would escape the index directory via
    /// `Directory::resolve_path`'s unchecked `root_path.join`), and `,` (collides with
    /// `zstd(opt=val,...)`'s option separator). `ZstdDictionary` is the only thing that ever
    /// opens a dictionary file (`load`/`load_internal`/`seed`), so it's the natural place to own
    /// what counts as a safe path -- every other caller of this check (`Compressor::serialize`,
    /// `ZstdCompressor::deser_from_str`) is validating a path *before* it becomes a
    /// `ZstdDictionary`.
    pub(crate) fn is_safe_and_encodable_relative_path(path: &str) -> bool {
        let as_path = std::path::Path::new(path);
        !as_path.is_absolute()
            && as_path
                .components()
                .all(|component| matches!(component, std::path::Component::Normal(_)))
            && !path.contains(',')
    }

    /// Returns the dictionary's raw bytes, loading and decompressing them from `directory` if not
    /// already known.
    pub fn load(&self, directory: &dyn crate::Directory) -> io::Result<std::sync::Arc<[u8]>> {
        match self {
            ZstdDictionary::Loaded(loaded) => Ok(loaded.bytes.clone()),
            ZstdDictionary::Path(path) => Self::load_internal(directory, path),
        }
    }

    /// [`ZstdDictionary::load`], for callers on an async runtime: the dictionary file is read via
    /// `Directory::atomic_read_async` instead of blocking the calling thread, so the read can
    /// overlap with whatever else that caller is doing (in practice: the doc store's own footer
    /// and skip index reads, which share nothing with this).
    ///
    /// Only the read differs. Path validation, the process-wide cache lookup, and the
    /// decompress-and-cache tail are the same code as the blocking path (see `load_internal`
    /// and `load_internal_async`) -- those are where a divergence between the two would be a
    /// correctness bug, so they are deliberately not duplicated.
    ///
    /// Note that the decompression still runs on the calling task; it is CPU-bound and cannot be
    /// awaited.
    pub async fn load_async(
        &self,
        directory: &dyn crate::Directory,
    ) -> io::Result<std::sync::Arc<[u8]>> {
        match self {
            ZstdDictionary::Loaded(loaded) => Ok(loaded.bytes.clone()),
            ZstdDictionary::Path(path) => Self::load_internal_async(directory, path).await,
        }
    }

    /// Reads and decompresses dictionary bytes from `path` via `directory`. The mechanical core
    /// shared by `load` (this dictionary's own path) and by segment-open resolution, which must
    /// load from a specific *segment's own recorded* path (`SegmentMeta::docstore_dictionary_path`)
    /// rather than this dictionary's path -- the two can differ if an index's dictionary setting
    /// ever changes after a segment was written, and a segment must always be read back with
    /// whatever it was actually compressed against, not the index's current setting.
    pub(crate) fn load_internal(
        directory: &dyn crate::Directory,
        path: &str,
    ) -> io::Result<std::sync::Arc<[u8]>> {
        if let Some(bytes) = Self::load_cached(path)? {
            return Ok(bytes);
        }
        let compressed = directory
            .atomic_read(std::path::Path::new(path))
            .map_err(open_read_error_to_io_error)?;
        Self::decompress_and_cache(path, &compressed)
    }

    /// [`ZstdDictionary::load_internal`], awaiting the read rather than blocking on it. See
    /// `load_async`.
    pub(crate) async fn load_internal_async(
        directory: &dyn crate::Directory,
        path: &str,
    ) -> io::Result<std::sync::Arc<[u8]>> {
        if let Some(bytes) = Self::load_cached(path)? {
            return Ok(bytes);
        }
        let compressed = directory
            .atomic_read_async(std::path::Path::new(path))
            .await
            .map_err(open_read_error_to_io_error)?;
        Self::decompress_and_cache(path, &compressed)
    }

    /// Everything the blocking and awaiting loads do *before* the read: validate the path, then
    /// try the process-wide cache. Performs no I/O, so both paths share it verbatim.
    ///
    /// The cache is keyed by path alone, which is only safe because paths are content-addressed.
    /// A fixed literal name (this fork's previous design) would let two indexes in one process
    /// serve each other's dictionary, so the path must be named the way `seed` names it. The
    /// content is not re-hashed against the name: `seed` is the only writer, and hashing a
    /// multi-megabyte dictionary on every cold load costs more than decompressing it.
    fn load_cached(path: &str) -> io::Result<Option<std::sync::Arc<[u8]>>> {
        if !Self::is_safe_and_encodable_relative_path(path) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "dictionary_path must be a plain path relative to the index directory (no \
                     leading '/', no '..' components, and no ','), got {path:?}"
                ),
            ));
        }
        if !is_content_addressed_dictionary_path(path) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "dictionary_path must be named by content (dict-<sha256 hex>.bin.zst, see \
                     `ZstdDictionary::seed`), got {path:?}"
                ),
            ));
        }

        Ok(super::dictionary_cache::get(path))
    }

    /// Everything the blocking and awaiting loads do *after* the read: decompress and cache.
    /// CPU-bound only, no I/O, so both paths share it verbatim.
    fn decompress_and_cache(path: &str, compressed: &[u8]) -> io::Result<std::sync::Arc<[u8]>> {
        let bytes: std::sync::Arc<[u8]> =
            std::sync::Arc::from(super::decompress_whole(compressed)?);

        // Racing with another thread's concurrent miss for the same path is fine: both decompress
        // independently and both inserts are content-identical (the path is content-addressed),
        // so simply overwriting is correct -- no need for single-flight coordination here.
        super::dictionary_cache::insert(path, &bytes);

        Ok(bytes)
    }

    /// Seeds a brand-new index's dictionary: derives a content-addressed path from a SHA-256 of
    /// `bytes`, writes them zstd-compressed to `directory` at that path, and returns the
    /// resulting `ZstdDictionary` (already `Loaded`, since the caller's bytes are used directly
    /// rather than immediately reading them back). This is the *only* thing tantivy can't do on
    /// its own when creating a new index: the actual dictionary bytes have to come from the
    /// embedding application. Everything else -- naming, writing, and later resolving -- is
    /// entirely this fork's own business.
    pub fn seed(directory: &dyn crate::Directory, bytes: std::sync::Arc<[u8]>) -> io::Result<Self> {
        let compressed = super::compress_whole(&bytes)?;
        let path = content_addressed_dictionary_path(&bytes);
        directory.atomic_write(std::path::Path::new(&path), &compressed)?;
        Ok(ZstdDictionary::Loaded(LoadedZstdDictionary { path, bytes }))
    }
}

/// Preserves `NotFound`/the original `io::Error`'s kind, rather than flattening every failure
/// mode to `ErrorKind::Other` -- a misconfigured dictionary path should be as easy to diagnose as
/// a typical missing-file error. Shared by the blocking and awaiting reads.
#[cfg(feature = "zstd-compression")]
fn open_read_error_to_io_error(err: crate::directory::error::OpenReadError) -> io::Error {
    let kind = match &err {
        crate::directory::error::OpenReadError::FileDoesNotExist(_) => io::ErrorKind::NotFound,
        crate::directory::error::OpenReadError::IoError { io_error, .. } => io_error.kind(),
        crate::directory::error::OpenReadError::IncompatibleIndex(_) => io::ErrorKind::InvalidData,
    };
    io::Error::new(kind, err.to_string())
}

/// Derives a content-addressed filename for a dictionary's raw bytes: identical bytes always
/// produce the same name (safe to re-seed/overwrite idempotently), different bytes produce
/// different names with overwhelming probability (SHA-256), so `ZstdDictionary`/`IndexSettings`
/// equality actually reflects dictionary identity rather than just "some caller reused the same
/// literal path."
#[cfg(feature = "zstd-compression")]
fn content_addressed_dictionary_path(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let hash = Sha256::digest(bytes);
    let hex: String = hash.iter().map(|byte| format!("{byte:02x}")).collect();
    format!("dict-{hex}.bin.zst")
}

/// Whether `path`'s file name has the shape `content_addressed_dictionary_path` produces.
fn is_content_addressed_dictionary_path(path: &str) -> bool {
    std::path::Path::new(path)
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_prefix("dict-"))
        .and_then(|name| name.strip_suffix(".bin.zst"))
        .is_some_and(|hex| {
            hex.len() == 64 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        })
}

impl PartialEq for ZstdDictionary {
    /// Path-based: two dictionaries are the same iff their (content-addressed) paths match,
    /// regardless of whether either side happens to already have bytes loaded. Resolution state
    /// is incidental/lazy and must not affect equality -- `IndexSettings` comparisons (merges)
    /// rely on this being a pure statement about *which* dictionary, not about caching state.
    fn eq(&self, other: &Self) -> bool {
        self.path() == other.path()
    }
}
impl Eq for ZstdDictionary {}

impl Serialize for ZstdDictionary {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where S: serde::Serializer {
        use serde::ser::SerializeStruct;
        let mut state = serializer.serialize_struct("ZstdDictionary", 1)?;
        state.serialize_field("path", self.path())?;
        state.end()
    }
}

impl<'de> Deserialize<'de> for ZstdDictionary {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where D: Deserializer<'de> {
        #[derive(Deserialize)]
        struct Repr {
            path: String,
        }
        let repr = Repr::deserialize(deserializer)?;
        Ok(ZstdDictionary::Path(repr.path))
    }
}

#[derive(Clone, Default, Debug, PartialEq, Eq, Serialize, Deserialize)]
/// The Zstd compressor, with optional compression level and dictionary.
pub struct ZstdCompressor {
    /// The compression level, if unset defaults to zstd::DEFAULT_COMPRESSION_LEVEL = 3
    pub compression_level: Option<i32>,
    /// If set, the doc store was (and must continue to be) compressed against this dictionary.
    #[serde(default)]
    pub dictionary: Option<ZstdDictionary>,
}

#[cfg(feature = "zstd-compression")]
impl ZstdCompressor {
    fn deser_from_str(val: &str) -> Result<ZstdCompressor, String> {
        if !val.starts_with("zstd") {
            return Err(format!("needs to start with zstd, but got {val}"));
        }
        if val == "zstd" {
            return Ok(ZstdCompressor::default());
        }
        let options = &val["zstd".len() + 1..val.len() - 1];

        let mut compressor = ZstdCompressor::default();
        for option in options.split(',') {
            let (opt_name, value) = option
                .split_once('=')
                .ok_or_else(|| format!("no '=' found in option {option:?}"))?;

            match opt_name {
                "compression_level" => {
                    let value = value.parse::<i32>().map_err(|err| {
                        format!("Could not parse value {value} of option {opt_name}, e: {err}")
                    })?;
                    if value >= 15 {
                        warn!(
                            "High zstd compression level detected: {:?}. High compression levels \
                             (>=15) are slow and will limit indexing speed.",
                            value
                        )
                    }
                    compressor.compression_level = Some(value);
                }
                "dictionary_path" => {
                    if !ZstdDictionary::is_safe_and_encodable_relative_path(value) {
                        return Err(format!(
                            "dictionary_path must be a plain path relative to the index directory \
                             (no leading '/', no '..' components, and no ','), got {value:?}"
                        ));
                    }
                    compressor.dictionary = Some(ZstdDictionary::Path(value.to_string()));
                }
                _ => {
                    return Err(format!("unknown zstd option {opt_name:?}"));
                }
            }
        }
        Ok(compressor)
    }
    fn ser_to_string(&self) -> String {
        let mut opts = Vec::new();
        if let Some(compression_level) = self.compression_level {
            opts.push(format!("compression_level={compression_level}"));
        }
        if let Some(dictionary) = &self.dictionary {
            opts.push(format!("dictionary_path={}", dictionary.path()));
        }
        if opts.is_empty() {
            "zstd".to_string()
        } else {
            format!("zstd({})", opts.join(","))
        }
    }
}

/// Settings of the `trace_dedup` doc store.
///
/// Documents are laid out sorted by the `cluster_by` fields, so that documents which repeat each
/// other end up next to each other, and bytes that already appeared in an earlier document of
/// the segment are stored as a reference to it. Document ids are unaffected.
///
/// A segment is sorted and deduplicated as a whole when it is written. Merges therefore always
/// rewrite the merged doc store rather than copying the stores of their sources.
#[derive(Clone, Default, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceDedupCompressor {
    /// The zstd compression level, if unset defaults to zstd::DEFAULT_COMPRESSION_LEVEL = 3
    pub compression_level: Option<i32>,
    /// Names of the stored fields to sort documents by, most significant first: typically the
    /// field that identifies a trace, then a creation time. Text, bytes, facet, integer and
    /// date values are compared. A document where a field is missing sorts first. Documents that
    /// compare equal keep their document id order.
    #[serde(default)]
    pub cluster_by: Vec<String>,
}

#[cfg(feature = "zstd-compression")]
impl TraceDedupCompressor {
    fn deser_from_str(val: &str) -> Result<TraceDedupCompressor, String> {
        let mut compressor = TraceDedupCompressor::default();
        if val == "trace_dedup" {
            return Ok(compressor);
        }
        let options = val
            .strip_prefix("trace_dedup(")
            .and_then(|val| val.strip_suffix(')'))
            .ok_or_else(|| format!("expected trace_dedup or trace_dedup(...), but got {val}"))?;
        for option in options.split(',') {
            let (opt_name, value) = option
                .split_once('=')
                .ok_or_else(|| format!("no '=' found in option {option:?}"))?;
            match opt_name {
                "compression_level" => {
                    compressor.compression_level = Some(value.parse::<i32>().map_err(|err| {
                        format!("Could not parse value {value} of option {opt_name}, e: {err}")
                    })?);
                }
                "cluster_by" => {
                    compressor.cluster_by = value.split('+').map(str::to_string).collect();
                }
                _ => return Err(format!("unknown trace_dedup option {opt_name:?}")),
            }
        }
        Ok(compressor)
    }

    fn ser_to_string(&self) -> Result<String, String> {
        let mut opts = Vec::new();
        if let Some(compression_level) = self.compression_level {
            opts.push(format!("compression_level={compression_level}"));
        }
        if !self.cluster_by.is_empty() {
            if let Some(field) = self
                .cluster_by
                .iter()
                .find(|field| field.is_empty() || field.contains([',', '+', ')']))
            {
                return Err(format!(
                    "cluster_by field names must not be empty or contain ',', '+' or ')', got \
                     {field:?}"
                ));
            }
            opts.push(format!("cluster_by={}", self.cluster_by.join("+")));
        }
        Ok(if opts.is_empty() {
            "trace_dedup".to_string()
        } else {
            format!("trace_dedup({})", opts.join(","))
        })
    }

    /// Resolves `cluster_by` to the ids documents carry for those fields.
    #[cfg(feature = "mmap")]
    pub(crate) fn cluster_fields(&self, schema: &crate::schema::Schema) -> io::Result<Vec<u32>> {
        self.cluster_by
            .iter()
            .map(|name| {
                let field = schema.get_field(name).map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("trace_dedup cluster_by field {name:?} is not in the schema"),
                    )
                })?;
                if !schema.get_field_entry(field).is_stored() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("trace_dedup cluster_by field {name:?} is not a stored field"),
                    ));
                }
                Ok(field.field_id())
            })
            .collect()
    }
}

impl Default for Compressor {
    #[allow(unreachable_code)]
    fn default() -> Self {
        #[cfg(feature = "lz4-compression")]
        return Compressor::Lz4;

        #[cfg(feature = "zstd-compression")]
        return Compressor::Zstd(ZstdCompressor::default());

        Compressor::None
    }
}

pub(crate) enum CompressorContext {
    None,
    #[cfg(feature = "lz4-compression")]
    Lz4,
    #[cfg(feature = "zstd-compression")]
    Zstd(zstd::bulk::Compressor<'static>),
}

impl CompressorContext {
    pub(crate) fn new(
        compressor: &Compressor,
        dictionary: Option<&[u8]>,
        _parameters: &super::ZstdEncoderParameters,
    ) -> io::Result<Self> {
        Ok(match compressor {
            Compressor::None => Self::None,
            #[cfg(feature = "lz4-compression")]
            Compressor::Lz4 => Self::Lz4,
            #[cfg(feature = "zstd-compression")]
            Compressor::Zstd(settings) => {
                Self::Zstd(super::compression_zstd_block::new_compressor(
                    settings.compression_level,
                    dictionary,
                    _parameters,
                )?)
            }
            #[cfg(feature = "zstd-compression")]
            Compressor::TraceDedup(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "a trace_dedup doc store is not made of blocks",
                ))
            }
        })
    }

    #[inline]
    pub(crate) fn compress_into(
        &mut self,
        uncompressed: &[u8],
        compressed: &mut Vec<u8>,
    ) -> io::Result<()> {
        match self {
            Self::None => {
                compressed.clear();
                compressed.extend_from_slice(uncompressed);
                Ok(())
            }
            #[cfg(feature = "lz4-compression")]
            Self::Lz4 => super::compression_lz4_block::compress(uncompressed, compressed),
            #[cfg(feature = "zstd-compression")]
            Self::Zstd(compressor) => {
                super::compression_zstd_block::compress(uncompressed, compressed, compressor)
            }
        }
    }
}

impl Compressor {
    /// Whether this compressor is configured with a zstd dictionary. Merges use this to fall
    /// back from raw block-stacking (which never decompresses, and so never exercises the
    /// dictionary's own zstd checksum) to a decompress/recompress path -- see
    /// `IndexMerger::write_storable_fields` in `indexer/merger.rs`.
    pub fn has_dictionary(&self) -> bool {
        match self {
            Self::None => false,
            #[cfg(feature = "lz4-compression")]
            Self::Lz4 => false,
            #[cfg(feature = "zstd-compression")]
            Self::Zstd(zstd_compressor) => zstd_compressor.dictionary.is_some(),
            #[cfg(feature = "zstd-compression")]
            Self::TraceDedup(_) => false,
        }
    }

    /// The `Directory`-relative path of this compressor's dictionary, if any. Used by
    /// `SegmentUpdater::list_files` to protect the dictionary file from garbage collection --
    /// see that function for why this can't be inferred from segment metadata alone.
    pub(crate) fn dictionary_path(&self) -> Option<&str> {
        match self {
            Self::None => None,
            #[cfg(feature = "lz4-compression")]
            Self::Lz4 => None,
            #[cfg(feature = "zstd-compression")]
            Self::Zstd(zstd_compressor) => zstd_compressor.dictionary.as_ref().map(|d| d.path()),
            #[cfg(feature = "zstd-compression")]
            Self::TraceDedup(_) => None,
        }
    }

    /// If this compressor names a zstd dictionary, loads its bytes via `directory` (see
    /// `ZstdDictionary::load`). Returns `Ok(None)` if this compressor doesn't use a dictionary.
    pub fn resolve_dictionary(
        &self,
        directory: &dyn crate::Directory,
    ) -> io::Result<Option<std::sync::Arc<[u8]>>> {
        match self {
            Self::None => Ok(None),
            #[cfg(feature = "lz4-compression")]
            Self::Lz4 => Ok(None),
            #[cfg(feature = "zstd-compression")]
            Self::Zstd(zstd_compressor) => zstd_compressor
                .dictionary
                .as_ref()
                .map(|dictionary| dictionary.load(directory))
                .transpose(),
            #[cfg(feature = "zstd-compression")]
            Self::TraceDedup(_) => Ok(None),
        }
    }
}

/// Loads dictionary bytes for a specific *segment's own recorded* path
/// (`SegmentMeta::docstore_dictionary_path`), rather than a `Compressor`'s currently-configured
/// one. Opening an existing segment must always resolve whatever dictionary it was actually
/// compressed against, not the index's current setting -- the two can differ if the index's
/// dictionary setting ever changes after the segment was written, which is exactly the scenario
/// the merge-eligibility checks in `indexer/merger.rs` exist to catch. Returns `Ok(None)` if the
/// segment has no recorded dictionary path.
pub(crate) fn resolve_segment_dictionary(
    directory: &dyn crate::Directory,
    segment_dictionary_path: Option<&str>,
) -> io::Result<Option<std::sync::Arc<[u8]>>> {
    let Some(path) = segment_dictionary_path else {
        return Ok(None);
    };
    #[cfg(feature = "zstd-compression")]
    {
        Ok(Some(ZstdDictionary::load_internal(directory, path)?))
    }
    #[cfg(not(feature = "zstd-compression"))]
    {
        let _ = (directory, path);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "segment has a docstore dictionary path recorded, but this build lacks the \
             zstd-compression feature",
        ))
    }
}

#[cfg(all(feature = "zstd-compression", test))]
mod tests {
    use super::*;
    use crate::store::clear_dictionary_cache_for_test;

    #[test]
    fn zstd_serde_roundtrip() {
        let compressor = ZstdCompressor {
            compression_level: Some(15),
            dictionary: None,
        };

        assert_eq!(
            ZstdCompressor::deser_from_str(&compressor.ser_to_string()).unwrap(),
            compressor
        );

        assert_eq!(
            ZstdCompressor::deser_from_str(&ZstdCompressor::default().ser_to_string()).unwrap(),
            ZstdCompressor::default()
        );

        let compressor_with_dict = ZstdCompressor {
            compression_level: Some(15),
            dictionary: Some(ZstdDictionary::Path("dict.bin.zst".to_string())),
        };
        assert_eq!(
            ZstdCompressor::deser_from_str(&compressor_with_dict.ser_to_string()).unwrap(),
            compressor_with_dict
        );

        let dict_only = ZstdCompressor {
            compression_level: None,
            dictionary: Some(ZstdDictionary::Path("dict.bin.zst".to_string())),
        };
        assert_eq!(
            ZstdCompressor::deser_from_str(&dict_only.ser_to_string()).unwrap(),
            dict_only
        );
    }

    #[test]
    fn trace_dedup_serde_roundtrip() {
        for (compressor, text) in [
            (TraceDedupCompressor::default(), "\"trace_dedup\""),
            (
                TraceDedupCompressor {
                    compression_level: Some(9),
                    cluster_by: vec!["root_span_id".to_string(), "created".to_string()],
                },
                "\"trace_dedup(compression_level=9,cluster_by=root_span_id+created)\"",
            ),
        ] {
            let compressor = Compressor::TraceDedup(compressor);
            assert_eq!(serde_json::to_string(&compressor).unwrap(), text);
            assert_eq!(
                serde_json::from_str::<Compressor>(text).unwrap(),
                compressor
            );
        }
        let unencodable = Compressor::TraceDedup(TraceDedupCompressor {
            compression_level: None,
            cluster_by: vec!["a+b".to_string()],
        });
        assert!(serde_json::to_string(&unencodable).is_err());
        assert!(serde_json::from_str::<Compressor>("\"trace_dedup(level=3)\"").is_err());
    }

    #[test]
    fn deser_zstd_test() {
        assert_eq!(
            ZstdCompressor::deser_from_str("zstd").unwrap(),
            ZstdCompressor::default()
        );

        assert!(ZstdCompressor::deser_from_str("zzstd").is_err());
        assert!(ZstdCompressor::deser_from_str("zzstd()").is_err());
        assert_eq!(
            ZstdCompressor::deser_from_str("zstd(compression_level=15)").unwrap(),
            ZstdCompressor {
                compression_level: Some(15),
                dictionary: None,
            }
        );
        assert_eq!(
            ZstdCompressor::deser_from_str("zstd(dictionary_path=dict.bin.zst)").unwrap(),
            ZstdCompressor {
                compression_level: None,
                dictionary: Some(ZstdDictionary::Path("dict.bin.zst".to_string())),
            }
        );
        assert_eq!(
            ZstdCompressor::deser_from_str(
                "zstd(compression_level=15,dictionary_path=dict.bin.zst)"
            )
            .unwrap(),
            ZstdCompressor {
                compression_level: Some(15),
                dictionary: Some(ZstdDictionary::Path("dict.bin.zst".to_string())),
            }
        );
        assert_eq!(
            ZstdCompressor::deser_from_str("zstd(compresion_level=15)").unwrap_err(),
            "unknown zstd option \"compresion_level\""
        );
        assert_eq!(
            ZstdCompressor::deser_from_str("zstd(compression_level->2)").unwrap_err(),
            "no '=' found in option \"compression_level->2\""
        );
        assert_eq!(
            ZstdCompressor::deser_from_str("zstd(compression_level=over9000)").unwrap_err(),
            "Could not parse value over9000 of option compression_level, e: invalid digit found \
             in string"
        );
    }

    #[test]
    fn deser_zstd_rejects_unsafe_dictionary_paths() {
        // Absolute path -- `PathBuf::join` fully replaces `root_path` when the joined path is
        // absolute, so this would otherwise read/write outside the index directory entirely.
        assert!(
            ZstdCompressor::deser_from_str("zstd(dictionary_path=/etc/passwd)")
                .unwrap_err()
                .contains("dictionary_path must be a plain path")
        );

        // `..` traversal -- passed straight through for the OS to resolve at open time.
        assert!(
            ZstdCompressor::deser_from_str("zstd(dictionary_path=../../../../etc/passwd)")
                .unwrap_err()
                .contains("dictionary_path must be a plain path")
        );

        // A plain relative path is still accepted.
        assert!(ZstdCompressor::deser_from_str("zstd(dictionary_path=dict.bin.zst)").is_ok());
    }

    #[test]
    fn dictionary_path_with_comma_is_rejected_not_silently_mis_encoded() {
        // A comma is a perfectly safe, non-traversing relative path component, but it collides
        // with `zstd(opt=val,opt=val)`'s `,`-based option separator. `ZstdDictionary::Path` can be
        // constructed directly, so a caller can carry one in even though `deser_from_str` would
        // reject it in text form. Note this can *not* be caught by
        // adding a check inside `deser_from_str`'s "dictionary_path" arm: `options.split(',')`
        // fragments the string into separate options *before* any option-specific value is ever
        // isolated, so a value containing ',' never reaches that arm as one piece -- it instead
        // surfaces downstream as the unrelated, unhelpful `no '=' found in option "b.zst"`.
        // Serializing (e.g. for `meta.json`) is the first point after direct construction where
        // this is actually reachable and worth catching, so that's where it's checked.
        let compressor_with_comma = Compressor::Zstd(ZstdCompressor {
            compression_level: None,
            dictionary: Some(ZstdDictionary::Path("a,b.zst".to_string())),
        });
        let err = serde_json::to_string(&compressor_with_comma)
            .expect_err("a ',' in dictionary_path should fail to serialize, not mis-encode");
        assert!(
            err.to_string()
                .contains("dictionary_path must be a plain path"),
            "unexpected error: {err}"
        );

        // A directly-constructed descriptor with a safe path still serializes fine.
        let safe = Compressor::Zstd(ZstdCompressor {
            compression_level: None,
            dictionary: Some(ZstdDictionary::Path("dict.bin.zst".to_string())),
        });
        assert!(serde_json::to_string(&safe).is_ok());
    }

    #[test]
    fn resolve_dictionary_reads_and_decompresses_from_path() {
        use std::sync::Arc;

        use crate::directory::RamDirectory;

        clear_dictionary_cache_for_test();
        let directory = RamDirectory::create();
        let raw_dict: Arc<[u8]> =
            Arc::from(b"a dictionary's worth of bytes, stored zstd-compressed on disk".to_vec());
        // `seed` writes the compressed bytes under the correct content-addressed name; construct
        // a fresh `Path` (not the `Loaded` value `seed` returns) so `resolve_dictionary` actually
        // exercises the read-from-`Directory` path this test means to cover.
        let seeded = ZstdDictionary::seed(&directory, raw_dict.clone()).unwrap();

        let compressor = Compressor::Zstd(ZstdCompressor {
            compression_level: None,
            dictionary: Some(ZstdDictionary::Path(seeded.path().to_string())),
        });
        let resolved = compressor.resolve_dictionary(&directory).unwrap();
        assert_eq!(resolved.as_deref(), Some(raw_dict.as_ref()));
    }

    #[test]
    fn zstd_dictionary_cache_shares_bytes_while_a_strong_ref_is_alive() {
        use std::sync::Arc;

        use crate::directory::RamDirectory;

        clear_dictionary_cache_for_test();
        let directory = RamDirectory::create();
        let raw: Arc<[u8]> = Arc::from(b"shared dictionary content for cache hit test".to_vec());
        let seeded = ZstdDictionary::seed(&directory, raw).unwrap();

        let dict = ZstdDictionary::Path(seeded.path().to_string());
        let first = dict.load(&directory).unwrap();
        let second = dict.load(&directory).unwrap();
        assert!(
            Arc::ptr_eq(&first, &second),
            "a second load while the first Arc is still alive should return the cached \
             allocation, not decompress again"
        );
    }

    #[test]
    fn zstd_dictionary_cache_reloads_after_last_strong_ref_drops() {
        use std::sync::Arc;

        use crate::directory::{Directory, RamDirectory};

        clear_dictionary_cache_for_test();
        let directory = RamDirectory::create();
        let raw: Arc<[u8]> = Arc::from(b"dictionary content for cache eviction test".to_vec());
        let seeded = ZstdDictionary::seed(&directory, raw.clone()).unwrap();
        let path = seeded.path().to_string();

        let dict = ZstdDictionary::Path(path.clone());
        let first = dict.load(&directory).unwrap();
        assert_eq!(first.as_ref(), raw.as_ref());
        drop(first); // last strong ref -- the cache entry is now dead

        // Delete the underlying file: if the cache incorrectly served a stale entry instead of
        // reloading, this would still succeed with the old content; since it correctly reloads,
        // it must now fail with `NotFound`.
        directory.delete(std::path::Path::new(&path)).unwrap();
        let err = dict.load(&directory).unwrap_err();
        assert_eq!(
            err.kind(),
            std::io::ErrorKind::NotFound,
            "once the only strong Arc drops, a later load must reload fresh (and see the file is \
             gone), not serve a stale cached entry"
        );
    }

    #[test]
    fn zstd_dictionary_load_rejects_paths_not_named_by_content() {
        // `ZstdDictionary::Path` is a public variant, constructible with any string, and a fixed
        // literal name was this fork's own previous design (and remains possible for any
        // embedder, legacy data, or manual `meta.json` edit). The cache is keyed by path alone,
        // so such a name must be refused before anything is read or cached under it.
        use crate::directory::{Directory, RamDirectory};

        clear_dictionary_cache_for_test();
        let directory = RamDirectory::create();
        let compressed =
            super::super::compression_zstd_block::compress_whole(b"literal-named content").unwrap();
        directory
            .atomic_write(
                std::path::Path::new("not-actually-a-hash.bin.zst"),
                &compressed,
            )
            .unwrap();

        let dict = ZstdDictionary::Path("not-actually-a-hash.bin.zst".to_string());
        let err = dict.load(&directory).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        assert!(
            err.to_string().contains("must be named by content"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn zstd_dictionary_load_does_not_rehash_content() {
        // Only the name's shape is checked; the content is trusted to match it, since `seed` is
        // the only writer and hashing every cold load costs more than decompressing.
        use crate::directory::{Directory, RamDirectory};

        clear_dictionary_cache_for_test();
        let directory = RamDirectory::create();
        let content = b"content that does not hash to the well-formed name below".to_vec();
        let path = format!("dict-{}.bin.zst", "ab".repeat(32));
        directory
            .atomic_write(
                std::path::Path::new(&path),
                &super::super::compression_zstd_block::compress_whole(&content).unwrap(),
            )
            .unwrap();

        let dict = ZstdDictionary::Path(path);
        assert_eq!(&*dict.load(&directory).unwrap(), content.as_slice());
        clear_dictionary_cache_for_test();
        let loaded = futures::executor::block_on(dict.load_async(&directory)).unwrap();
        assert_eq!(&*loaded, content.as_slice());
    }

    #[test]
    fn zstd_dictionary_shared_literal_path_across_directories_never_serves_cross_contaminated_bytes(
    ) {
        // Direct regression test for a reviewer-flagged scenario: two different `Directory`
        // instances (simulating two different open indexes in one process) using the same
        // non-content-addressed literal path, each with their own different bytes at that path.
        // Without a check, whichever loaded first could populate the process-wide cache under
        // that shared literal key, and the other could then silently receive the wrong index's
        // bytes on its own lookup for the same key, for as long as that Arc stayed alive. Since a
        // literal name is refused outright, neither load can succeed, so nothing is ever cached
        // under it for the other directory to be incorrectly served.
        use crate::directory::{Directory, RamDirectory};

        clear_dictionary_cache_for_test();
        let shared_literal_path = "dict.bin.zst"; // fixed literal, not content-addressed

        let directory_a = RamDirectory::create();
        directory_a
            .atomic_write(
                std::path::Path::new(shared_literal_path),
                &super::super::compression_zstd_block::compress_whole(b"index A's dictionary")
                    .unwrap(),
            )
            .unwrap();

        let directory_b = RamDirectory::create();
        directory_b
            .atomic_write(
                std::path::Path::new(shared_literal_path),
                &super::super::compression_zstd_block::compress_whole(
                    b"index B's completely different dictionary",
                )
                .unwrap(),
            )
            .unwrap();

        let dict = ZstdDictionary::Path(shared_literal_path.to_string());
        assert_eq!(
            dict.load(&directory_a).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput,
            "index A's own load should fail rather than populate the shared cache key"
        );
        assert_eq!(
            dict.load(&directory_b).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput,
            "index B's load must independently fail too -- it must never receive index A's bytes \
             from the shared cache key, since nothing valid was ever cached there"
        );
    }

    #[test]
    fn resolve_dictionary_is_none_without_a_dictionary() {
        use crate::directory::RamDirectory;

        let directory = RamDirectory::create();
        let compressor = Compressor::Zstd(ZstdCompressor::default());
        assert!(compressor.resolve_dictionary(&directory).unwrap().is_none());
        assert!(Compressor::None
            .resolve_dictionary(&directory)
            .unwrap()
            .is_none());
    }

    #[test]
    fn resolve_dictionary_missing_file_surfaces_not_found_not_other() {
        use crate::directory::RamDirectory;

        let directory = RamDirectory::create();
        let compressor = Compressor::Zstd(ZstdCompressor {
            compression_level: None,
            dictionary: Some(ZstdDictionary::Path(format!(
                "dict-{}.bin.zst",
                "0".repeat(64)
            ))),
        });
        let err = compressor.resolve_dictionary(&directory).unwrap_err();
        // A misconfigured `dictionary_path` should be as easy to diagnose as any other
        // missing-file error -- not flattened to `ErrorKind::Other`.
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
    }

    #[test]
    fn zstd_dictionary_is_safe_and_encodable_relative_path() {
        // Direct unit coverage of the check itself, now owned by `ZstdDictionary` (the only
        // entity that ever opens a dictionary file) rather than floating as a free function.
        assert!(!ZstdDictionary::is_safe_and_encodable_relative_path(
            "/etc/passwd"
        ));
        assert!(!ZstdDictionary::is_safe_and_encodable_relative_path(
            "../../../../etc/passwd"
        ));
        assert!(!ZstdDictionary::is_safe_and_encodable_relative_path(
            "a,b.zst"
        ));
        assert!(ZstdDictionary::is_safe_and_encodable_relative_path(
            "dict.bin.zst"
        ));
    }

    #[test]
    fn zstd_dictionary_load_rejects_unsafe_paths_even_when_constructed_directly() {
        // `ZstdDictionary::Path` can be constructed directly, so a caller can bypass
        // `deser_from_str`'s validation entirely. `ZstdDictionary::load` -- the only place that
        // ever hands a dictionary path to a `Directory` -- must still refuse to do so for an
        // absolute/traversing/comma-containing path.
        use crate::directory::RamDirectory;

        let directory = RamDirectory::create();

        let err = ZstdDictionary::Path("/etc/passwd".to_string())
            .load(&directory)
            .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

        let err = ZstdDictionary::Path("../../../../etc/passwd".to_string())
            .load(&directory)
            .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

        let err = ZstdDictionary::Path("a,b.zst".to_string())
            .load(&directory)
            .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }

    /// Wraps a `RamDirectory` and counts which of the two read methods a caller actually took,
    /// so a test can tell an awaited read apart from the trait's blocking default -- both return
    /// the same bytes, so nothing else distinguishes them.
    #[derive(Clone, Debug)]
    struct ReadCountingDirectory {
        inner: crate::directory::RamDirectory,
        blocking_reads: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        awaited_reads: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl ReadCountingDirectory {
        fn create() -> Self {
            Self {
                inner: crate::directory::RamDirectory::create(),
                blocking_reads: Default::default(),
                awaited_reads: Default::default(),
            }
        }

        fn blocking_reads(&self) -> usize {
            self.blocking_reads
                .load(std::sync::atomic::Ordering::SeqCst)
        }

        fn awaited_reads(&self) -> usize {
            self.awaited_reads.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    #[async_trait::async_trait]
    impl crate::Directory for ReadCountingDirectory {
        fn get_file_handle(
            &self,
            path: &std::path::Path,
        ) -> Result<
            std::sync::Arc<dyn crate::directory::FileHandle>,
            crate::directory::error::OpenReadError,
        > {
            self.inner.get_file_handle(path)
        }

        fn delete(
            &self,
            path: &std::path::Path,
        ) -> Result<(), crate::directory::error::DeleteError> {
            self.inner.delete(path)
        }

        fn exists(
            &self,
            path: &std::path::Path,
        ) -> Result<bool, crate::directory::error::OpenReadError> {
            self.inner.exists(path)
        }

        fn open_write(
            &self,
            path: &std::path::Path,
        ) -> Result<crate::directory::WritePtr, crate::directory::error::OpenWriteError> {
            self.inner.open_write(path)
        }

        fn atomic_read(
            &self,
            path: &std::path::Path,
        ) -> Result<Vec<u8>, crate::directory::error::OpenReadError> {
            self.blocking_reads
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.atomic_read(path)
        }

        async fn atomic_read_async(
            &self,
            path: &std::path::Path,
        ) -> Result<Vec<u8>, crate::directory::error::OpenReadError> {
            self.awaited_reads
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.atomic_read(path)
        }

        fn atomic_write(&self, path: &std::path::Path, data: &[u8]) -> std::io::Result<()> {
            self.inner.atomic_write(path, data)
        }

        fn sync_directory(&self) -> std::io::Result<()> {
            self.inner.sync_directory()
        }

        fn watch(
            &self,
            watch_callback: crate::directory::WatchCallback,
        ) -> crate::Result<crate::directory::WatchHandle> {
            self.inner.watch(watch_callback)
        }
    }

    #[test]
    fn load_async_awaits_the_directorys_read_and_shares_the_cache_with_load() {
        use std::sync::Arc;

        use futures::executor::block_on;

        // Dictionary content unique to this test: paths are content-addressed and the cache is
        // process-wide and keyed by path alone, so content shared with a test running in parallel
        // would let that test's live copy serve these lookups and the read counts below would
        // measure nothing.
        clear_dictionary_cache_for_test();
        let directory = ReadCountingDirectory::create();
        let raw_dict: Arc<[u8]> = Arc::from(b"the awaited-load test's own dictionary".to_vec());
        let path = ZstdDictionary::seed(&directory, raw_dict.clone())
            .unwrap()
            .path()
            .to_string();
        // `seed` writes through `atomic_write`, so no read has happened yet.
        assert_eq!(directory.blocking_reads(), 0);
        assert_eq!(directory.awaited_reads(), 0);

        // Constructed as `Path`, not the `Loaded` value `seed` returned, so the read actually
        // happens. Bind the result: the cache is weak-ref, so dropping this would evict the entry
        // the second half of this test depends on.
        let dictionary = ZstdDictionary::Path(path);
        let loaded = block_on(dictionary.load_async(&directory)).unwrap();
        assert_eq!(loaded.as_ref(), raw_dict.as_ref());
        assert_eq!(
            (directory.awaited_reads(), directory.blocking_reads()),
            (1, 0),
            "load_async must await the directory's own read, not fall through to the trait's \
             blocking default"
        );

        // Both loads share one cache, so the blocking path finds what the awaited path cached.
        let loaded_again = dictionary.load(&directory).unwrap();
        assert_eq!(loaded_again.as_ref(), raw_dict.as_ref());
        assert_eq!(
            (directory.awaited_reads(), directory.blocking_reads()),
            (1, 0),
            "a blocking load after an awaited one must be served from the shared cache, without \
             reading again"
        );
    }

    #[test]
    fn load_async_on_a_directory_without_an_async_read_uses_the_blocking_default() {
        use std::sync::Arc;

        use futures::executor::block_on;

        use crate::directory::RamDirectory;

        // `RamDirectory` never overrides `atomic_read_async` -- its reads are local, so the
        // trait's default (just perform the blocking read inline) is the right behavior, and
        // `load_async` has to work on it unchanged.
        clear_dictionary_cache_for_test();
        let directory = RamDirectory::create();
        let raw_dict: Arc<[u8]> = Arc::from(b"the blocking-default test's own dictionary".to_vec());
        let path = ZstdDictionary::seed(&directory, raw_dict.clone())
            .unwrap()
            .path()
            .to_string();

        let loaded = block_on(ZstdDictionary::Path(path).load_async(&directory)).unwrap();
        assert_eq!(loaded.as_ref(), raw_dict.as_ref());
    }

    #[test]
    fn load_async_rejects_paths_not_named_by_content_like_load_does() {
        use futures::executor::block_on;

        use crate::directory::{Directory, RamDirectory};

        // Path validation is shared between the two loads precisely so this can't diverge;
        // assert it through the awaited path rather than trusting that by inspection.
        clear_dictionary_cache_for_test();
        let directory = RamDirectory::create();
        let literal_path = "dict-not-a-real-content-hash.bin.zst";
        directory
            .atomic_write(
                std::path::Path::new(literal_path),
                &super::super::compression_zstd_block::compress_whole(
                    b"bytes that do not hash to the name they are stored under",
                )
                .unwrap(),
            )
            .unwrap();

        let err = block_on(ZstdDictionary::Path(literal_path.to_string()).load_async(&directory))
            .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }
}
