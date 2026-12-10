use std::path::Path;

use common::HasLen;

use super::columnar::{PageBuilder, PageCursor};
use super::doc_layout::{append_sort_key, split_doc};
use super::{try_read_vint, TraceDedupWriter};
use crate::directory::{Directory, FileSlice, RamDirectory};
use crate::fastfield::AliveBitSet;
use crate::indexer::NoMergePolicy;
use crate::schema::document::{BinaryDocumentSerializer, Value};
use crate::schema::{Schema, TantivyDocument, FAST, STORED, STRING};
use crate::store::footer::DocStoreFooter;
use crate::store::{
    Compressor, Decompressor, StoreReader, StoreWriter, TraceDedupCompressor, TraceDedupLayout,
    TraceDedupLocation, TraceDedupPart, ZstdCompressor,
};
use crate::{Document, Index, IndexSettings, IndexWriter, Term};

fn schema() -> Schema {
    let mut builder = Schema::builder();
    builder.add_u64_field("id", STORED | FAST);
    builder.add_text_field("trace", STRING | STORED);
    builder.add_i64_field("created", STORED);
    builder.add_text_field("input", STORED);
    builder.add_json_field("meta", STORED);
    builder.add_f64_field("score", STORED);
    builder.add_bool_field("flag", STORED);
    builder.add_ip_addr_field("ip", STORED);
    builder.add_text_field("tags", STORED);
    builder.build()
}

fn serialize(schema: &Schema, json: serde_json::Value) -> Vec<u8> {
    let doc = TantivyDocument::parse_json(schema, &json.to_string()).unwrap();
    let mut bytes = Vec::new();
    BinaryDocumentSerializer::new(&mut bytes, schema)
        .serialize_doc(&doc)
        .unwrap();
    bytes
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn text(&mut self, words: usize) -> String {
        (0..words)
            .map(|_| format!("{:08x}", self.next() as u32))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Spans of `traces` conversations, interleaved the way they would be ingested. Every span of a
/// trace carries the whole conversation so far.
fn growing_traces(schema: &Schema, traces: usize, steps: usize) -> Vec<Vec<u8>> {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut conversations = vec![String::new(); traces];
    let mut docs = Vec::new();
    for step in 0..steps {
        for (trace, conversation) in conversations.iter_mut().enumerate() {
            conversation.push_str(&rng.text(150));
            docs.push(serialize(
                schema,
                serde_json::json!({
                    "id": docs.len(),
                    "trace": format!("trace-{trace}"),
                    "created": step * 1000 + trace,
                    "input": conversation.as_str(),
                    "meta": {"model": "model-a", "step": step, "output": rng.text(20)},
                }),
            ));
        }
    }
    docs
}

/// Short spans that share their structure and most of their values.
fn small_spans(schema: &Schema, count: usize) -> Vec<Vec<u8>> {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    (0..count)
        .map(|id| {
            let mut json = serde_json::json!({
                "id": id,
                "trace": format!("trace-{}", id % 97),
                "created": 1_700_000_000_000i64 + id as i64 * 13,
                "meta": {
                    "model": format!("model-{}", id % 3),
                    "tokens": {"prompt": rng.next() % 4000, "completion": rng.next() % 500},
                    "name": format!("step {}", id % 300),
                    "span": rng.text(2),
                    "parents": [format!("span-{}", id / 7), null],
                },
                "score": (id % 11) as f64 / 10.0,
                "flag": id % 2 == 0,
                "ip": format!("10.0.{}.{}", id % 5, id % 251),
                "tags": [format!("tag-{}", id % 4), format!("tag-{}", id % 9)],
            });
            if id % 10 == 0 {
                json["meta"]["error"] = serde_json::json!(rng.text(6));
            }
            serialize(schema, json)
        })
        .collect()
}

fn write(docs: &[Vec<u8>], cluster_fields: Vec<u32>) -> (StoreReader, usize) {
    let file = write_file(docs, cluster_fields);
    let len = file.len();
    (StoreReader::open(file, 10, None).unwrap(), len)
}

fn write_file(docs: &[Vec<u8>], cluster_fields: Vec<u32>) -> FileSlice {
    let directory = RamDirectory::create();
    let path = Path::new("store");
    let mut writer = TraceDedupWriter::new(
        directory.open_write(path).unwrap(),
        None,
        cluster_fields,
        Default::default(),
    );
    for doc in docs {
        writer.add(doc).unwrap();
    }
    writer.close().unwrap();
    directory.open_read(path).unwrap()
}

fn zstd_store_len(docs: &[Vec<u8>]) -> usize {
    write_zstd_file(docs).len()
}

fn write_zstd_file(docs: &[Vec<u8>]) -> FileSlice {
    let directory = RamDirectory::create();
    let path = Path::new("store");
    let mut writer = StoreWriter::new(
        directory.open_write(path).unwrap(),
        Compressor::Zstd(ZstdCompressor::default()),
        16_384,
        false,
        None,
    )
    .unwrap();
    for doc in docs {
        writer.store_bytes(doc).unwrap();
    }
    writer.close().unwrap();
    directory.open_read(path).unwrap()
}

/// A writer for `merged` that sorts by trace and creation time, the way merges write.
fn merge_target(directory: &RamDirectory, schema: &Schema) -> StoreWriter {
    StoreWriter::new_with_schema(
        directory.open_write(Path::new("merged")).unwrap(),
        Compressor::TraceDedup(TraceDedupCompressor {
            compression_level: None,
            cluster_by: vec!["trace".to_string(), "created".to_string()],
        }),
        16384,
        false,
        None,
        &Default::default(),
        schema,
    )
    .unwrap()
}

fn assert_reads_back(docs: &[Vec<u8>], reader: &StoreReader) {
    assert_eq!(reader.decompressor(), Decompressor::TraceDedup);
    // Point reads of a large store are sampled. The scan below compares every document.
    let stride = docs.len() / 3000 + 1;
    for (id, doc) in docs.iter().enumerate().step_by(stride) {
        assert_eq!(
            reader.get_document_bytes(id as u32).unwrap().as_slice(),
            doc,
            "doc {id}"
        );
    }
    for (id, doc) in docs.iter().enumerate().rev().step_by(7 * stride) {
        assert_eq!(
            reader.get_document_bytes(id as u32).unwrap().as_slice(),
            doc,
            "doc {id}"
        );
    }
    #[cfg(feature = "quickwit")]
    for (id, doc) in docs.iter().enumerate().step_by(3 * stride) {
        let read = futures::executor::block_on(reader.get_document_bytes_async(id as u32)).unwrap();
        assert_eq!(read.as_slice(), doc, "doc {id}");
    }
    let scanned: Vec<_> = reader.iter_raw(None).map(Result::unwrap).collect();
    assert_eq!(scanned.len(), docs.len());
    for (id, (read, doc)) in scanned.iter().zip(docs).enumerate() {
        assert_eq!(read.as_slice(), doc, "doc {id}");
    }
    assert!(reader.get_document_bytes(docs.len() as u32).is_err());
}

fn cluster_fields(schema: &Schema) -> Vec<u32> {
    ["trace", "created"]
        .map(|name| schema.get_field(name).unwrap().field_id())
        .to_vec()
}

#[test]
fn growing_traces_are_stored_once() {
    let schema = schema();
    let docs = growing_traces(&schema, 12, 40);
    let zstd_len = zstd_store_len(&docs);
    for fields in [Vec::new(), cluster_fields(&schema)] {
        let (reader, len) = write(&docs, fields);
        assert_reads_back(&docs, &reader);
        assert!(
            len * 4 < zstd_len,
            "{len} bytes, block zstd store is {zstd_len}"
        );
    }
}

#[test]
fn small_documents_go_to_columnar_pages() {
    let schema = schema();
    let docs = small_spans(&schema, 60_000);
    let zstd_len = zstd_store_len(&docs);
    for fields in [Vec::new(), cluster_fields(&schema)] {
        let (reader, len) = write(&docs, fields);
        assert_reads_back(&docs, &reader);
        assert!(
            len * 10 < zstd_len * 9,
            "{len} bytes, block zstd store is {zstd_len}"
        );
    }
}

#[test]
fn mixed_and_unparseable_documents() {
    let schema = schema();
    let mut rng = Rng(77);
    let mut docs = small_spans(&schema, 500);
    docs.extend(growing_traces(&schema, 3, 12));
    let noise: Vec<u8> = (0..300_000).map(|_| rng.next() as u8).collect();
    docs.push(noise.clone());
    docs.push(Vec::new());
    docs.push(vec![0x81]);
    docs.push(noise[1000..250_000].to_vec());
    docs.push(b"not a document".to_vec());
    docs.extend(small_spans(&schema, 40));
    for fields in [Vec::new(), cluster_fields(&schema)] {
        let (reader, _) = write(&docs, fields);
        assert_reads_back(&docs, &reader);
    }
}

#[test]
fn layout_reads_documents_for_a_caller_that_does_its_own_io() {
    let schema = schema();
    let mut docs = small_spans(&schema, 500);
    docs.extend(growing_traces(&schema, 3, 12));
    let file = write_file(&docs, cluster_fields(&schema));
    let (footer, body) = DocStoreFooter::extract_footer(file).unwrap();
    let (data, metadata) = body.split(footer.offset as usize);
    let layout = TraceDedupLayout::open(&metadata.read_bytes().unwrap()).unwrap();
    assert_eq!(layout.num_docs() as usize, docs.len());
    let part = |part| {
        let compressed = data
            .slice(layout.byte_range(part).unwrap())
            .read_bytes()
            .unwrap();
        layout.decompress(part, &compressed).unwrap()
    };
    let mut kinds = [0; 2];
    for (id, doc) in docs.iter().enumerate() {
        let read = match layout.locate(id as u32).unwrap() {
            TraceDedupLocation::Columnar { page, row } => {
                kinds[0] += 1;
                let page = part(TraceDedupPart::ColumnarPage(page));
                let rows = if row == 0 { vec![0] } else { vec![0, row] };
                let mut output = Vec::new();
                let ends = layout
                    .append_columnar_documents(&page, &rows, &mut output)
                    .unwrap();
                output[if row == 0 { 0 } else { ends[0] }..].to_vec()
            }
            TraceDedupLocation::Extents { block, index } => {
                kinds[1] += 1;
                let directory = part(TraceDedupPart::DirectoryBlock(block));
                let extents = layout.extents(&directory, index).unwrap();
                let pages: Vec<_> = extents
                    .log_pages()
                    .iter()
                    .map(|&page| part(TraceDedupPart::LogPage(page)))
                    .collect();
                layout.assemble(&extents, &pages).unwrap().to_vec()
            }
        };
        assert_eq!(&read, doc, "doc {id}");
    }
    assert!(kinds[0] > 0 && kinds[1] > 0, "{kinds:?}");
    assert!(layout.locate(docs.len() as u32).is_err());
}

#[test]
fn empty_store_and_single_document() {
    let (reader, _) = write(&[], Vec::new());
    assert_reads_back(&[], &reader);
    let docs = small_spans(&schema(), 1);
    let (reader, _) = write(&docs, cluster_fields(&schema()));
    assert_reads_back(&docs, &reader);
}

// An empty store opens no scratch files. A nonempty store uses the configured
// directory and surfaces a missing directory on its first buffered write.
#[test]
fn scratch_files_use_the_configured_directory() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing");
    let directory = RamDirectory::create();
    let writer = |name, dir: &Path| {
        TraceDedupWriter::new(
            directory.open_write(Path::new(name)).unwrap(),
            None,
            cluster_fields(&schema()),
            Default::default(),
        )
        .with_temp_dir(dir)
    };

    writer("empty", &missing).close().unwrap();
    let docs = small_spans(&schema(), 1);
    assert_eq!(
        writer("missing", &missing)
            .add(&docs[0])
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::NotFound
    );
    let mut writer = writer("configured", dir.path());
    writer.add(&docs[0]).unwrap();
    writer.close().unwrap();
    let file = directory.open_read(Path::new("configured")).unwrap();
    assert_reads_back(&docs, &StoreReader::open(file, 10, None).unwrap());
}

#[test]
fn iteration_skips_deleted_documents() {
    let schema = schema();
    let mut docs = small_spans(&schema, 300);
    docs.extend(growing_traces(&schema, 2, 10));
    let (reader, _) = write(&docs, cluster_fields(&schema));
    let deleted: Vec<u32> = (0..docs.len() as u32).filter(|id| id % 3 == 1).collect();
    let alive = AliveBitSet::for_test_from_deleted_docs(&deleted, docs.len() as u32);
    let scanned: Vec<_> = reader.iter_raw(Some(&alive)).map(Result::unwrap).collect();
    let expected: Vec<_> = docs
        .iter()
        .enumerate()
        .filter(|(id, _)| id % 3 != 1)
        .collect();
    assert_eq!(scanned.len(), expected.len());
    for (read, (id, doc)) in scanned.iter().zip(expected) {
        assert_eq!(read.as_slice(), doc, "doc {id}");
    }
}

#[test]
fn merging_stores_matches_writing_their_documents_together() {
    let schema = schema();
    let mut docs = growing_traces(&schema, 6, 20);
    docs.extend(small_spans(&schema, 2000));
    for (id, suffix) in [(0, 'z'), (800, 'q'), (1600, 'a')] {
        docs[id] = serialize(
            &schema,
            serde_json::json!({
                "id": id,
                "trace": format!("{}{suffix}", "x".repeat(1024)),
                "created": 0,
            }),
        );
    }
    let directory = RamDirectory::create();
    let mut writer = merge_target(&directory, &schema);
    let mut sources = Vec::new();
    let mut survivors = Vec::new();
    for part in docs.chunks(docs.len() / 3 + 1) {
        let deleted: Vec<u32> = (0..part.len() as u32).filter(|id| id % 5 == 2).collect();
        survivors.extend(
            part.iter()
                .enumerate()
                .filter(|(id, _)| id % 5 != 2)
                .map(|(_, doc)| doc.clone()),
        );
        sources.push((
            write(part, cluster_fields(&schema)).0,
            AliveBitSet::for_test_from_deleted_docs(&deleted, part.len() as u32),
        ));
    }
    let sources: Vec<_> = sources
        .iter()
        .map(|(reader, alive)| (reader, Some(alive)))
        .collect();
    assert!(writer.is_trace_dedup());
    writer.copy_all(&sources).unwrap();
    // Sources that sort by the same fields are merged without buffering their documents:
    // only the ids are kept.
    assert!(writer.mem_usage() <= survivors.len() * 8 + 8);
    writer.close().unwrap();
    let file = directory.open_read(Path::new("merged")).unwrap();
    let written_together = write_file(&survivors, cluster_fields(&schema));
    assert_eq!(
        file.read_bytes().unwrap().as_slice(),
        written_together.read_bytes().unwrap().as_slice()
    );
    assert_reads_back(&survivors, &StoreReader::open(file, 10, None).unwrap());
}

#[test]
fn merging_stores_in_another_order_matches_writing_their_documents_together() {
    let schema = schema();
    let mut docs = growing_traces(&schema, 6, 40);
    docs.extend(small_spans(&schema, 2000));
    let parts: Vec<_> = docs.chunks(docs.len() / 3 + 1).collect();
    // A block store, a store laid out the way the target is, and one sorted by no field.
    let readers = [
        StoreReader::open(write_zstd_file(parts[0]), 1, None).unwrap(),
        write(parts[1], cluster_fields(&schema)).0,
        write(parts[2], Vec::new()).0,
    ];
    let mut alive = Vec::new();
    let mut survivors = Vec::new();
    for part in &parts {
        let deleted: Vec<u32> = (0..part.len() as u32).filter(|id| id % 5 == 2).collect();
        survivors.extend(
            part.iter()
                .enumerate()
                .filter(|(id, _)| id % 5 != 2)
                .map(|(_, doc)| doc.clone()),
        );
        alive.push(AliveBitSet::for_test_from_deleted_docs(
            &deleted,
            part.len() as u32,
        ));
    }
    let sources: Vec<_> = readers
        .iter()
        .zip(&alive)
        .map(|(reader, alive)| (reader, Some(alive)))
        .collect();
    let directory = RamDirectory::create();
    let mut writer = merge_target(&directory, &schema);
    writer.copy_all(&sources).unwrap();
    // The block store is read front to back once, and then once more for each large document.
    let blocks = readers[0].block_checkpoints().count();
    let large = parts[0].iter().filter(|doc| doc.len() >= 32 << 10).count();
    assert!(large > 20);
    assert!(readers[0].cache_stats().cache_misses >= blocks + large * 4 / 5 - 1);
    assert!(writer.mem_usage() <= survivors.len() * 8 + 8);
    writer.close().unwrap();
    let file = directory.open_read(Path::new("merged")).unwrap();
    let (_, written_together) = write(&survivors, cluster_fields(&schema));
    assert_eq!(file.len(), written_together);
    assert_reads_back(&survivors, &StoreReader::open(file, 10, None).unwrap());
}

#[test]
fn sort_keys_order_documents_by_their_fields() {
    let schema = schema();
    let mut expected = Vec::new();
    for trace in [
        None,
        Some(""),
        Some("a"),
        Some("a\0"),
        Some("a\0b"),
        Some("ab"),
        Some("b"),
    ] {
        for created in [i64::MIN, -5, 0, 7, i64::MAX] {
            expected.push((trace, created));
        }
    }
    let fields = cluster_fields(&schema);
    let mut keyed: Vec<_> = expected
        .iter()
        .rev()
        .map(|&(trace, created)| {
            let mut json = serde_json::json!({"created": created, "input": "x"});
            if let Some(trace) = trace {
                json["trace"] = trace.into();
            }
            let mut key = Vec::new();
            append_sort_key(
                &serialize(&schema, json),
                &fields,
                &mut Vec::new(),
                &mut key,
            );
            (key, (trace, created))
        })
        .collect();
    keyed.sort();
    assert_eq!(
        keyed.into_iter().map(|(_, doc)| doc).collect::<Vec<_>>(),
        expected
    );
}

#[test]
fn columnar_pages_use_every_column_encoding() {
    let schema = schema();
    let docs: Vec<Vec<u8>> = (0..4000usize)
        .map(|id| {
            serialize(
                &schema,
                serde_json::json!({
                    "id": id * 3,
                    "trace": "one trace",
                    "created": (id as i64 - 2000) * 1_000_003,
                    "input": format!("unique input {id}"),
                    "meta": {"name": format!("name {}", id % 300), "model": format!("m{}", id % 2)},
                    "score": id as f64 * 0.5,
                    "flag": id % 3 == 0,
                    "ip": format!("10.1.{}.{}", id / 256, id % 256),
                }),
            )
        })
        .collect();
    let mut builder = PageBuilder::default();
    let (mut skeleton, mut leaves) = (Vec::new(), Vec::new());
    for doc in &docs {
        split_doc(doc, &mut skeleton, &mut leaves).unwrap();
        assert!(builder.add(doc, &skeleton, &leaves));
    }
    let page = builder.finish();

    let mut pos = 0;
    try_read_vint(&page, &mut pos).unwrap();
    try_read_vint(&page, &mut pos).unwrap();
    let mut modes = Vec::new();
    for _ in 0..try_read_vint(&page, &mut pos).unwrap() {
        modes.push(page[pos] & 15);
        pos += 1;
        try_read_vint(&page, &mut pos).unwrap();
    }
    modes.sort_unstable();
    modes.dedup();
    assert_eq!(
        modes,
        [0, 1, 2, 3],
        "plain, constant and both dictionary widths"
    );

    let mut cursor = PageCursor::default();
    cursor.load(&page);
    let mut read = Vec::new();
    for (id, doc) in docs.iter().enumerate() {
        read.clear();
        cursor.emit_next(&page, &mut read);
        assert_eq!(&read, doc, "doc {id}");
    }
    for row in [0, 1, 777, 3998] {
        cursor.load(&page);
        for row in [row, (row + 500).min(3999)] {
            cursor.skip_to(&page, row);
            read.clear();
            cursor.emit_next(&page, &mut read);
            assert_eq!(read, docs[row], "doc {row}");
        }
    }
}

fn index_docs(count: usize) -> Vec<serde_json::Value> {
    let mut rng = Rng(5);
    let mut conversations = vec![String::new(); 5];
    (0..count)
        .map(|id| {
            let trace = id % conversations.len();
            if id % 4 == 0 {
                return serde_json::json!({"id": id, "trace": format!("t{trace}"), "created": id, "flag": true});
            }
            conversations[trace].push_str(&rng.text(120));
            serde_json::json!({
                "id": id,
                "trace": format!("t{trace}"),
                "created": id,
                "input": conversations[trace].as_str(),
            })
        })
        .collect()
}

fn assert_index_holds(
    index: &Index,
    docs: &[serde_json::Value],
    decompressor: Decompressor,
    deleted_trace: Option<&str>,
) {
    let live = |doc: &&serde_json::Value| Some(doc["trace"].as_str().unwrap()) != deleted_trace;
    let schema = index.schema();
    let id_field = schema.get_field("id").unwrap();
    let searcher = index.reader().unwrap().searcher();
    let mut seen = 0;
    for segment_reader in searcher.segment_readers() {
        let store = segment_reader.get_store_reader(10).unwrap();
        assert_eq!(store.decompressor(), decompressor);
        for doc in store.iter::<TantivyDocument>(segment_reader.alive_bitset()) {
            let doc = doc.unwrap();
            let id = doc.get_first(id_field).unwrap().as_u64().unwrap() as usize;
            assert!(live(&&docs[id]), "doc {id} was deleted");
            let expected = TantivyDocument::parse_json(&schema, &docs[id].to_string()).unwrap();
            assert_eq!(doc.to_json(&schema), expected.to_json(&schema));
            seen += 1;
        }
    }
    assert_eq!(seen, docs.iter().filter(live).count());
}

fn merge_into(source: Compressor, target: Compressor) {
    let decompressors = [source.clone(), target.clone()].map(Decompressor::from);
    let docs = index_docs(300);
    let mut index = Index::builder()
        .schema(schema())
        .settings(IndexSettings {
            docstore_compression: source,
            ..Default::default()
        })
        .create_in_ram()
        .unwrap();
    {
        let mut writer: IndexWriter = index.writer_for_tests().unwrap();
        writer.set_merge_policy(Box::new(NoMergePolicy));
        for chunk in docs.chunks(100) {
            for doc in chunk {
                writer
                    .add_document(
                        TantivyDocument::parse_json(&index.schema(), &doc.to_string()).unwrap(),
                    )
                    .unwrap();
            }
            writer.commit().unwrap();
        }
    }
    assert!(index.searchable_segment_ids().unwrap().len() > 1);
    assert_index_holds(&index, &docs, decompressors[0], None);

    index.settings_mut().docstore_compression = target;
    {
        let mut writer: IndexWriter = index.writer_for_tests().unwrap();
        writer.set_merge_policy(Box::new(NoMergePolicy));
        let trace = index.schema().get_field("trace").unwrap();
        writer.delete_term(Term::from_field_text(trace, "t3"));
        writer.commit().unwrap();
        writer
            .merge(&index.searchable_segment_ids().unwrap())
            .wait()
            .unwrap();
        writer.wait_merging_threads().unwrap();
    }
    assert_eq!(index.searchable_segment_ids().unwrap().len(), 1);
    assert_index_holds(&index, &docs, decompressors[1], Some("t3"));
}

#[test]
fn index_commits_and_merges() {
    let trace_dedup = Compressor::TraceDedup(TraceDedupCompressor {
        compression_level: None,
        cluster_by: vec!["trace".to_string(), "created".to_string()],
    });
    let zstd = Compressor::Zstd(ZstdCompressor::default());
    merge_into(trace_dedup.clone(), trace_dedup.clone());
    merge_into(zstd.clone(), trace_dedup.clone());
    merge_into(trace_dedup, zstd);
}

// Stored fields must follow the merger's doc IDs even when equal cluster keys
// are interleaved across sorted segments and some documents have been deleted.
#[test]
fn index_sorted_merge_preserves_stored_doc_ids() -> crate::Result<()> {
    use crate::{IndexSortByField, Order};

    let schema = schema();
    let id = schema.get_field("id")?;
    let trace = schema.get_field("trace")?;
    let index = Index::builder()
        .schema(schema)
        .settings(IndexSettings {
            sort_by_field: Some(IndexSortByField {
                field: "id".to_string(),
                order: Order::Desc,
            }),
            docstore_compression: Compressor::TraceDedup(TraceDedupCompressor {
                compression_level: None,
                cluster_by: vec!["trace".to_string()],
            }),
            ..Default::default()
        })
        .create_in_ram()?;
    let mut writer: IndexWriter = index.writer_for_tests()?;
    writer.set_merge_policy(Box::new(NoMergePolicy));
    for ids in [[8, 6, 4, 2], [7, 5, 3, 1]] {
        for value in ids {
            let key = if value == 6 || value == 3 {
                "deleted"
            } else {
                "retained"
            };
            writer.add_document(crate::doc!(id => value as u64, trace => key))?;
        }
        writer.commit()?;
    }
    writer.delete_term(Term::from_field_text(trace, "deleted"));
    writer.commit()?;
    writer.merge(&index.searchable_segment_ids()?).wait()?;

    let searcher = index.reader()?.searcher();
    assert_eq!(searcher.segment_readers().len(), 1);
    let segment = &searcher.segment_readers()[0];
    assert_eq!(segment.max_doc(), 6);
    let store = segment.get_store_reader(1)?;
    for (doc_id, value) in [8, 7, 5, 4, 2, 1].into_iter().enumerate() {
        let doc: TantivyDocument = store.get(doc_id as u32)?;
        assert_eq!(
            doc.get_first(id).and_then(|value| value.as_u64()),
            Some(value)
        );
    }
    Ok(())
}

#[test]
fn layout_rejects_invalid_metadata_and_directory() {
    use crate::store::compression_zstd_block::{compress, new_compressor};

    let mut compressor = new_compressor(None, None, &Default::default()).unwrap();
    let mut compressed = Vec::new();
    // Two extent documents, a one-byte log, and no dictionaries.
    let metadata = [
        super::FORMAT_VERSION,
        130,
        0,
        0,
        132,
        129,
        160,
        128,
        128,
        129,
        129,
        129,
        129,
        0,
        0,
        128,
        128,
    ];
    for end in 0..metadata.len() {
        compress(&metadata[..end], &mut compressed, &mut compressor).unwrap();
        assert!(TraceDedupLayout::open(&compressed).is_err(), "prefix {end}");
    }
    for positions in [[128, 129], [132, 128]] {
        let mut invalid = metadata[..13].to_vec();
        invalid.push(1);
        invalid.extend(positions);
        invalid.extend(&metadata[14..]);
        compress(&invalid, &mut compressed, &mut compressor).unwrap();
        assert!(TraceDedupLayout::open(&compressed).is_err());
    }
    compress(&metadata, &mut compressed, &mut compressor).unwrap();
    let layout = TraceDedupLayout::open(&compressed).unwrap();
    assert!(layout
        .byte_range(TraceDedupPart::LogPage(usize::MAX))
        .is_err());
    for recipe in [
        &[130, 128][..],
        &[129, 128],
        &[130, 129, 129],
        &[130, 128, 128],
        &[130, 128, 130],
    ] {
        assert!(layout.extents(recipe, 0).is_err());
    }
    let mut oversized_vint = vec![0; 9];
    oversized_vint.push(130);
    assert!(layout.extents(&oversized_vint, 0).is_err());
    assert_eq!(
        layout.extents(&[130, 128, 129], 0).unwrap().log_pages(),
        &[0]
    );
}

#[test]
fn layout_rejects_bad_columnar_pages_and_preserves_output() {
    let file = write_file(&[], vec![]);
    let (footer, body) = DocStoreFooter::extract_footer(file).unwrap();
    let (_, metadata) = body.split(footer.offset as usize);
    let layout = TraceDedupLayout::open(&metadata.read_bytes().unwrap()).unwrap();

    // One document with no fields, from one skeleton with no columns.
    let page = [129, 129, 128, 129, 128, 128, 128];
    let mut output = vec![42];
    for end in 0..page.len() {
        assert!(layout
            .append_columnar_documents(&page[..end], &[0], &mut output)
            .is_err());
        assert_eq!(output, [42]);
    }
    let mut bad_skeleton = page;
    bad_skeleton[4] = 129;
    assert!(layout
        .append_columnar_documents(&bad_skeleton, &[0], &mut output)
        .is_err());
    assert!(layout
        .append_columnar_documents(&page, &[0, 0], &mut output)
        .is_err());
    assert_eq!(output, [42]);
    assert_eq!(
        layout
            .append_columnar_documents(&page, &[0], &mut output)
            .unwrap(),
        [2]
    );
    assert_eq!(output, [42, 128]);
}

#[test]
fn cached_merge_shape_rejects_a_truncated_cell_in_a_later_row() {
    use crate::schema::document::type_codes::TEXT_CODE;

    // Two rows share a single text field. The second cell claims a byte past the page end.
    let page = common::OwnedBytes::new(vec![
        130, 129, 129, 0, 131, 134, 129, 0, 0, 0, 0, TEXT_CODE, 129, 128, 128, 128, 129, b'x', 129,
    ]);
    let mut cursor = PageCursor::default();
    cursor.load(&page).unwrap();
    let mut doc = Vec::new();
    cursor.emit_merge_row(&page, &mut doc).unwrap();
    assert_eq!(doc, [129, 0, 0, 0, 0, TEXT_CODE, 129, b'x']);
    doc.clear();
    assert!(cursor.emit_merge_row(&page, &mut doc).is_err());
}
