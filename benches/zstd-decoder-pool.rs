use std::hint::black_box;
use std::time::Duration;

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use tantivy::schema::{Schema, TantivyDocument, STORED};
use tantivy::store::{Compressor, ZstdCompressor};
use tantivy::{DocAddress, Executor, Index, IndexReader, IndexSettings, IndexWriter};

fn zstd_decoder_pool(c: &mut Criterion) {
    let mut schema = Schema::builder();
    let payload = schema.add_json_field("payload", STORED);
    let index = Index::builder()
        .schema(schema.build())
        .settings(IndexSettings {
            docstore_compression: Compressor::Zstd(ZstdCompressor::default()),
            docstore_blocksize: 128 * 1024,
            ..Default::default()
        })
        .create_in_ram()
        .unwrap();
    let mut writer: IndexWriter = index.writer_with_num_threads(1, 50_000_000).unwrap();
    let documents: Vec<_> = include_str!("wiki.json")
        .lines()
        .map(|line| {
            let mut document = TantivyDocument::new();
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            document.add_field_value(payload, value);
            writer.add_document(document.clone()).unwrap();
            document
        })
        .collect();
    writer.commit().unwrap();
    writer.wait_merging_threads().unwrap();

    let reader: IndexReader = index
        .reader_builder()
        .doc_store_cache_num_blocks(0)
        .try_into()
        .unwrap();
    let searcher = reader.searcher();
    assert_eq!(searcher.segment_readers().len(), 1);
    let mut group = c.benchmark_group("zstd-decoder-pool");
    group.sample_size(30);
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(6));
    group.throughput(Throughput::Elements(documents.len() as u64));
    for (label, executor) in [
        ("one-worker", Executor::single_thread()),
        (
            "eight-workers",
            Executor::multi_thread(8, "zstd-bench").unwrap(),
        ),
    ] {
        let read_batch = || {
            executor
                .map(
                    |doc_id| searcher.doc::<TantivyDocument>(DocAddress::new(0, doc_id)),
                    0..documents.len() as u32,
                )
                .unwrap()
        };
        let misses = searcher.doc_store_cache_stats().cache_misses;
        assert_eq!(read_batch(), documents);
        assert_eq!(
            searcher.doc_store_cache_stats().cache_misses - misses,
            documents.len()
        );
        group.bench_function(label, |b| b.iter(|| black_box(read_batch())));
    }
    group.finish();
}

criterion_group!(benches, zstd_decoder_pool);
criterion_main!(benches);
