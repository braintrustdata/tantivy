use std::collections::{BTreeSet, HashSet};
use std::error::Error;
use std::fs;
use std::time::Instant;

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use tantivy::indexer::{NoMergePolicy, UserOperation};
use tantivy::schema::IndexRecordOption;
use tantivy::{DocSet, Index, IndexWriter, Term, TERMINATED};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [source, field_name, stride, mode] = args.as_slice() else {
        return Err("expected INDEX FIELD DELETE_STRIDE commit|merge".into());
    };
    let stride = stride.parse::<usize>()?;
    if stride == 0 || !matches!(mode.as_str(), "commit" | "merge") {
        return Err("expected positive stride and commit or merge".into());
    }
    let source = fs::canonicalize(source)?;
    let parent = source
        .parent()
        .ok_or("expected an index below the filesystem root")?;
    let scratch = tempfile::tempdir_in(parent)?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        if entry.file_type()?.is_file() && !entry.file_name().to_string_lossy().starts_with('.') {
            fs::hard_link(entry.path(), scratch.path().join(entry.file_name()))?;
        }
    }
    let index = Index::open_in_dir(scratch.path())?;
    let field = index.schema().get_field(field_name)?;
    let reader = index.reader()?;
    let searcher = reader.searcher();
    let before = searcher.num_docs();
    let mut keys = BTreeSet::new();
    for segment in searcher.segment_readers() {
        let inverted = segment.inverted_index(field)?;
        let mut stream = inverted.terms().stream()?;
        let mut ordinal = 0;
        while stream.advance() {
            if ordinal % stride == 0 {
                keys.insert(std::str::from_utf8(stream.key())?.to_owned());
            }
            ordinal += 1;
        }
    }
    let mut expected_deleted = 0u64;
    for segment in searcher.segment_readers() {
        let inverted = segment.inverted_index(field)?;
        let mut stream = inverted.terms().stream()?;
        let mut deleted = HashSet::new();
        while stream.advance() {
            if keys.contains(std::str::from_utf8(stream.key())?) {
                let mut postings = inverted
                    .read_postings_from_terminfo(stream.value(), IndexRecordOption::Basic)?;
                let mut doc = postings.doc();
                while doc != TERMINATED {
                    if !segment.is_deleted(doc) {
                        deleted.insert(doc);
                    }
                    doc = postings.advance();
                }
            }
        }
        expected_deleted += deleted.len() as u64;
    }
    assert!(expected_deleted > 0 && expected_deleted < before);
    let mut terms: Vec<_> = keys
        .iter()
        .map(|key| UserOperation::Delete(Term::from_field_text(field, key)))
        .collect();
    terms.shuffle(&mut StdRng::seed_from_u64(42));
    let mut writer: IndexWriter = index.writer_with_num_threads(1, 50_000_000)?;
    writer.set_merge_policy(Box::new(NoMergePolicy));
    writer.run(terms)?;
    let start = Instant::now();
    writer.commit()?;
    let commit_ms = start.elapsed().as_secs_f64() * 1000.;
    reader.reload()?;
    assert_eq!(reader.searcher().num_docs(), before - expected_deleted);
    let mut merge_ms = None;
    if mode == "merge" {
        let ids = index.searchable_segment_ids()?;
        let start = Instant::now();
        writer.merge(&ids).wait()?;
        merge_ms = Some(start.elapsed().as_secs_f64() * 1000.);
        reader.reload()?;
        assert_eq!(reader.searcher().num_docs(), before - expected_deleted);
        assert_eq!(index.searchable_segment_ids()?.len(), 1);
    }
    println!(
        "{}",
        serde_json::json!({"segments": searcher.segment_readers().len(), "docs": before, "keys": keys.len(), "deleted": expected_deleted, "commit_ms": commit_ms, "merge_ms": merge_ms})
    );
    Ok(())
}
