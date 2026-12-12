//! Extension point for small per-segment values that are kept in `meta.json` and for dropping
//! fast field columns based on them.

use std::collections::BTreeMap;

use columnar::{ColumnarReader, ColumnarWriter};

/// String values attached to one segment and stored with its entry in `meta.json`.
pub type SegmentAttributes = BTreeMap<String, String>;

/// Computes a segment's attributes when it is flushed or merged, and chooses which fast field
/// columns the segment keeps.
pub trait SegmentAttributesHook: Send + Sync {
    /// Returns the attributes of a new segment from the fast field columns about to be written.
    fn on_flush(&self, columns: &ColumnarWriter) -> SegmentAttributes;

    /// Returns the attributes of a merged segment from the attributes and the fast field columns
    /// of the segments merged into it, skipping segments that have no live documents.
    fn on_merge(
        &self,
        inputs: &[&SegmentAttributes],
        columns: &[&ColumnarReader],
    ) -> SegmentAttributes;

    /// Returns whether the segment writes the fast field column `column_name`. Called on flush
    /// and on merge, with the attributes just computed for the segment. Columns of fields that
    /// are fast in the schema must be kept.
    fn keep_column(&self, column_name: &str, attributes: &SegmentAttributes) -> bool;
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use columnar::{ColumnarReader, ColumnarWriter};

    use super::{SegmentAttributes, SegmentAttributesHook};
    use crate::directory::RamDirectory;
    use crate::indexer::NoMergePolicy;
    use crate::schema::{Schema, FAST};
    use crate::{Index, IndexWriter, TantivyDocument};

    // Keeps `j.o.<key>` only for keys before the cutoff: the smallest `j.c` value written to the
    // segment, or the key past the first `MAX_KEYS` keys of the segment's columns if smaller.
    struct CutoffHook;

    const MAX_KEYS: usize = 2;

    fn key_past_cap<'a>(column_names: impl Iterator<Item = &'a str>) -> Option<String> {
        let keys: BTreeSet<&str> = column_names
            .filter_map(|name| name.strip_prefix("j\u{1}o\u{1}"))
            .collect();
        keys.into_iter().nth(MAX_KEYS).map(str::to_string)
    }

    fn cutoff_attributes(cutoffs: impl Iterator<Item = String>) -> SegmentAttributes {
        cutoffs
            .min()
            .map(|cutoff| SegmentAttributes::from([("cutoff".to_string(), cutoff)]))
            .unwrap_or_default()
    }

    impl SegmentAttributesHook for CutoffHook {
        fn on_flush(&self, columns: &ColumnarWriter) -> SegmentAttributes {
            let written = columns
                .min_str_value("j\u{1}c")
                .map(|min| String::from_utf8(min.to_vec()).unwrap());
            cutoff_attributes(
                written
                    .into_iter()
                    .chain(key_past_cap(columns.column_names())),
            )
        }

        fn on_merge(
            &self,
            inputs: &[&SegmentAttributes],
            columns: &[&ColumnarReader],
        ) -> SegmentAttributes {
            let column_names: Vec<String> = columns
                .iter()
                .flat_map(|columnar| columnar.list_columns().unwrap())
                .map(|(name, _)| name)
                .collect();
            cutoff_attributes(
                inputs
                    .iter()
                    .filter_map(|attributes| attributes.get("cutoff").cloned())
                    .chain(key_past_cap(column_names.iter().map(String::as_str))),
            )
        }

        fn keep_column(&self, column_name: &str, attributes: &SegmentAttributes) -> bool {
            match (
                column_name.strip_prefix("j\u{1}o\u{1}"),
                attributes.get("cutoff"),
            ) {
                (Some(key), Some(cutoff)) => key < cutoff.as_str(),
                _ => true,
            }
        }
    }

    fn make_index(directory: RamDirectory, hook: bool) -> Index {
        let mut schema_builder = Schema::builder();
        schema_builder.add_json_field("j", FAST);
        let index = Index::create(directory, schema_builder.build(), Default::default()).unwrap();
        if hook {
            index.set_segment_attributes_hook(Arc::new(CutoffHook));
        }
        index
    }

    fn add_segment(index: &Index, writer: &mut IndexWriter, docs: &[&str]) {
        for doc in docs {
            writer
                .add_document(TantivyDocument::parse_json(&index.schema(), doc).unwrap())
                .unwrap();
        }
        writer.commit().unwrap();
    }

    fn segment_columns(index: &Index) -> Vec<(SegmentAttributes, Vec<String>)> {
        let reader = index.reader().unwrap();
        reader
            .searcher()
            .segment_readers()
            .iter()
            .map(|segment_reader| {
                let meta = index
                    .searchable_segment_metas()
                    .unwrap()
                    .into_iter()
                    .find(|meta| meta.id() == segment_reader.segment_id())
                    .unwrap();
                let mut columns: Vec<String> = segment_reader
                    .fast_fields()
                    .columnar()
                    .list_columns()
                    .unwrap()
                    .into_iter()
                    .map(|(name, _)| name.replace('\u{1}', "."))
                    .collect();
                columns.sort();
                (meta.attributes().clone(), columns)
            })
            .collect()
    }

    fn cutoff(value: &str) -> SegmentAttributes {
        SegmentAttributes::from([("cutoff".to_string(), value.to_string())])
    }

    // Verifies that a flushed segment gets the attributes the hook computes from its columns,
    // that columns the hook rejects are not written, and that the attributes survive reopening
    // the index from `meta.json`.
    #[test]
    fn flush_writes_attributes_and_drops_columns() {
        let directory = RamDirectory::create();
        let index = make_index(directory.clone(), true);
        let mut writer: IndexWriter = index.writer_for_tests().unwrap();
        add_segment(
            &index,
            &mut writer,
            &[
                r#"{"j": {"c": "m", "o": {"a": 1, "z": 2}}}"#,
                r#"{"j": {"c": "k", "o": {"b": 3}}}"#,
            ],
        );
        let expected = vec![(
            cutoff("k"),
            vec!["j.c".to_string(), "j.o.a".to_string(), "j.o.b".to_string()],
        )];
        assert_eq!(segment_columns(&index), expected);
        assert_eq!(segment_columns(&Index::open(directory).unwrap()), expected);
    }

    // Verifies that a merged segment gets the attributes the hook combines from its inputs and
    // drops the columns those attributes rule out, here `j.o.j`, which only the segment with the
    // larger cutoff kept.
    #[test]
    fn merge_combines_attributes_and_drops_columns() {
        let index = make_index(RamDirectory::create(), true);
        let mut writer: IndexWriter = index.writer_for_tests().unwrap();
        writer.set_merge_policy(Box::new(NoMergePolicy));
        add_segment(
            &index,
            &mut writer,
            &[r#"{"j": {"c": "k", "o": {"a": 1, "j": 2}}}"#],
        );
        add_segment(
            &index,
            &mut writer,
            &[r#"{"j": {"c": "e", "o": {"a": 1, "d": 2}}}"#],
        );
        let segment_ids = index.searchable_segment_ids().unwrap();
        writer.merge(&segment_ids).wait().unwrap();
        writer.wait_merging_threads().unwrap();
        assert_eq!(
            segment_columns(&index),
            vec![(
                cutoff("e"),
                vec!["j.c".to_string(), "j.o.a".to_string(), "j.o.d".to_string()],
            )]
        );
    }

    // Verifies that the hook sees the merged segment's columns: each input has 2 keys, within
    // `MAX_KEYS`, so neither gets a cutoff at flush, but together they have 4, so the merged
    // segment gets a cutoff at the third key and keeps only the first 2.
    #[test]
    fn merge_caps_columns_across_inputs() {
        let index = make_index(RamDirectory::create(), true);
        let mut writer: IndexWriter = index.writer_for_tests().unwrap();
        writer.set_merge_policy(Box::new(NoMergePolicy));
        add_segment(&index, &mut writer, &[r#"{"j": {"o": {"a": 1, "b": 2}}}"#]);
        add_segment(&index, &mut writer, &[r#"{"j": {"o": {"c": 3, "d": 4}}}"#]);
        assert_eq!(
            segment_columns(&index)
                .into_iter()
                .map(|(attributes, _)| attributes)
                .collect::<Vec<_>>(),
            vec![SegmentAttributes::new(), SegmentAttributes::new()]
        );
        let segment_ids = index.searchable_segment_ids().unwrap();
        writer.merge(&segment_ids).wait().unwrap();
        writer.wait_merging_threads().unwrap();
        assert_eq!(
            segment_columns(&index),
            vec![(cutoff("c"), vec!["j.o.a".to_string(), "j.o.b".to_string()])]
        );
    }

    // Verifies that without a hook, segments keep every column and `meta.json` has no
    // `attributes` key, so indexes written without a hook are unchanged.
    #[test]
    fn no_hook_keeps_columns_and_meta_json() {
        let directory = RamDirectory::create();
        let index = make_index(directory.clone(), false);
        let mut writer: IndexWriter = index.writer_for_tests().unwrap();
        add_segment(
            &index,
            &mut writer,
            &[r#"{"j": {"c": "k", "o": {"z": 1}}}"#],
        );
        assert_eq!(
            segment_columns(&index),
            vec![(
                SegmentAttributes::new(),
                vec!["j.c".to_string(), "j.o.z".to_string()],
            )]
        );
        let meta_json = String::from_utf8(
            crate::Directory::atomic_read(&directory, "meta.json".as_ref()).unwrap(),
        )
        .unwrap();
        assert!(!meta_json.contains("attributes"), "{meta_json}");
    }
}
