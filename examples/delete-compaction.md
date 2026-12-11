# Replay exact-term deletes during compaction

Build with the SSTable dictionary and the Zstd docstore codec.

```sh
cargo build --release --example delete-compaction --features quickwit,zstd-compression
```

Use an observability merge fixture archive containing `fixtures.json` and content-addressed
`blobs/`. Download it into an empty local directory using an AWS profile with read access.
Set `FIXTURE_S3_URI` to the archive's S3 URI and `FIXTURE_SHA256` to its expected digest.

```sh
aws s3 cp "$FIXTURE_S3_URI" "$FIXTURE_DIR/fixtures.tar.zst"
(cd "$FIXTURE_DIR" && printf '%s  fixtures.tar.zst\n' "$FIXTURE_SHA256" | shasum -a 256 -c - && tar -xf fixtures.tar.zst)
python3 examples/stage-delete-fixture.py "$FIXTURE_DIR" native_64_segments_cross_blocks "$FIXTURE_DIR/index"
target/release/examples/delete-compaction "$FIXTURE_DIR/index" _full_row_id 100 merge
```

The staging script requires Python 3.11 or later. It verifies the selected component hashes
and hard-links them into a new index on the same filesystem. Use `--scenario deletes_1pct`
to start with the archive's prepared deletions. An existing, quiescent local Tantivy
index can also be supplied directly to the Rust executable.

Each run creates a disposable sibling index, takes every Nth dictionary key in each input
segment, deduplicates the keys, and shuffles them with a fixed seed. It enumerates live
matching postings before timing to determine the expected number of deletions. The
benchmark queues deletes through `IndexWriter::run`, measures commit, and optionally
measures merging all surviving segments into one. It verifies the live document count
after each phase. Use `commit` in place of `merge` to profile just delete application.
The JSON times exclude fixture preparation, delete submission, and validation.

```sh
samply record --save-only --presymbolicate -o delete.json.gz \
  target/release/examples/delete-compaction "$FIXTURE_DIR/index" _full_row_id 100 commit
```

Inspect the segment_updater thread for commit processing. The main thread also samples
fixture preparation. Run timing comparisons separately from profiling and alternate the
order of binaries on the same staged index.
