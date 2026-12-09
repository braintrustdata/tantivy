//! Columnar pages for small documents.
//!
//! A page stores each distinct document skeleton once (see `doc_layout::split_doc`). Values go
//! into columns keyed by field path and shared by every skeleton in the page, so one column
//! holds every `metadata.model` of the page whatever else those documents carry. A column is
//! stored as a single constant, as a dictionary with one index per row, or as plain values.
//!
//! Page layout:
//!
//! ```text
//! vint documents, vint skeletons, vint columns
//! per column:   byte (mode | kind << 4), vint payload length
//! per skeleton: vint length, bytes, vint column count, vint column ids in document order
//! per document: vint skeleton id
//! column payloads
//! ```

#[cfg(feature = "mmap")]
use rustc_hash::FxHashMap;

#[cfg(feature = "mmap")]
use super::doc_layout::Leaf;
use super::doc_layout::{cell_width, leaf_kind, DELTA8, VAR};
use super::{read_vint, write_vint};
use crate::schema::document::type_codes;

const PLAIN: u8 = 0;
const CONST: u8 = 1;
const DICT8: u8 = 2;
const DICT16: u8 = 3;

#[cfg(feature = "mmap")]
struct Column {
    kind: u8,
    distinct: FxHashMap<Box<[u8]>, u32>,
    /// Distinct values in first-seen order, as ranges of `arena`.
    values: Vec<(u32, u32)>,
    arena: Vec<u8>,
    /// For each row that carries this column, the index of its value.
    rows: Vec<u32>,
}

#[cfg(feature = "mmap")]
impl Column {
    fn value(&self, id: u32) -> &[u8] {
        let (start, len) = self.values[id as usize];
        &self.arena[start as usize..(start + len) as usize]
    }
}

#[cfg(feature = "mmap")]
fn put_cell(out: &mut Vec<u8>, kind: u8, value: &[u8]) {
    if kind == VAR {
        write_vint(out, value.len() as u64);
    }
    out.extend_from_slice(value);
}

#[cfg(feature = "mmap")]
#[derive(Default)]
pub(super) struct PageBuilder {
    skeleton_ids: FxHashMap<Vec<u8>, u32>,
    skeletons: Vec<Vec<u8>>,
    skeleton_columns: Vec<Vec<u32>>,
    column_ids: FxHashMap<u64, u32>,
    columns: Vec<Column>,
    doc_skeletons: Vec<u32>,
    new_columns: Vec<u32>,
    /// Running estimate of the serialized page size.
    bytes: usize,
}

#[cfg(feature = "mmap")]
impl PageBuilder {
    pub fn docs(&self) -> usize {
        self.doc_skeletons.len()
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Assigns a column to each value of a skeleton this page has not seen yet. Returns `None`
    /// and leaves the page untouched if two values of the document map to the same column, or a
    /// value maps to a column of another kind. Both mean a column key collision; the reader
    /// relies on a document contributing at most one value to a column.
    fn columns_for(&mut self, leaves: &[Leaf]) -> Option<Vec<u32>> {
        let mut columns = Vec::with_capacity(leaves.len());
        let mut next = self.columns.len() as u32;
        self.new_columns.clear();
        for (index, leaf) in leaves.iter().enumerate() {
            let id = match self.column_ids.get(&leaf.column) {
                Some(&id) if self.columns[id as usize].kind == leaf.kind => id,
                Some(_) => return None,
                None => match leaves[..index].iter().position(|l| l.column == leaf.column) {
                    Some(_) => return None,
                    None => {
                        self.new_columns.push(index as u32);
                        next += 1;
                        next - 1
                    }
                },
            };
            columns.push(id);
        }
        let mut sorted = columns.clone();
        sorted.sort_unstable();
        if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
            return None;
        }
        for &index in &self.new_columns {
            let leaf = &leaves[index as usize];
            self.column_ids
                .insert(leaf.column, self.columns.len() as u32);
            self.columns.push(Column {
                kind: leaf.kind,
                distinct: FxHashMap::default(),
                values: Vec::new(),
                arena: Vec::new(),
                rows: Vec::new(),
            });
            self.bytes += 3;
        }
        Some(columns)
    }

    /// Adds a document. Returns false, leaving the page untouched, if it cannot be stored here.
    pub fn add(&mut self, doc: &[u8], skeleton: &[u8], leaves: &[Leaf]) -> bool {
        let id = match self.skeleton_ids.get(skeleton) {
            Some(&id) => id,
            None => {
                let Some(columns) = self.columns_for(leaves) else {
                    return false;
                };
                let id = self.skeletons.len() as u32;
                self.bytes += skeleton.len() + 2 * columns.len() + 4;
                self.skeleton_ids.insert(skeleton.to_vec(), id);
                self.skeletons.push(skeleton.to_vec());
                self.skeleton_columns.push(columns);
                id
            }
        };
        for (leaf, &column) in leaves.iter().zip(&self.skeleton_columns[id as usize]) {
            let value = &doc[leaf.start as usize..(leaf.start + leaf.len) as usize];
            let column = &mut self.columns[column as usize];
            let value_id = match column.distinct.get(value) {
                Some(&value_id) => {
                    self.bytes += 1;
                    value_id
                }
                None => {
                    let value_id = column.values.len() as u32;
                    column.values.push((column.arena.len() as u32, leaf.len));
                    column.arena.extend_from_slice(value);
                    column.distinct.insert(value.into(), value_id);
                    self.bytes += value.len() + 2;
                    value_id
                }
            };
            column.rows.push(value_id);
        }
        self.doc_skeletons.push(id);
        self.bytes += 1;
        true
    }

    /// Serializes the page and resets the builder.
    pub fn finish(&mut self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.bytes + 64);
        let mut body = Vec::with_capacity(self.bytes);
        write_vint(&mut out, self.doc_skeletons.len() as u64);
        write_vint(&mut out, self.skeletons.len() as u64);
        write_vint(&mut out, self.columns.len() as u64);
        for column in &self.columns {
            let start = body.len();
            let kind = column.kind;
            let cell = |&(_, len): &(u32, u32)| len as usize + usize::from(kind == VAR);
            let distinct_bytes: usize = column.values.iter().map(cell).sum();
            let plain_bytes: usize = column
                .rows
                .iter()
                .map(|&id| cell(&column.values[id as usize]))
                .sum();
            let width = if column.values.len() <= 256 { 1 } else { 2 };
            let dictionary_wins = if kind == VAR {
                distinct_bytes + width * column.rows.len() + 4 < plain_bytes
            } else {
                column.values.len() * 4 <= column.rows.len()
            };
            let mode = if column.values.len() == 1 {
                put_cell(&mut body, kind, column.value(0));
                CONST
            } else if column.values.len() <= 65536 && dictionary_wins {
                write_vint(&mut body, column.values.len() as u64);
                write_vint(&mut body, column.rows.len() as u64);
                for &id in &column.rows {
                    if width == 1 {
                        body.push(id as u8);
                    } else {
                        body.extend_from_slice(&(id as u16).to_le_bytes());
                    }
                }
                for id in 0..column.values.len() as u32 {
                    put_cell(&mut body, kind, column.value(id));
                }
                if width == 1 {
                    DICT8
                } else {
                    DICT16
                }
            } else {
                let mut previous = 0u64;
                for &id in &column.rows {
                    let value = column.value(id);
                    if kind == DELTA8 {
                        let value = u64::from_le_bytes(value.try_into().unwrap());
                        body.extend_from_slice(&value.wrapping_sub(previous).to_le_bytes());
                        previous = value;
                    } else {
                        put_cell(&mut body, kind, value);
                    }
                }
                PLAIN
            };
            out.push(mode | kind << 4);
            write_vint(&mut out, (body.len() - start) as u64);
        }
        for (skeleton, columns) in self.skeletons.iter().zip(&self.skeleton_columns) {
            write_vint(&mut out, skeleton.len() as u64);
            out.extend_from_slice(skeleton);
            write_vint(&mut out, columns.len() as u64);
            for &column in columns {
                write_vint(&mut out, u64::from(column));
            }
        }
        for &skeleton in &self.doc_skeletons {
            write_vint(&mut out, u64::from(skeleton));
        }
        out.extend_from_slice(&body);
        *self = PageBuilder::default();
        out
    }
}

struct Skeleton {
    start: usize,
    len: usize,
    first_column: usize,
    columns: usize,
}

/// Decodes the documents of a page in order. Each column keeps a position, so producing the
/// next document costs only that document. Reaching a later document walks the values in
/// between without copying them.
#[derive(Default)]
pub(super) struct PageCursor {
    next_row: usize,
    /// Per column: mode and where its payload starts in the page.
    columns: Vec<(u8, usize)>,
    kinds: Vec<u8>,
    skipped: Vec<usize>,
    /// Per column: rows consumed, or the byte position for a plain variable-width column, and
    /// the running value of a delta column.
    state: Vec<(usize, u64)>,
    /// Per dictionary column of variable-width values: where each value starts.
    dictionary_offsets: Vec<Vec<u32>>,
    skeleton_columns: Vec<u32>,
    skeletons: Vec<Skeleton>,
    doc_skeletons: Vec<u32>,
}

impl PageCursor {
    pub fn load(&mut self, page: &[u8]) {
        let mut pos = 0;
        let docs = read_vint(page, &mut pos) as usize;
        let skeletons = read_vint(page, &mut pos) as usize;
        let columns = read_vint(page, &mut pos) as usize;
        self.columns.clear();
        self.kinds.clear();
        let mut payload = 0usize;
        for _ in 0..columns {
            let (mode, kind) = (page[pos] & 15, page[pos] >> 4);
            pos += 1;
            self.columns.push((mode, payload));
            self.kinds.push(kind);
            payload += read_vint(page, &mut pos) as usize;
        }
        self.skeleton_columns.clear();
        self.skeletons.clear();
        for _ in 0..skeletons {
            let len = read_vint(page, &mut pos) as usize;
            let start = pos;
            pos += len;
            let columns = read_vint(page, &mut pos) as usize;
            let first_column = self.skeleton_columns.len();
            for _ in 0..columns {
                self.skeleton_columns.push(read_vint(page, &mut pos) as u32);
            }
            self.skeletons.push(Skeleton {
                start,
                len,
                first_column,
                columns,
            });
        }
        self.doc_skeletons.clear();
        for _ in 0..docs {
            self.doc_skeletons.push(read_vint(page, &mut pos) as u32);
        }
        for column in &mut self.columns {
            column.1 += pos;
        }
        self.state.clear();
        self.state.resize(columns, (0, 0));
        self.dictionary_offsets.iter_mut().for_each(Vec::clear);
        self.dictionary_offsets.resize_with(columns, Vec::new);
        self.next_row = 0;
    }

    pub fn next_row(&self) -> usize {
        self.next_row
    }

    /// Moves forward to document `row` of `page`, which must be the page last passed to `load`.
    pub fn skip_to(&mut self, page: &[u8], row: usize) {
        if row == self.next_row {
            return;
        }
        self.skipped.clear();
        self.skipped.resize(self.skeletons.len(), 0);
        for &skeleton in &self.doc_skeletons[self.next_row..row] {
            self.skipped[skeleton as usize] += 1;
        }
        self.next_row = row;
        for (skeleton, &rows) in self.skeletons.iter().zip(&self.skipped) {
            if rows == 0 {
                continue;
            }
            for &column in &self.skeleton_columns
                [skeleton.first_column..skeleton.first_column + skeleton.columns]
            {
                let (mode, start) = self.columns[column as usize];
                let state = &mut self.state[column as usize];
                match (mode, self.kinds[column as usize]) {
                    (CONST, _) => {}
                    (PLAIN, VAR) => {
                        let mut at = if state.0 == 0 { start } else { state.0 };
                        for _ in 0..rows {
                            let len = read_vint(page, &mut at) as usize;
                            at += len;
                        }
                        state.0 = at;
                    }
                    (PLAIN, DELTA8) => {
                        for delta in
                            page[start + 8 * state.0..start + 8 * (state.0 + rows)].chunks_exact(8)
                        {
                            state.1 = state
                                .1
                                .wrapping_add(u64::from_le_bytes(delta.try_into().unwrap()));
                        }
                        state.0 += rows;
                    }
                    _ => state.0 += rows,
                }
            }
        }
    }

    /// Appends the next document of `page`, which must be the page last passed to `load`.
    pub fn emit_next(&mut self, page: &[u8], out: &mut Vec<u8>) {
        let skeleton = &self.skeletons[self.doc_skeletons[self.next_row] as usize];
        self.next_row += 1;
        let ids =
            &self.skeleton_columns[skeleton.first_column..skeleton.first_column + skeleton.columns];
        let skeleton = &page[skeleton.start..skeleton.start + skeleton.len];
        let mut row = Row {
            page,
            columns: &self.columns,
            state: &mut self.state,
            dictionary_offsets: &mut self.dictionary_offsets,
            ids,
            next: 0,
        };
        let mut pos = 0;
        let fields = copy_vint(skeleton, &mut pos, out);
        for _ in 0..fields {
            out.extend_from_slice(&skeleton[pos..pos + 4]);
            pos += 4;
            row.value(skeleton, &mut pos, out);
        }
    }
}

fn copy_vint(src: &[u8], pos: &mut usize, out: &mut Vec<u8>) -> u64 {
    let start = *pos;
    let value = read_vint(src, pos);
    out.extend_from_slice(&src[start..*pos]);
    value
}

struct Row<'a> {
    page: &'a [u8],
    columns: &'a [(u8, usize)],
    state: &'a mut [(usize, u64)],
    dictionary_offsets: &'a mut [Vec<u32>],
    ids: &'a [u32],
    next: usize,
}

impl Row<'_> {
    /// Writes the cell at byte position `at` and returns where it ends.
    fn cell(&self, kind: u8, at: usize, out: &mut Vec<u8>) -> usize {
        if kind == VAR {
            let mut pos = at;
            let len = read_vint(self.page, &mut pos) as usize;
            write_vint(out, len as u64);
            out.extend_from_slice(&self.page[pos..pos + len]);
            pos + len
        } else {
            let width = cell_width(kind);
            out.extend_from_slice(&self.page[at..at + width]);
            at + width
        }
    }

    fn leaf(&mut self, code: u8, out: &mut Vec<u8>) {
        let column = self.ids[self.next] as usize;
        self.next += 1;
        let (mode, start) = self.columns[column];
        let kind = leaf_kind(code).expect("skeleton holds a type code that is not a value");
        match mode {
            CONST => {
                self.cell(kind, start, out);
            }
            DICT8 | DICT16 => {
                let mut pos = start;
                let values = read_vint(self.page, &mut pos) as usize;
                let rows = read_vint(self.page, &mut pos) as usize;
                let row = self.state[column].0;
                self.state[column].0 += 1;
                let (id, values_start) = if mode == DICT8 {
                    (self.page[pos + row] as usize, pos + rows)
                } else {
                    let at = pos + 2 * row;
                    (
                        u16::from_le_bytes([self.page[at], self.page[at + 1]]) as usize,
                        pos + 2 * rows,
                    )
                };
                if kind == VAR {
                    if self.dictionary_offsets[column].is_empty() {
                        let mut at = values_start;
                        for _ in 0..values {
                            self.dictionary_offsets[column].push(at as u32);
                            let len = read_vint(self.page, &mut at) as usize;
                            at += len;
                        }
                    }
                    self.cell(kind, self.dictionary_offsets[column][id] as usize, out);
                } else {
                    self.cell(kind, values_start + cell_width(kind) * id, out);
                }
            }
            _ if kind == DELTA8 => {
                let (row, previous) = self.state[column];
                let at = start + 8 * row;
                let delta = u64::from_le_bytes(self.page[at..at + 8].try_into().unwrap());
                let value = previous.wrapping_add(delta);
                self.state[column] = (row + 1, value);
                out.extend_from_slice(&value.to_le_bytes());
            }
            _ if kind == VAR => {
                let at = match self.state[column].0 {
                    0 => start,
                    at => at,
                };
                self.state[column].0 = self.cell(kind, at, out);
            }
            _ => {
                let row = self.state[column].0;
                self.state[column].0 += 1;
                self.cell(kind, start + cell_width(kind) * row, out);
            }
        }
    }

    fn value(&mut self, skeleton: &[u8], pos: &mut usize, out: &mut Vec<u8>) {
        let code = skeleton[*pos];
        *pos += 1;
        out.push(code);
        match code {
            type_codes::NULL_CODE => {}
            type_codes::ARRAY_CODE => {
                for _ in 0..copy_vint(skeleton, pos, out) {
                    self.value(skeleton, pos, out);
                }
            }
            type_codes::OBJECT_CODE => {
                for index in 0..copy_vint(skeleton, pos, out) {
                    if index % 2 == 1 {
                        self.value(skeleton, pos, out);
                        continue;
                    }
                    out.push(skeleton[*pos]);
                    *pos += 1;
                    let len = copy_vint(skeleton, pos, out) as usize;
                    out.extend_from_slice(&skeleton[*pos..*pos + len]);
                    *pos += len;
                }
            }
            _ => self.leaf(code, out),
        }
    }
}
