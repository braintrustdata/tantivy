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

use std::io;
use std::ops::Range;
#[cfg(feature = "mmap")]
use std::sync::Arc;

#[cfg(feature = "mmap")]
use common::OwnedBytes;
#[cfg(feature = "mmap")]
use rustc_hash::FxHashMap;

#[cfg(feature = "mmap")]
use super::doc_layout::Leaf;
use super::doc_layout::{cell_width, leaf_kind, DELTA8, MAX_DEPTH, RAW16, VAR};
use super::{
    invalid_data, read_size, take_slice, try_read_vint, write_vint, MAX_COLUMNAR_VALUE, SMALL_DOC,
};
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

    fn push(&mut self, value: &[u8]) -> usize {
        if let Some(&id) = self.distinct.get(value) {
            self.rows.push(id);
            return 1;
        }
        let id = self.values.len() as u32;
        self.values
            .push((self.arena.len() as u32, value.len() as u32));
        self.arena.extend_from_slice(value);
        self.distinct.insert(value.into(), id);
        self.rows.push(id);
        value.len() + 2
    }
}

#[cfg(feature = "mmap")]
fn put_cell(out: &mut Vec<u8>, kind: u8, value: &[u8]) {
    if kind == VAR {
        write_vint(out, value.len() as u64);
    }
    out.extend_from_slice(value);
}

/// Cached for one input page. Each length counts the skeleton bytes before the next cell,
/// including its type code. The whole skeleton is smaller than `SMALL_DOC`.
#[cfg(feature = "mmap")]
pub(super) struct MergeShape {
    skeleton: OwnedBytes,
    literal_lengths: Vec<u16>,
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
            self.bytes += column.push(value);
        }
        self.doc_skeletons.push(id);
        self.bytes += 1;
        true
    }

    pub fn add_from_shape(&mut self, doc: &[u8], shape: &MergeShape) -> io::Result<bool> {
        let Some(&id) = self.skeleton_ids.get(shape.skeleton.as_slice()) else {
            return Ok(false);
        };
        let mut pos = 0;
        let columns = &self.skeleton_columns[id as usize];
        debug_assert_eq!(columns.len(), shape.literal_lengths.len());
        for (&column, &len) in columns.iter().zip(&shape.literal_lengths) {
            let column = &mut self.columns[column as usize];
            pos += usize::from(len);
            let cell = take_cell(doc, &mut pos, column.kind)?;
            self.bytes += column.push(cell);
        }
        self.doc_skeletons.push(id);
        self.bytes += 1;
        Ok(true)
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

struct ColumnPayload {
    mode: u8,
    kind: u8,
    range: Range<usize>,
}

impl ColumnPayload {
    fn bytes<'a>(&self, page: &'a [u8]) -> io::Result<&'a [u8]> {
        page.get(self.range.clone()).ok_or_else(bad_page)
    }
}

fn bad_page() -> io::Error {
    invalid_data("invalid trace_dedup columnar page")
}

/// Decodes the documents of a page in order. Each column keeps a position, so producing the
/// next document costs only that document. Reaching a later document walks the values in
/// between without copying them.
#[derive(Default)]
pub(super) struct PageCursor {
    next_row: usize,
    columns: Vec<ColumnPayload>,
    skipped: Vec<usize>,
    /// Per column: rows consumed, or the byte position for a plain variable-width column, and
    /// the running value of a delta column.
    state: Vec<(usize, u64)>,
    /// Per dictionary column of variable-width values: where each value starts.
    dictionary_offsets: Vec<Vec<usize>>,
    skeleton_columns: Vec<usize>,
    skeletons: Vec<Skeleton>,
    #[cfg(feature = "mmap")]
    merge_shapes: Vec<Option<Arc<MergeShape>>>,
    doc_skeletons: Vec<usize>,
}

impl PageCursor {
    pub fn load(&mut self, page: &[u8]) -> io::Result<()> {
        let mut pos = 0;
        let docs = read_size(page, &mut pos)?;
        let skeletons = read_size(page, &mut pos)?;
        let columns = read_size(page, &mut pos)?;
        if docs == 0 || skeletons == 0 || skeletons > docs {
            return Err(bad_page());
        }
        self.columns.clear();
        let mut payload = 0usize;
        for _ in 0..columns {
            let type_byte = take_slice(page, &mut pos, 1)?[0];
            let (mode, kind) = (type_byte & 15, type_byte >> 4);
            let len = read_size(page, &mut pos)?;
            let end = payload.checked_add(len).filter(|&end| end <= page.len());
            let end = end
                .filter(|_| mode <= DICT16 && kind <= RAW16 && len != 0)
                .ok_or_else(bad_page)?;
            self.columns.push(ColumnPayload {
                mode,
                kind,
                range: payload..end,
            });
            payload = end;
        }
        self.skeleton_columns.clear();
        self.skeletons.clear();
        #[cfg(feature = "mmap")]
        self.merge_shapes.clear();
        for _ in 0..skeletons {
            let len = read_size(page, &mut pos)?;
            if len >= SMALL_DOC {
                return Err(bad_page());
            }
            let start = pos;
            take_slice(page, &mut pos, len)?;
            let count = read_size(page, &mut pos)?;
            let first_column = self.skeleton_columns.len();
            for _ in 0..count {
                let column = read_size(page, &mut pos)?;
                if column >= columns {
                    return Err(bad_page());
                }
                self.skeleton_columns.push(column);
            }
            self.skeletons.push(Skeleton {
                start,
                len,
                first_column,
                columns: count,
            });
        }
        self.doc_skeletons.clear();
        for _ in 0..docs {
            let skeleton = read_size(page, &mut pos)?;
            if skeleton >= skeletons {
                return Err(bad_page());
            }
            self.doc_skeletons.push(skeleton);
        }
        if payload != page.len() - pos {
            return Err(bad_page());
        }
        for column in &mut self.columns {
            column.range.start += pos;
            column.range.end += pos;
        }
        self.state.clear();
        self.state.resize(columns, (0, 0));
        self.dictionary_offsets.iter_mut().for_each(Vec::clear);
        self.dictionary_offsets.resize_with(columns, Vec::new);
        self.next_row = 0;
        Ok(())
    }

    pub fn rows(&self) -> usize {
        self.doc_skeletons.len()
    }

    pub fn next_row(&self) -> usize {
        self.next_row
    }

    /// Moves forward to document `row` of `page`, which must be the page last passed to `load`.
    pub fn skip_to(&mut self, page: &[u8], row: usize) -> io::Result<()> {
        if row >= self.rows() || row < self.next_row {
            return Err(bad_page());
        }
        if row == self.next_row {
            return Ok(());
        }
        self.skipped.clear();
        self.skipped.resize(self.skeletons.len(), 0);
        for &skeleton in &self.doc_skeletons[self.next_row..row] {
            self.skipped[skeleton] += 1;
        }
        for (skeleton, &rows) in self.skeletons.iter().zip(&self.skipped) {
            if rows == 0 {
                continue;
            }
            for &column in &self.skeleton_columns
                [skeleton.first_column..skeleton.first_column + skeleton.columns]
            {
                let payload = &self.columns[column];
                let state = &mut self.state[column];
                match (payload.mode, payload.kind) {
                    (CONST, _) => {}
                    (PLAIN, VAR) => {
                        let bytes = payload.bytes(page)?;
                        for _ in 0..rows {
                            take_cell(bytes, &mut state.0, VAR)?;
                        }
                    }
                    (PLAIN, DELTA8) => {
                        let bytes = payload.bytes(page)?;
                        let end = state
                            .0
                            .checked_add(rows)
                            .filter(|&end| end <= bytes.len() / 8)
                            .ok_or_else(bad_page)?;
                        for delta in bytes[8 * state.0..8 * end].chunks_exact(8) {
                            state.1 = state
                                .1
                                .wrapping_add(u64::from_le_bytes(delta.try_into().unwrap()));
                        }
                        state.0 = end;
                    }
                    _ => state.0 = state.0.checked_add(rows).ok_or_else(bad_page)?,
                }
            }
        }
        self.next_row = row;
        Ok(())
    }

    #[cfg(feature = "mmap")]
    pub(super) fn emit_merge_row(
        &mut self,
        page: &OwnedBytes,
        out: &mut Vec<u8>,
    ) -> io::Result<Arc<MergeShape>> {
        let &id = self.doc_skeletons.get(self.next_row).ok_or_else(bad_page)?;
        if self.merge_shapes.is_empty() {
            self.merge_shapes.resize(self.skeletons.len(), None);
        }
        if let Some(shape) = self.merge_shapes[id].clone() {
            self.emit_row(page, out, Some(&shape.literal_lengths), &mut |_| {})?;
            return Ok(shape);
        }
        let skeleton = &self.skeletons[id];
        let mut literal_lengths = Vec::with_capacity(skeleton.columns);
        let mut start = 0;
        let skeleton = page.slice(skeleton.start..skeleton.start + skeleton.len);
        self.emit_row(page, out, None, &mut |end| {
            literal_lengths.push((end - start) as u16);
            start = end;
        })?;
        let shape = Arc::new(MergeShape {
            skeleton,
            literal_lengths,
        });
        self.merge_shapes[id] = Some(shape.clone());
        Ok(shape)
    }

    /// Appends the next document of `page`, which must be the page last passed to `load`.
    pub fn emit_next(&mut self, page: &[u8], out: &mut Vec<u8>) -> io::Result<()> {
        self.emit_row(page, out, None, &mut |_| {})
    }

    fn emit_row(
        &mut self,
        page: &[u8],
        out: &mut Vec<u8>,
        literal_lengths: Option<&[u16]>,
        on_leaf: &mut impl FnMut(usize),
    ) -> io::Result<()> {
        let &id = self.doc_skeletons.get(self.next_row).ok_or_else(bad_page)?;
        let skeleton = &self.skeletons[id];
        let ids =
            &self.skeleton_columns[skeleton.first_column..skeleton.first_column + skeleton.columns];
        let skeleton = page
            .get(skeleton.start..skeleton.start + skeleton.len)
            .ok_or_else(bad_page)?;
        let mut row = Row {
            page,
            columns: &self.columns,
            state: &mut self.state,
            dictionary_offsets: &mut self.dictionary_offsets,
            ids,
            output_start: out.len(),
        };
        let mut pos = 0;
        if let Some(lengths) = literal_lengths {
            for &len in lengths {
                let end = pos + usize::from(len);
                out.extend_from_slice(&skeleton[pos..end]);
                row.leaf(skeleton[end - 1], out)?;
                if out.len() - row.output_start >= SMALL_DOC {
                    return Err(bad_page());
                }
                pos = end;
            }
            out.extend_from_slice(&skeleton[pos..]);
        } else {
            let fields = copy_vint(skeleton, &mut pos, out)?;
            for _ in 0..fields {
                out.extend_from_slice(take_slice(skeleton, &mut pos, 4)?);
                row.value(skeleton, &mut pos, 0, out, on_leaf)?;
            }
            if pos != skeleton.len() {
                return Err(bad_page());
            }
        }
        if !row.ids.is_empty() || out.len() - row.output_start >= SMALL_DOC {
            return Err(bad_page());
        }
        self.next_row += 1;
        Ok(())
    }
}

fn copy_vint(src: &[u8], pos: &mut usize, out: &mut Vec<u8>) -> io::Result<u64> {
    let start = *pos;
    let value = try_read_vint(src, pos)?;
    out.extend_from_slice(&src[start..*pos]);
    Ok(value)
}

fn take_cell<'a>(bytes: &'a [u8], pos: &mut usize, kind: u8) -> io::Result<&'a [u8]> {
    let len = if kind == VAR {
        let len = read_size(bytes, pos)?;
        if len > MAX_COLUMNAR_VALUE as usize {
            return Err(bad_page());
        }
        len
    } else {
        cell_width(kind)
    };
    take_slice(bytes, pos, len)
}

struct Row<'a> {
    page: &'a [u8],
    columns: &'a [ColumnPayload],
    state: &'a mut [(usize, u64)],
    dictionary_offsets: &'a mut [Vec<usize>],
    ids: &'a [usize],
    output_start: usize,
}

impl Row<'_> {
    fn leaf(&mut self, code: u8, out: &mut Vec<u8>) -> io::Result<()> {
        let (&column, rest) = self.ids.split_first().ok_or_else(bad_page)?;
        self.ids = rest;
        let payload = &self.columns[column];
        let kind = leaf_kind(code)
            .filter(|&kind| kind == payload.kind)
            .ok_or_else(bad_page)?;
        let bytes = payload.bytes(self.page)?;
        let state = &mut self.state[column];
        let cell = match payload.mode {
            CONST => take_cell(bytes, &mut 0, kind)?,
            DICT8 | DICT16 => {
                let width = usize::from(payload.mode == DICT16) + 1;
                let mut pos = 0;
                let values = read_size(bytes, &mut pos)?;
                let rows = read_size(bytes, &mut pos)?;
                if state.0 >= rows || values == 0 || values > 1 << (width * 8) {
                    return Err(bad_page());
                }
                let index = take_slice(
                    bytes,
                    &mut pos,
                    rows.checked_mul(width).ok_or_else(bad_page)?,
                )?;
                let at = width * state.0;
                let id = if width == 1 {
                    usize::from(index[at])
                } else {
                    usize::from(u16::from_le_bytes(index[at..at + 2].try_into().unwrap()))
                };
                if id >= values {
                    return Err(bad_page());
                }
                state.0 += 1;
                if kind == VAR {
                    let offsets = &mut self.dictionary_offsets[column];
                    if offsets.is_empty() {
                        for _ in 0..values {
                            offsets.push(pos);
                            take_cell(bytes, &mut pos, kind)?;
                        }
                    }
                    pos = offsets[id];
                } else {
                    pos += cell_width(kind) * id;
                }
                take_cell(bytes, &mut pos, kind)?
            }
            PLAIN if kind == VAR => take_cell(bytes, &mut state.0, kind)?,
            PLAIN => {
                let mut pos = state.0.checked_mul(cell_width(kind)).ok_or_else(bad_page)?;
                let cell = take_cell(bytes, &mut pos, kind)?;
                state.0 += 1;
                if kind == DELTA8 {
                    state.1 = state
                        .1
                        .wrapping_add(u64::from_le_bytes(cell.try_into().unwrap()));
                    out.extend_from_slice(&state.1.to_le_bytes());
                    return Ok(());
                }
                cell
            }
            _ => return Err(bad_page()),
        };
        if kind == VAR {
            write_vint(out, cell.len() as u64);
        }
        out.extend_from_slice(cell);
        Ok(())
    }

    fn value(
        &mut self,
        skeleton: &[u8],
        pos: &mut usize,
        depth: usize,
        out: &mut Vec<u8>,
        on_leaf: &mut impl FnMut(usize),
    ) -> io::Result<()> {
        if out.len() - self.output_start >= SMALL_DOC {
            return Err(bad_page());
        }
        let code = take_slice(skeleton, pos, 1)?[0];
        out.push(code);
        match code {
            type_codes::NULL_CODE => {}
            type_codes::ARRAY_CODE | type_codes::OBJECT_CODE => {
                if depth == MAX_DEPTH {
                    return Err(bad_page());
                }
                for index in 0..copy_vint(skeleton, pos, out)? {
                    if code == type_codes::OBJECT_CODE && index % 2 == 0 {
                        let key = take_slice(skeleton, pos, 1)?[0];
                        if key != type_codes::TEXT_CODE {
                            return Err(bad_page());
                        }
                        out.push(key);
                        let len = usize::try_from(copy_vint(skeleton, pos, out)?)
                            .map_err(|_| bad_page())?;
                        out.extend_from_slice(take_slice(skeleton, pos, len)?);
                    } else {
                        self.value(skeleton, pos, depth + 1, out, on_leaf)?;
                    }
                }
            }
            _ => {
                self.leaf(code, out)?;
                on_leaf(*pos);
            }
        }
        Ok(())
    }
}
