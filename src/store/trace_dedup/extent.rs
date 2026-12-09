//! Builds the extent log: finds the runs of each document that already appeared in an earlier
//! document and replaces them with references.
//!
//! Matches are found against earlier documents and then translated, through that document's
//! own extents, into log offsets. Matching against whole documents rather than the
//! deduplicated log lets one match run across content that sits in separate places in the
//! log, and the translation keeps every extent pointing straight at log bytes.
//!
//! Earlier documents are read back from the log through their extents, so the writer keeps
//! the log and never the documents.

use std::collections::hash_map::Entry;
use std::io;
use std::ops::RangeInclusive;
use std::path::Path;
use std::sync::Arc;

use rustc_hash::FxHashMap;

use super::spill::MappedLog;
use super::{gear_table, hash64, MIN_MATCH, MIN_PAGE_USE, PAGE_SIZE};

/// Upper bound on pages referenced from earlier documents.
const MAX_FOREIGN_PAGES: usize = 32;

/// Bytes hashed to decide whether a position is an anchor, and fingerprinted to look it up.
const WINDOW: usize = 32;

/// Longest run of unmatched bytes held back before it is written out.
const MAX_PENDING_LITERAL: usize = 8192;

/// One anchor is kept per `2^bits` bytes of stored content on average. A repeat is only stored
/// as a reference when it is at least [`MIN_MATCH`] bytes long, so denser anchors find little
/// more, and each one costs a lookup that misses the cache once the index is large.
const SAMPLE_BITS: RangeInclusive<u32> = 7..=10;

/// Maximum anchor entries, including during a single document.
const MAX_ANCHORS: usize = if cfg!(test) { 1 << 10 } else { 7 << 20 };

/// The rolling hash shifts left by one per byte, so bit `i` depends on the last `i + 1` bytes.
/// Testing bits just below the window keeps an anchor a function of exactly the window.
fn anchor_mask(sample_bits: u32) -> u64 {
    ((1u64 << sample_bits) - 1) << (WINDOW as u32 - sample_bits)
}

fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    let len = a.len().min(b.len());
    let mut at = 0usize;
    while at + 8 <= len {
        let differing = u64::from_le_bytes(a[at..at + 8].try_into().unwrap())
            ^ u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
        if differing != 0 {
            return at + (differing.trailing_zeros() / 8) as usize;
        }
        at += 8;
    }
    while at < len && a[at] == b[at] {
        at += 1;
    }
    at
}

fn common_suffix(a: &[u8], b: &[u8]) -> usize {
    let len = a.len().min(b.len());
    let (a, b) = (&a[a.len() - len..], &b[b.len() - len..]);
    let mut matched = 0usize;
    while matched + 8 <= len {
        let end = len - matched;
        let differing = u64::from_le_bytes(a[end - 8..end].try_into().unwrap())
            ^ u64::from_le_bytes(b[end - 8..end].try_into().unwrap());
        if differing != 0 {
            return matched + (differing.leading_zeros() / 8) as usize;
        }
        matched += 8;
    }
    while matched < len && a[len - 1 - matched] == b[len - 1 - matched] {
        matched += 1;
    }
    matched
}

#[derive(Default)]
pub(super) struct Recipes {
    /// By document, in the order they were added: first extent and extent count.
    docs: Vec<(u64, u32)>,
    extents: Vec<(u64, u32)>,
}

impl Recipes {
    fn begin(&mut self) {
        self.docs.push((self.extents.len() as u64, 0));
    }

    /// Appends an extent to the document most recently begun. Returns whether a new extent
    /// was created rather than the previous one extended.
    fn push(&mut self, offset: u64, len: usize) -> bool {
        if len == 0 {
            return false;
        }
        let count = &mut self.docs.last_mut().unwrap().1;
        if *count > 0 {
            let last = self.extents.last_mut().unwrap();
            if last.0 + u64::from(last.1) == offset
                && u64::from(last.1) + (len as u64) < u64::from(u32::MAX)
            {
                last.1 += len as u32;
                return false;
            }
        }
        self.extents.push((offset, len as u32));
        *count += 1;
        true
    }

    pub fn len(&self) -> usize {
        self.docs.len()
    }

    pub fn of(&self, doc: usize) -> &[(u64, u32)] {
        let (first, count) = self.docs[doc];
        &self.extents[first as usize..first as usize + count as usize]
    }
}

enum Item {
    Literal {
        at: usize,
        len: usize,
    },
    Match {
        at: usize,
        source: usize,
        from: u64,
        len: usize,
    },
}

const MAX_RESTORED_ENTRIES: usize = 1 << 20;

/// Content that was stored again: fingerprint -> (log offset, length, times stored).
pub(super) type RestoredPieces = FxHashMap<u64, (u64, u32, u32)>;

pub(super) struct ExtentWriter {
    log: MappedLog,
    /// Where each document starts in the concatenation of every document added, plus the
    /// total length.
    doc_starts: Vec<u64>,
    /// Anchor fingerprint -> `position << 2 | strength`. The position is where the anchor's
    /// window starts in the concatenation of every document, and the strength is how far
    /// above the lowest of [`SAMPLE_BITS`] the anchor is still sampled.
    anchors: FxHashMap<u64, u64>,
    oldest_anchor_pos: u64,
    gear: [u64; 256],
    sample_bits: u32,
    recipes: Recipes,
    /// For each extent, where it starts inside its document.
    starts: Vec<u64>,
    items: Vec<Item>,
    pieces: Vec<(usize, u64, usize)>,
    page_use: FxHashMap<u64, usize>,
    restored: RestoredPieces,
    restored_saturated: bool,
}

impl ExtentWriter {
    pub fn new(dir: Option<Arc<Path>>) -> Self {
        ExtentWriter {
            log: MappedLog::new(dir),
            doc_starts: vec![0],
            anchors: FxHashMap::default(),
            oldest_anchor_pos: 0,
            gear: gear_table(),
            sample_bits: *SAMPLE_BITS.start(),
            recipes: Recipes::default(),
            starts: Vec::new(),
            items: Vec::new(),
            pieces: Vec::new(),
            page_use: FxHashMap::default(),
            restored: FxHashMap::default(),
            restored_saturated: false,
        }
    }

    /// Appends an extent to the document being added, where `at` is its offset in that
    /// document.
    fn push(&mut self, at: usize, offset: u64, len: usize) {
        if self.recipes.push(offset, len) {
            self.starts.push(at as u64);
        }
    }

    fn append(&mut self, at: usize, bytes: &[u8]) -> io::Result<()> {
        let offset = self.log.len();
        self.log.write(bytes)?;
        self.push(at, offset, bytes.len());
        Ok(())
    }

    /// Makes `bytes`, which start at `position` in the concatenation of every document,
    /// findable by later documents. A later copy of the same window replaces the earlier one,
    /// so matches lead to the most recently written copy.
    fn index_anchors(&mut self, position: u64, bytes: &[u8]) {
        let mut mask = anchor_mask(self.sample_bits);
        let mut hash = 0u64;
        for (i, &byte) in bytes.iter().enumerate() {
            hash = hash
                .wrapping_shl(1)
                .wrapping_add(self.gear[usize::from(byte)]);
            if i + 1 >= WINDOW && hash & mask == 0 {
                let start = i + 1 - WINDOW;
                let position = position + start as u64;
                if position < self.oldest_anchor_pos {
                    continue;
                }
                let fingerprint = hash64(&bytes[start..=i]);
                if self.anchors.len() == MAX_ANCHORS && !self.anchors.contains_key(&fingerprint) {
                    while self.anchors.len() == MAX_ANCHORS && self.sample_bits < *SAMPLE_BITS.end()
                    {
                        self.resample(self.sample_bits + 1);
                    }
                    mask = anchor_mask(self.sample_bits);
                    if hash & mask != 0 {
                        continue;
                    }
                    if self.anchors.len() == MAX_ANCHORS {
                        self.evict_old_anchors(position);
                    }
                    if position < self.oldest_anchor_pos {
                        continue;
                    }
                }
                let strength = SAMPLE_BITS
                    .skip(1)
                    .take_while(|&bits| hash & anchor_mask(bits) == 0)
                    .count() as u64;
                self.anchors.insert(fingerprint, position << 2 | strength);
            }
        }
    }

    /// Keeps the anchors that are still sampled at one per `2^sample_bits` bytes.
    fn resample(&mut self, sample_bits: u32) {
        self.sample_bits = sample_bits;
        let strength = u64::from(sample_bits - SAMPLE_BITS.start());
        self.anchors.retain(|_, anchor| *anchor & 3 >= strength);
    }

    /// Evicts an age range large enough to free at least half the table. Counting by
    /// position keeps the eviction batched even when anchor density is highly skewed.
    fn evict_old_anchors(&mut self, position: u64) {
        const BUCKETS: usize = 64;
        let newest = self
            .anchors
            .values()
            .map(|&anchor| anchor >> 2)
            .max()
            .unwrap_or(position);
        let width = (newest - self.oldest_anchor_pos) / BUCKETS as u64 + 1;
        let mut buckets = [0usize; BUCKETS];
        for &anchor in self.anchors.values() {
            let bucket = ((anchor >> 2) - self.oldest_anchor_pos) / width;
            buckets[bucket as usize] += 1;
        }
        let mut dropped = 0;
        for (bucket, count) in buckets.into_iter().enumerate() {
            dropped += count;
            if dropped >= MAX_ANCHORS / 2 {
                self.oldest_anchor_pos += (bucket as u64 + 1) * width;
                break;
            }
        }
        self.anchors
            .retain(|_, anchor| *anchor >> 2 >= self.oldest_anchor_pos);
    }

    /// The extents of an earlier document, `source`, and the index of the first one.
    fn extents_of(&self, source: usize) -> (usize, &[u64]) {
        let (first, count) = self.recipes.docs[source];
        let first = first as usize;
        (first, &self.starts[first..first + count as usize])
    }

    /// How many leading bytes of `other` equal the bytes of `source` from offset `from` on.
    fn common_forward(&self, source: usize, from: u64, other: &[u8]) -> usize {
        let (first, starts) = self.extents_of(source);
        let mut extent = starts.partition_point(|&start| start <= from) - 1;
        let mut skip = from - starts[extent];
        let mut matched = 0usize;
        while matched < other.len() && extent < starts.len() {
            let (offset, len) = self.recipes.extents[first + extent];
            let mut offset = offset + skip;
            let mut left = ((u64::from(len) - skip) as usize).min(other.len() - matched);
            while left > 0 {
                let bytes = self.log.slice(offset, left);
                let common = common_prefix(bytes, &other[matched..]);
                matched += common;
                if common < bytes.len() {
                    return matched;
                }
                offset += bytes.len() as u64;
                left -= bytes.len();
            }
            skip = 0;
            extent += 1;
        }
        matched
    }

    /// How many trailing bytes of `other` equal the bytes of `source` that end at offset
    /// `end`.
    fn common_backward(&self, source: usize, end: u64, other: &[u8]) -> usize {
        if end == 0 {
            return 0;
        }
        let (first, starts) = self.extents_of(source);
        let mut extent = starts.partition_point(|&start| start < end) - 1;
        let mut take = end - starts[extent];
        let mut matched = 0usize;
        loop {
            let mut stop = self.recipes.extents[first + extent].0 + take;
            let mut left = (take as usize).min(other.len() - matched);
            while left > 0 {
                let bytes = self.log.slice_before(stop, left);
                let common = common_suffix(bytes, &other[..other.len() - matched]);
                matched += common;
                if common < bytes.len() {
                    return matched;
                }
                stop -= bytes.len() as u64;
                left -= bytes.len();
            }
            if matched == other.len() || extent == 0 {
                return matched;
            }
            extent -= 1;
            take = u64::from(self.recipes.extents[first + extent].1);
        }
    }

    /// Records content that is being stored again, cut into content-defined pieces so the
    /// same content yields the same pieces wherever it starts.
    fn note_restored(&mut self, log_offset: u64, bytes: &[u8]) {
        const MIN: usize = 64;
        const MAX: usize = 2048;
        const MASK: u64 = 255;
        let mut at = 0usize;
        while at < bytes.len() {
            let limit = (bytes.len() - at).min(MAX);
            let mut len = limit;
            let mut hash = 0u64;
            for (i, &byte) in bytes[at..at + limit].iter().enumerate().skip(MIN) {
                hash = hash
                    .wrapping_shl(1)
                    .wrapping_add(self.gear[usize::from(byte)]);
                if hash & MASK == 0 {
                    len = i + 1;
                    break;
                }
            }
            if self.restored.len() == MAX_RESTORED_ENTRIES && !self.restored_saturated {
                self.restored.retain(|_, (_, _, count)| *count > 1);
                if self.restored.len() > MAX_RESTORED_ENTRIES / 2 {
                    self.restored_saturated = true;
                }
            }
            let can_insert = !self.restored_saturated;
            match self.restored.entry(hash64(&bytes[at..at + len])) {
                Entry::Occupied(mut entry) => {
                    let count = &mut entry.get_mut().2;
                    *count = count.saturating_add(1);
                }
                Entry::Vacant(entry) if can_insert => {
                    entry.insert((log_offset + at as u64, len as u32, 1));
                }
                Entry::Vacant(_) => {}
            }
            at += len;
        }
    }

    /// Calls `f(document offset, log offset, length)` for each log piece that makes up
    /// `source[from..from + len]`, where the destination starts at document offset `at`.
    fn translate(
        &self,
        at: usize,
        source: usize,
        from: u64,
        len: usize,
        mut f: impl FnMut(usize, u64, usize),
    ) {
        let (first, count) = self.recipes.docs[source];
        let (first, count) = (first as usize, count as usize);
        let mut extent =
            first + self.starts[first..first + count].partition_point(|&s| s <= from) - 1;
        let (mut from, mut left, mut at) = (from, len, at);
        while left > 0 {
            let (offset, extent_len) = self.recipes.extents[extent];
            let skip = from - self.starts[extent];
            let take = left.min((u64::from(extent_len) - skip) as usize);
            f(at, offset + skip, take);
            from += take as u64;
            at += take;
            left -= take;
            extent += 1;
        }
    }

    /// Finds the runs of `doc`, the document being added, that repeat earlier bytes of the
    /// segment.
    fn find_matches(&mut self, doc: &[u8]) {
        let id = self.recipes.len() - 1;
        let base = self.doc_starts[id];
        let mut mask = anchor_mask(self.sample_bits);
        let n = doc.len();
        self.items.clear();
        // Everything before `cursor` has been turned into an item.
        let mut cursor = 0usize;
        let mut since_reset = 0usize;
        let mut hash = 0u64;
        let mut i = 0usize;
        while i < n {
            hash = hash
                .wrapping_shl(1)
                .wrapping_add(self.gear[usize::from(doc[i])]);
            since_reset += 1;
            if since_reset < WINDOW || hash & mask != 0 {
                i += 1;
                continue;
            }
            let window = i + 1 - WINDOW;
            if let Some(anchor) = self.anchors.get(&hash64(&doc[window..=i])).copied() {
                let position = anchor >> 2;
                let source = self.doc_starts.partition_point(|&start| start <= position) - 1;
                let at = position - self.doc_starts[source];
                // This document may only repeat what it has already emitted.
                let forward = if source == id {
                    common_prefix(&doc[at as usize..cursor], &doc[window..])
                } else {
                    self.common_forward(source, at, &doc[window..])
                };
                if forward >= WINDOW {
                    let back = if source == id {
                        common_suffix(&doc[..at as usize], &doc[cursor..window])
                    } else {
                        self.common_backward(source, at, &doc[cursor..window])
                    };
                    let len = back + forward;
                    if len >= MIN_MATCH {
                        let start = window - back;
                        if start > cursor {
                            self.index_anchors(base + cursor as u64, &doc[cursor..start]);
                            mask = anchor_mask(self.sample_bits);
                            self.items.push(Item::Literal {
                                at: cursor,
                                len: start - cursor,
                            });
                        }
                        self.items.push(Item::Match {
                            at: start,
                            source,
                            from: at - back as u64,
                            len,
                        });
                        cursor = start + len;
                        i = cursor;
                        since_reset = 0;
                        hash = 0;
                        continue;
                    }
                }
            }
            if window - cursor >= MAX_PENDING_LITERAL {
                self.index_anchors(base + cursor as u64, &doc[cursor..window]);
                mask = anchor_mask(self.sample_bits);
                self.items.push(Item::Literal {
                    at: cursor,
                    len: window - cursor,
                });
                cursor = window;
            }
            i += 1;
        }
        if cursor < n {
            self.index_anchors(base + cursor as u64, &doc[cursor..]);
            self.items.push(Item::Literal {
                at: cursor,
                len: n - cursor,
            });
        }
    }

    /// Adds a document. Documents must be added in the order they are laid out.
    pub fn add(&mut self, doc: &[u8]) -> io::Result<()> {
        let id = self.recipes.len();
        let base = self.doc_starts[id];
        self.doc_starts.push(base + doc.len() as u64);
        self.recipes.begin();
        self.find_matches(doc);

        // How many bytes of each log page this document would reference.
        let page = PAGE_SIZE as u64;
        let items = std::mem::take(&mut self.items);
        let mut page_use = std::mem::take(&mut self.page_use);
        page_use.clear();
        for item in &items {
            if let Item::Match {
                at,
                source,
                from,
                len,
            } = *item
            {
                if source != id {
                    self.translate(at, source, from, len, |_, offset, take| {
                        let mut offset = offset;
                        let mut left = take as u64;
                        while left > 0 {
                            let in_page = left.min(page - offset % page);
                            *page_use.entry(offset / page).or_insert(0) += in_page as usize;
                            offset += in_page;
                            left -= in_page;
                        }
                    });
                }
            }
        }

        page_use.retain(|_, used| *used >= MIN_PAGE_USE);
        if page_use.len() > MAX_FOREIGN_PAGES {
            let mut ranked: Vec<_> = page_use.iter().map(|(&page, &used)| (page, used)).collect();
            ranked.select_nth_unstable_by_key(MAX_FOREIGN_PAGES, |&(page, used)| {
                (std::cmp::Reverse(used), page)
            });
            for &(page, _) in &ranked[MAX_FOREIGN_PAGES..] {
                page_use.remove(&page);
            }
        }

        let mut pieces = std::mem::take(&mut self.pieces);
        for item in &items {
            match *item {
                Item::Literal { at, len } => self.append(at, &doc[at..at + len])?,
                Item::Match {
                    at,
                    source,
                    from,
                    len,
                } => {
                    pieces.clear();
                    self.translate(at, source, from, len, |at, offset, take| {
                        pieces.push((at, offset, take))
                    });
                    for &(at, offset, take) in &pieces {
                        // A document's own earlier bytes are in pages it reads anyway.
                        if source == id {
                            self.push(at, offset, take);
                            continue;
                        }
                        let (mut at, mut offset, mut left) = (at, offset, take);
                        while left > 0 {
                            let in_page = left.min((page - offset % page) as usize);
                            if page_use.contains_key(&(offset / page)) {
                                self.push(at, offset, in_page);
                            } else {
                                let bytes = &doc[at..at + in_page];
                                self.index_anchors(base + at as u64, bytes);
                                self.note_restored(self.log.len(), bytes);
                                self.append(at, bytes)?;
                            }
                            at += in_page;
                            offset += in_page as u64;
                            left -= in_page;
                        }
                    }
                }
            }
        }
        self.items = items;
        self.page_use = page_use;
        self.pieces = pieces;
        Ok(())
    }

    pub fn finish(self) -> (MappedLog, Recipes, RestoredPieces) {
        (self.log, self.recipes, self.restored)
    }
}

/// Raw-content dictionary of the most often re-stored pieces, up to `budget` bytes. Later
/// copies of this content then compress to almost nothing.
pub(super) fn restored_dictionary(
    restored: &RestoredPieces,
    log: &MappedLog,
    budget: usize,
) -> Vec<u8> {
    let mut pieces: Vec<(u64, u32, u32)> = restored
        .values()
        .copied()
        .filter(|&(_, _, times)| times >= 2)
        .collect();
    pieces.sort_unstable_by_key(|&(offset, len, times)| {
        (std::cmp::Reverse(u64::from(len) * u64::from(times)), offset)
    });
    let mut total = 0usize;
    let mut chosen = Vec::new();
    for piece in pieces {
        if total + piece.1 as usize > budget {
            break;
        }
        total += piece.1 as usize;
        chosen.push(piece);
    }
    chosen.sort_unstable_by_key(|&(offset, _, _)| offset);
    let mut dictionary = Vec::with_capacity(total);
    for (offset, len, _) in chosen {
        log.copy_to(offset, len as usize, &mut dictionary);
    }
    dictionary
}

#[cfg(test)]
#[test]
fn anchor_budget_keeps_recent_content_findable() {
    use rand::{RngCore, SeedableRng};

    let mut writer = ExtentWriter::new(None);
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);
    let mut unique = vec![0; 3 * MAX_ANCHORS * (1 << SAMPLE_BITS.end())];
    rng.fill_bytes(&mut unique);
    writer.add(&unique).unwrap();
    assert_eq!(writer.sample_bits, *SAMPLE_BITS.end());
    assert!(writer.oldest_anchor_pos > 0);
    assert!(writer.anchors.len() <= MAX_ANCHORS);
    let tail = &unique[unique.len() - PAGE_SIZE..];
    let before = writer.log.len();
    writer.add(tail).unwrap();
    assert!(writer.log.len() - before <= MIN_PAGE_USE as u64);
}

#[cfg(test)]
#[test]
fn references_only_the_most_reused_foreign_pages() {
    use rand::{RngCore, SeedableRng};

    let mut writer = ExtentWriter::new(None);
    writer.sample_bits = *SAMPLE_BITS.end();
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);
    let mut page = vec![0; PAGE_SIZE];
    let mut doc = Vec::new();
    let foreign_pages = MAX_FOREIGN_PAGES + 8;
    for index in 0..foreign_pages {
        rng.fill_bytes(&mut page);
        let base = *writer.doc_starts.last().unwrap();
        writer.doc_starts.push(base + PAGE_SIZE as u64);
        writer.recipes.begin();
        writer.append(0, &page).unwrap();
        let reuse = 2 * MIN_PAGE_USE + index;
        writer.index_anchors(base, &page[..reuse]);
        doc.extend_from_slice(&page[..reuse]);
    }
    writer.add(&doc).unwrap();
    let mut pages = std::collections::BTreeSet::new();
    let mut assembled = Vec::new();
    for &(offset, len) in writer.recipes.of(foreign_pages) {
        writer.log.copy_to(offset, len as usize, &mut assembled);
        let last = offset + u64::from(len) - 1;
        pages.extend(offset as usize / PAGE_SIZE..=last as usize / PAGE_SIZE);
    }
    assert_eq!(assembled, doc);
    assert_eq!(
        pages.range(..foreign_pages).copied().collect::<Vec<_>>(),
        (foreign_pages - MAX_FOREIGN_PAGES..foreign_pages).collect::<Vec<_>>()
    );
}
