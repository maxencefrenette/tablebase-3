//! A four-man base plus individually selectable five-man sections.
//! Two bits per king row answer uniform rows without taking a lock.
//! Mixed rows and defender distances use independently compressed blocks.
//! Mapping the immutable file lets all match workers share its pages.
use super::{FRAME, IDS, Material, ROW, WDL_FRAME, coordinates};
use crate::{Tablebase, Wdl, distance};
use memmap2::Mmap;
use shakmaty::{Board, Color};
use std::{
    fs::File,
    io::{self, Write},
    ops::Range,
    path::Path,
    sync::Mutex,
};

pub const MAGIC: &[u8; 8] = b"TB5DTZ04";
const CACHE: usize = 16 * 1024 * 1024 / FRAME;

struct Section {
    material: Material,
    wdl: Range<usize>,
    rows: Vec<u8>,
    // Tag 1 stores a full byte plane. Tag 2 keeps only losing slots.
    losses: Option<(Range<usize>, bool)>,
}

struct Blocks {
    decoder: zstd::bulk::Decompressor<'static>,
    slots: Vec<(usize, Vec<u8>)>,
}

pub(crate) struct Archive {
    file: Mmap,
    sections: Vec<Option<Section>>,
    blocks: Mutex<Blocks>,
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid five-man archive")
}

fn word(bytes: &[u8], i: usize) -> Option<usize> {
    Some(u32::from_le_bytes(bytes.get(i..i + 4)?.try_into().ok()?) as usize)
}

pub(crate) fn load(file: &File) -> io::Result<Tablebase> {
    // SAFETY: generated files are published by atomic rename. Like Stockfish's
    // other mapped data, the underlying file must remain immutable while in use.
    let data = unsafe { Mmap::map(file)? };
    let end = 12 + word(&data, 8).ok_or_else(invalid)?;
    let mut base = distance::load(
        data.get(12..end)
            .and_then(|b| b.strip_prefix(distance::MAGIC))
            .ok_or_else(invalid)?,
    )?;
    let classes = Material::classes();
    let mut sections: Vec<Option<Section>> = (0..IDS).map(|_| None).collect();
    let mut pos = end;
    while pos < data.len() {
        let id = word(&data, pos).ok_or_else(invalid)?;
        let Some(&material) = classes.iter().find(|m| m.id() == id) else {
            return Err(invalid());
        };
        let Some(kind @ 0..=2) = word(&data, pos + 4) else {
            return Err(invalid());
        };
        let len = word(&data, pos + 8).ok_or_else(invalid)?;
        pos += 12;
        let slots = material.layout().len();
        let blocks = slots.div_ceil(FRAME);
        let payload = data.get(pos..pos + len).ok_or_else(invalid)?;
        if word(payload, 0) != Some(4 * (blocks + 1)) {
            return Err(invalid());
        }
        // A damaged directory must not redirect probes into other frames.
        let mut prev = 4 * (blocks + 1);
        for i in 1..=blocks {
            let next = word(payload, 4 * i).ok_or_else(invalid)?;
            if next <= prev || next > len {
                return Err(invalid());
            }
            prev = next;
        }
        let range = pos..pos + len;
        if kind != 0 {
            if prev != len {
                return Err(invalid());
            }
            let section = sections[id].as_mut().ok_or_else(invalid)?;
            if section.losses.replace((range, kind == 2)).is_some() {
                return Err(invalid());
            }
        } else if sections[id].is_some() {
            return Err(invalid());
        } else {
            let n = slots / (4 * ROW) / 4;
            let rows = zstd::bulk::decompress(&payload[prev..], n)?;
            if rows.len() != n {
                return Err(invalid());
            }
            sections[id] = Some(Section {
                rows,
                material,
                wdl: range,
                losses: None,
            });
        }
        pos += len;
    }
    if pos == end {
        return Err(invalid());
    }
    base.archive = Some(Archive {
        file: data,
        sections,
        blocks: Mutex::new(Blocks {
            decoder: zstd::bulk::Decompressor::new()?,
            slots: (0..CACHE).map(|_| (usize::MAX, Vec::new())).collect(),
        }),
    });
    Ok(base)
}

#[derive(Debug, PartialEq)]
enum Row {
    Uniform(u8),
    Mixed(usize),
}

// Count two-bit codes before a slot. A set high bit means a loss (10)
// or a mixed row (11). Each row and row index is a whole number of words.
fn rank(codes: &[u8], end: usize, code: u8) -> usize {
    let matches = |x: u64| {
        let low = if code == 3 { x } else { !x };
        (low & (x >> 1) & 0x5555_5555_5555_5555).count_ones()
    };
    let (prefix, tail) = codes.split_at(end / 32 * 8);
    let mut count: u32 = prefix
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&b| matches(u64::from_le_bytes(b)))
        .sum();
    if !end.is_multiple_of(32) {
        let mask = (1u64 << (2 * (end % 32))) - 1;
        count += matches(u64::from_le_bytes(tail[..8].try_into().unwrap()) & mask);
    }
    count as usize
}

fn row(rows: &[u8], byte: usize) -> Row {
    let index = byte / ROW;
    let code = (rows[index / 4] >> (2 * (index % 4))) & 3;
    if code != 3 {
        return Row::Uniform(code);
    }
    let base = byte / WDL_FRAME * WDL_FRAME;
    let start = base / (4 * ROW);
    let mixed = rank(&rows[start..], index % (WDL_FRAME / ROW), 3);
    Row::Mixed(base + mixed * ROW + byte % ROW)
}

// Position in the matching DTZ frame. Whole losing rows precede the
// individual losses in the mixed WDL stream. Both ranks are frame-local.
fn loss_rank<'a>(rows: &[u8], i: usize, mixed: impl FnOnce() -> Option<&'a [u8]>) -> Option<usize> {
    let width = 4 * ROW;
    match row(rows, i / 4) {
        Row::Uniform(2) => Some(rank(rows, i / width, 2) * width + i % width),
        Row::Uniform(_) => None,
        Row::Mixed(byte) => {
            let data = mixed()?;
            if (data.get(byte)? >> (2 * (i % 4))) & 3 != 2 {
                return None;
            }
            Some(rank(rows, rows.len() * 4, 2) * width + rank(data, 4 * byte + i % 4, 2))
        }
    }
}

impl Archive {
    pub(crate) fn save(&self, path: &Path) -> io::Result<()> {
        let mut output = File::create_new(path)?;
        output.set_len(self.file.len() as u64)?;
        output.write_all(&self.file)
    }

    pub(crate) fn classes(&self) -> impl Iterator<Item = Material> + '_ {
        self.sections.iter().flatten().map(|s| s.material)
    }

    pub(crate) fn visit(&self, mut visit: impl FnMut(&str, &[u8], Option<&[u8]>)) {
        for s in self.sections.iter().flatten() {
            visit(
                &s.material.name(),
                &self.file[s.wdl.clone()],
                s.losses.clone().map(|(r, _)| &self.file[r]),
            );
        }
    }

    fn locate(&self, board: &Board, turn: Color) -> Option<(&Section, usize)> {
        let (mat, p, kings, side) = coordinates(board, turn);
        let section = self.sections.get(mat.id())?.as_ref()?;
        Some((section, mat.layout().index(p, kings, side)))
    }

    pub(crate) fn wdl(&self, board: &Board, turn: Color) -> Option<Wdl> {
        let (s, i) = self.locate(board, turn)?;
        let code = match row(&s.rows, i / 4) {
            Row::Uniform(value) => value,
            Row::Mixed(offset) => {
                let mut cache = self.blocks.lock().unwrap();
                let data = self.frame(&mut cache, &s.wdl, offset / WDL_FRAME, WDL_FRAME)?;
                (data.get(offset % WDL_FRAME)? >> (2 * (i % 4))) & 3
            }
        };
        match code {
            0 => Some(Wdl::Draw),
            1 => Some(Wdl::Win),
            2 => Some(Wdl::Loss),
            _ => None,
        }
    }

    pub(crate) fn has_dtz(&self, board: &Board, turn: Color) -> bool {
        self.locate(board, turn)
            .is_some_and(|(s, _)| s.losses.is_some())
    }

    pub(crate) fn loss_plies(&self, board: &Board, turn: Color) -> Option<u8> {
        let (s, i) = self.locate(board, turn)?;
        let (range, packed) = s.losses.as_ref()?;
        let block = i / FRAME;
        let mut cache = self.blocks.lock().unwrap();
        let mut offset = i % FRAME;
        if *packed {
            let size = WDL_FRAME / (4 * ROW);
            let start = block * size;
            let rows = &s.rows[start..(start + size).min(s.rows.len())];
            offset = loss_rank(rows, offset, || {
                self.frame(&mut cache, &s.wdl, block, WDL_FRAME)
            })?;
        }
        let data = self.frame(&mut cache, range, block, FRAME)?;
        if !packed && data.len() != FRAME {
            return None;
        }
        data.get(offset).copied().filter(|&d| d <= 100)
    }

    fn frame<'a>(
        &self,
        cache: &'a mut Blocks,
        range: &Range<usize>,
        block: usize,
        width: usize,
    ) -> Option<&'a [u8]> {
        let bytes = &self.file[range.clone()];
        let start = word(bytes, 4 * block)?;
        let tag = range.start + start;
        let slot = tag.wrapping_mul(0x9E3779B1) >> (32 - CACHE.ilog2()) & (CACHE - 1);
        let Blocks { decoder, slots } = cache;
        let (last, buf) = &mut slots[slot];
        if *last != tag {
            let end = word(bytes, 4 * block + 4)?;
            *last = usize::MAX;
            buf.clear();
            buf.reserve_exact(width);
            let decoded = decoder
                .decompress_to_buffer(bytes.get(start..end)?, &mut *buf)
                .ok()?;
            if decoded > width || (width == WDL_FRAME && !decoded.is_multiple_of(ROW)) {
                return None;
            }
            *last = tag;
        }
        Some(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_loss_ranks_match_both_streams() {
        // Include a partial final frame, all offsets within a word and
        // boundaries between a whole loss row and a mixed one.
        for n in [32, 96, WDL_FRAME / ROW] {
            let mut rows = vec![0; n / 4];
            let mut mixed = Vec::new();
            let mut complete = Vec::new();
            let mut partial = Vec::new();
            for i in 0..n {
                let code = (i * 5 / 3 % 4) as u8;
                rows[i / 4] |= code << (2 * (i % 4));
                if code == 2 {
                    complete.extend(i * 64..(i + 1) * 64);
                } else if code == 3 {
                    let mut row = [0; ROW];
                    for j in 0..64 {
                        let wdl = ((i + 2 * j) % 3) as u8;
                        row[j / 4] |= wdl << (2 * (j % 4));
                        if wdl == 2 {
                            partial.push(i * 64 + j);
                        }
                    }
                    mixed.extend(row);
                }
            }
            let mut expected = vec![None; n * 64];
            for (j, i) in complete.into_iter().enumerate() {
                assert_eq!(loss_rank(&rows, i, || panic!("read mixed rows")), Some(j));
                expected[i] = Some(j);
            }
            let base = expected.iter().flatten().count();
            for (j, i) in partial.into_iter().enumerate() {
                expected[i] = Some(base + j);
                assert_eq!(loss_rank(&rows, i, || Some(&[])), None);
            }
            for (i, want) in expected.into_iter().enumerate() {
                assert_eq!(loss_rank(&rows, i, || Some(&mixed)), want);
            }
        }
    }

    #[test]
    fn mixed_row_ranks_restart_in_each_frame() {
        let mut rows = vec![0u8; WDL_FRAME / ROW / 4 * 3];
        for i in 0..rows.len() * 4 {
            let code = if i % 5 < 2 { 3 } else { (i % 3) as u8 };
            rows[i / 4] |= code << (2 * (i % 4));
        }
        let mut next = 0;
        for i in 0..rows.len() * 4 {
            let pos = i * ROW;
            if pos.is_multiple_of(WDL_FRAME) {
                next = pos;
            }
            for byte in [0, ROW - 1] {
                let expected = if i % 5 < 2 {
                    Row::Mixed(next + byte)
                } else {
                    Row::Uniform((i % 3) as u8)
                };
                assert_eq!(row(&rows, pos + byte), expected);
            }
            if i % 5 < 2 {
                next += ROW;
            }
        }
    }
}
