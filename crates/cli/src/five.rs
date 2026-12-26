//! Retrograde analysis for five men. A pawn arrangement is one independent
//! reversible graph. Count exits once, then generate predecessors on demand.
use shakmaty::{
    Bitboard, CastlingMode, Chess,
    Color::{Black, White},
    Position,
    Role::{Bishop, King, Knight, Pawn, Queen, Rook},
    Setup, Square, attacks,
};
use std::{
    fs::{self, File},
    io::{self, Write},
    path::Path,
    time::Instant,
};
use tablebase_probe::{
    Tablebase, Wdl,
    five::{
        FRAME, IDS, Layout, Material, PLANE, Plane, ROW, WDL_FRAME, address, offset, transform,
    },
};

// 0 draw, 1 mate, 2*n win in n, 2*n+1 loss in n. Unreachable squares
// remain available as don't-cares to the final encoder.
const ILLEGAL: u8 = 255;
const DRAW_ESCAPE: u8 = 255;

fn code_wdl(v: u8) -> Wdl {
    match v {
        0 => Wdl::Draw,
        ILLEGAL => panic!("queried illegal successor"),
        n if n & 1 == 1 => Wdl::Loss,
        _ => Wdl::Win,
    }
}

fn dependencies(m: Material) -> Vec<Material> {
    let mut out = Vec::new();
    for i in 0..m.pawns() {
        for role in [Queen, Rook, Bishop, Knight] {
            let mut p = m.0;
            p[i].role = role;
            let other = Material::new(p);
            if !out.contains(&other) {
                out.push(other)
            }
        }
    }
    out
}

fn pack_wdl(values: &[u8]) -> Vec<u8> {
    values
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| {
            let mut bits = 0;
            for (j, &v) in chunk.iter().enumerate() {
                bits |= match v {
                    0 => 0,
                    _ => 1 + (v & 1),
                } << (2 * j);
            }
            bits
        })
        .collect()
}

struct Exits<'a> {
    tb: &'a Tablebase,
    prefix: &'a [u8],
    mat: Material,
    promotions: &'a [Vec<u8>],
}

impl Exits<'_> {
    fn child(&self, pos: &Chess) -> Wdl {
        tablebase_probe::four::with_ep(pos, |child| {
            if child.board().occupied().count() < 5 {
                return self.tb.probe_wdl(child);
            }
            let (mat, i) = address(child.board(), child.turn());
            Ok(if mat == self.mat {
                code_wdl(self.prefix[i])
            } else {
                tablebase_probe::four::read(&self.promotions[mat.id()], i)
            })
        })
        .unwrap()
    }
}

// Under D4, a position fixed by a diagonal reflection has four distinct
// copies. All others have eight. A reverse edge from orbit B to orbit A
// removes |B|/4 replies out of |A|/4 times the forward degree. This also
// accounts for several different moves that reach the same canonical child.
fn weight(plane: Plane, kings: [Square; 2]) -> u8 {
    if plane.mirror != 0 && kings == kings.map(|s| transform(s, plane.mirror)) {
        1
    } else {
        2
    }
}

struct Graph<'a> {
    values: &'a mut [u8],
    pending: Vec<u8>,
    current: Vec<u32>,
    next: Vec<u32>,
}

impl Graph<'_> {
    fn seed(&mut self, i: usize, exits: &Exits, pos: &Chess, weight: u8) {
        let moves = pos.legal_moves();
        if moves.is_empty() {
            if pos.is_check() {
                self.values[i] = 1;
                self.current.push(i as u32);
            } else {
                self.values[i] = 0;
            }
            return;
        }
        let mut left = moves.len() as u8;
        let mut escape = false;
        for mv in moves {
            if !mv.is_zeroing() {
                continue;
            }
            let mut child = pos.clone();
            child.play_unchecked(mv);
            match exits.child(&child) {
                Wdl::Loss => {
                    self.values[i] = 2;
                    self.next.push(i as u32);
                    return;
                }
                Wdl::Draw => escape = true,
                Wdl::Win => left -= 1,
            }
        }
        if left == 0 {
            self.values[i] = 3;
            self.next.push(i as u32);
        } else {
            self.values[i] = 0;
            self.pending[i] = if escape { DRAW_ESCAPE } else { weight * left };
        }
    }

    #[inline]
    fn visit(&mut self, i: usize, child: u8, weight: u8) {
        let left = &mut self.pending[i];
        if *left == 0 {
            return;
        }
        if child & 1 == 0 {
            if *left == DRAW_ESCAPE {
                return;
            }
            *left = left.checked_sub(weight).unwrap();
            if *left != 0 {
                return;
            }
        } else {
            *left = 0;
        }
        self.values[i] = if child & 1 == 1 { child + 1 } else { child + 3 };
        self.next.push(i as u32);
    }

    fn solve(&mut self, mat: Material, layout: &Layout, start: usize, group: &[Plane]) {
        // The first reversible wave propagates mates. Unresolved positions
        // after 100 plies cannot force a reset or mate before the claim.
        for _ in 0..100 {
            for k in 0..self.current.len() {
                let i = self.current[k] as usize;
                let plane = group[i / PLANE];
                let child = self.values[i];
                let side = if i & 4096 == 0 { Black } else { White };
                let kings = [
                    Square::new(((i >> 6) & 63) as u32),
                    Square::new((i & 63) as u32),
                ];
                let weight = weight(plane, kings);
                let mut occ = Bitboard::from_square(kings[0]) | kings[1];
                for sq in plane.extra {
                    occ |= sq;
                }
                let king = usize::from(side == Black);
                for from in attacks::king_attacks(kings[king]) & !occ {
                    let mut prev = kings;
                    prev[king] = from;
                    let j = i / PLANE * PLANE + offset(prev, side, plane.mirror);
                    self.visit(j, child, weight);
                }
                for (j, piece) in mat.0.into_iter().enumerate() {
                    if piece.role == Pawn || piece.color != side {
                        continue;
                    }
                    for from in attacks::attacks(plane.extra[j], piece, occ) & !occ {
                        let mut prev = plane.extra;
                        prev[j] = from;
                        let p = layout.index(prev, kings, side) - start;
                        self.visit(p, child, weight);
                    }
                }
            }
            self.current.clear();
            std::mem::swap(&mut self.current, &mut self.next);
            if self.current.is_empty() {
                break;
            }
        }
    }
}

fn positions(mat: Material, plane: Plane, mut f: impl FnMut(usize, [Square; 2], Chess)) {
    let mut setup = Setup::empty();
    for (s, p) in plane.extra.into_iter().zip(mat.0) {
        setup.board.set_piece_at(s, p);
    }
    for white in Square::ALL {
        if plane.extra.contains(&white) {
            continue;
        }
        setup.board.set_piece_at(white, King.of(White));
        for black in Square::ALL {
            if plane.extra.contains(&black) || white.distance(black) <= 1 {
                continue;
            }
            let kings = [white, black];
            if plane.mirror != 0 && kings > kings.map(|s| transform(s, plane.mirror)) {
                continue;
            }
            setup.board.set_piece_at(black, King.of(Black));
            for side in [White, Black] {
                setup.turn = side;
                if let Ok(pos) = setup.clone().position(CastlingMode::Standard) {
                    f(offset(kings, side, 0), kings, pos);
                }
            }
            let _ = setup.board.remove_piece_at(black);
        }
        let _ = setup.board.remove_piece_at(white);
    }
}

fn solve(mat: Material, tb: &Tablebase, promotions: &[Vec<u8>]) -> Vec<u8> {
    let layout = mat.layout();
    let np = mat.pawns();
    let mut data = vec![ILLEGAL; layout.len()];
    let mut start = 0;
    for group in layout
        .planes
        .chunk_by(|a, b| a.extra[..np] == b.extra[..np])
    {
        let len = group.len() * PLANE;
        let (prefix, suffix) = data.split_at_mut(start);
        let exits = Exits {
            tb,
            prefix,
            mat,
            promotions,
        };
        let mut graph = Graph {
            values: &mut suffix[..len],
            pending: vec![0; len],
            current: Vec::new(),
            next: Vec::new(),
        };
        for (i, &plane) in group.iter().enumerate() {
            positions(mat, plane, |j, kings, pos| {
                debug_assert_eq!(
                    address(pos.board(), pos.turn()),
                    (mat, start + i * PLANE + j)
                );
                graph.seed(i * PLANE + j, &exits, &pos, weight(plane, kings))
            });
        }
        graph.solve(mat, layout, start, group);
        start += len;
    }
    data
}

// Check forward moves independently of the predecessor enumeration, wave
// order and symmetry weights. A finite win/loss must descend to a terminal
// or a zeroing move; at the horizon, a further reversible ply is a draw.
fn check(data: &[u8], mat: Material, tb: &Tablebase, promotions: &[Vec<u8>]) {
    let exits = Exits {
        tb,
        mat,
        prefix: data,
        promotions,
    };
    for (i, &plane) in mat.layout().planes.iter().enumerate().step_by(149) {
        let mut valid = 0;
        positions(mat, plane, |j, _, pos| {
            let slot = i * PLANE + j;
            assert_eq!(address(pos.board(), pos.turn()), (mat, slot));
            let moves = pos.legal_moves();
            let mut win = usize::MAX;
            let mut loss = 0;
            let mut draw = moves.is_empty() && !pos.is_check();
            for mv in moves {
                let mut child = pos.clone();
                child.play_unchecked(mv);
                let (wdl, d) = if mv.is_zeroing() {
                    (exits.child(&child), 1)
                } else {
                    let (m, k) = address(child.board(), child.turn());
                    assert_eq!(m, mat);
                    (code_wdl(data[k]), 1 + data[k] as usize / 2)
                };
                match wdl {
                    Wdl::Loss => win = win.min(d),
                    Wdl::Win => loss = loss.max(d),
                    Wdl::Draw => draw = true,
                }
            }
            let expected = if win <= 100 {
                2 * win
            } else if draw || loss > 100 || win != usize::MAX {
                0
            } else {
                2 * loss + 1
            };
            assert_eq!(
                data[slot] as usize,
                expected,
                "{}",
                shakmaty::fen::Fen::from_position(&pos, shakmaty::EnPassantMode::Legal)
            );
            valid += 1;
        });
        assert_eq!(
            valid,
            data[i * PLANE..][..PLANE]
                .iter()
                .filter(|&&c| c != ILLEGAL)
                .count()
        );
    }
}

// Replace holes with the preceding value within the same side to move.
// Only legal positions can be probed. This removes most noise from checks,
// adjacent kings and occupied squares without storing a legality bitmap.
fn fill(plane: &mut [u8]) {
    for half in plane.chunks_mut(PLANE / 2) {
        let mut prev = half.iter().copied().find(|&v| v != ILLEGAL).unwrap_or(0);
        for x in half {
            if *x == ILLEGAL { *x = prev } else { prev = *x }
        }
    }
}

// Each set of four king rows gets a byte in the resident index. A
// unanimous row is completely represented by its two-bit outcome. Store
// only the mixed rows, in order, in the compressed random-access block.
fn compact(rows: &mut Vec<u8>, source: &[u8], buffer: &mut [u8]) -> usize {
    let mut used = 0;
    let (groups, tail) = source.as_chunks::<{ 4 * ROW }>();
    assert!(tail.is_empty());
    for group in groups {
        let mut codes = 0;
        for (i, row) in group.as_chunks::<ROW>().0.iter().enumerate() {
            let code = match row[0] {
                b @ (0 | 0x55 | 0xaa) if row.iter().all(|&v| v == b) => b & 3,
                _ => {
                    buffer[used..used + ROW].copy_from_slice(row);
                    used += ROW;
                    3
                }
            };
            codes |= code << (2 * i);
        }
        rows.push(codes);
    }
    used
}

// Pack the distances of losing slots in a WDL frame. Complete losing
// rows go first, so a uniform loss needs no mixed WDL decompression.
// The remaining distances follow the same order as the mixed WDL rows.
fn compact_losses(source: &[u8], buffer: &mut [u8]) -> usize {
    let mut used = 0;
    for uniform in [true, false] {
        for row in source.chunks(4 * ROW) {
            if row.iter().all(|v| v & 1 != 0) == uniform {
                for &v in row {
                    if v & 1 != 0 {
                        buffer[used] = v / 2;
                        used += 1;
                    }
                }
            }
        }
    }
    used
}

// A section has a material ID, a format tag and a byte count, then
// one offset per independent frame plus an end offset. WDL sections
// finish with a single checksummed frame for the row index.
fn encode(data: &[u8], mat: Material, dtz: bool, out: &mut Vec<u8>) -> io::Result<()> {
    let mut encoder = zstd::bulk::Compressor::new(14)?;
    encoder.set_parameter(zstd::zstd_safe::CParameter::ChecksumFlag(true))?;
    let mut buf = vec![0; zstd::zstd_safe::compress_bound(FRAME)];
    let mut block = [0_u8; FRAME];
    let mut rows = Vec::new();
    let width = if dtz { FRAME } else { WDL_FRAME };
    let blocks = data.len().div_ceil(width);
    out.extend_from_slice(&(mat.id() as u32).to_le_bytes());
    out.extend_from_slice(&(if dtz { 2u32 } else { 0 }).to_le_bytes());
    let start = out.len() + 4;
    out.resize(start + 4 * (blocks + 1), 0);
    for (i, chunk) in data.chunks(width).enumerate() {
        let off = (out.len() - start) as u32;
        out[start + 4 * i..][..4].copy_from_slice(&off.to_le_bytes());
        let used = if dtz {
            compact_losses(chunk, &mut block)
        } else {
            compact(&mut rows, chunk, &mut block)
        };
        let len = encoder.compress_to_buffer(&block[..used], &mut buf[..])?;
        out.extend_from_slice(&buf[..len]);
    }
    let end = (out.len() - start) as u32;
    out[start + 4 * blocks..][..4].copy_from_slice(&end.to_le_bytes());
    if !dtz {
        out.extend_from_slice(&encoder.compress(&rows)?);
    }
    let len = (out.len() - start) as u32;
    out[start - 4..start].copy_from_slice(&len.to_le_bytes());
    Ok(())
}

// Reserve distances for all classes that reach the 100-ply horizon,
// frequent endings and difficult conversions. All other classes retain WDL.
const DTZ: &[&str] = &[
    "KBBvKB", "KBBvKN", "KBBvKP", "KBBvKQ", "KBBvKR", "KBNvKB", "KBNvKN", "KBNvKQ", "KBNvKR",
    "KBPvKB", "KBPvKN", "KBPvKP", "KBPvKR", "KNNvKB", "KNNvKN", "KNNvKP", "KNNvKQ", "KNNvKR",
    "KNPvKB", "KNPvKN", "KNPvKP", "KNPvKR", "KPPvKB", "KPPvKN", "KPPvKP", "KPPvKQ", "KPPvKR",
    "KQBvKQ", "KQNvKQ", "KQPvKP", "KQPvKQ", "KQRvKQ", "KQRvKR", "KRBvKB", "KRBvKN", "KRBvKQ",
    "KRBvKR", "KRNvKQ", "KRNvKR", "KRPvKB", "KRPvKP", "KRPvKQ", "KRPvKR", "KRRvKR",
];

// The WDL stream is identical whether or not we include distances.
// Use the same filled slots in both sections so a loss can be located
// directly by its rank in the WDL stream, even across illegal squares.
fn encode_class(
    data: &mut [u8],
    mat: Material,
    dtz: bool,
    out: &mut Vec<u8>,
) -> io::Result<Vec<u8>> {
    assert_eq!(data.len(), mat.layout().len());
    fill(data);
    let wdl = pack_wdl(data);
    let promotions = zstd::bulk::compress(&wdl, 1)?;
    encode(&wdl, mat, false, out)?;
    drop(wdl);
    if dtz {
        encode(data, mat, true, out)?;
    }
    Ok(promotions)
}

struct Solved {
    section: Vec<u8>,
    promotions: Vec<u8>,
}

fn build(tb: &Tablebase, mat: Material, last: &[Vec<u8>]) -> io::Result<Solved> {
    let start = Instant::now();
    let mut promotions = vec![Vec::new(); IDS];
    for m in dependencies(mat) {
        let n = m.layout().len() / 4;
        let bytes = zstd::bulk::decompress(&last[m.id()], n)?;
        assert_eq!(bytes.len(), n);
        promotions[m.id()] = bytes;
    }
    let mut data = solve(mat, tb, &promotions);
    check(&data, mat, tb, &promotions);
    drop(promotions);
    let mut section = Vec::new();
    let name = mat.name();
    let promotions = encode_class(&mut data, mat, DTZ.contains(&name.as_str()), &mut section)?;
    let len = section.len();
    eprintln!(
        "{name} {len} bytes in {:.1}s",
        start.elapsed().as_secs_f64()
    );
    Ok(Solved {
        section,
        promotions,
    })
}

/// Write the four-man base and all five-man material classes. Only
/// the preceding pawn-count layer is needed as a promotion dependency.
/// Keep that layer compressed in RAM and publish sections in a stable order.
pub fn generate_five(base: &Path, path: &Path, jobs: usize) -> io::Result<()> {
    if jobs == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "jobs must be positive",
        ));
    }
    let tb = Tablebase::load(base)?;
    let base = fs::read(base)?;
    let mut file = File::create_new(path)?;
    file.write_all(tablebase_probe::five::MAGIC)?;
    file.write_all(&(base.len() as u32).to_le_bytes())?;
    file.write_all(&base)?;
    // The four-man file is also embedded in the archive. Reserve space
    // for both copies and any standalone three-man file in the data folder.
    let three = path
        .with_file_name("3man.wdl")
        .metadata()
        .map_or(0, |m| m.len());
    let smaller = base.len() as u64 + three;
    let mut size = 12 + base.len() as u64;
    let classes = Material::classes();
    let mut last = vec![Vec::new(); IDS];
    for layer in classes.chunk_by(|a, b| a.pawns() == b.pawns()) {
        let mut next = vec![Vec::new(); IDS];
        for batch in layer.chunks(jobs) {
            let results = std::thread::scope(|s| {
                let tasks: Vec<_> = batch
                    .iter()
                    .map(|m| s.spawn(|| build(&tb, *m, &last)))
                    .collect();
                tasks
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<io::Result<Vec<_>>>()
            })?;
            for (&mat, result) in batch.iter().zip(results) {
                next[mat.id()] = result.promotions;
                size += result.section.len() as u64;
                if size + smaller >= 1_000_000_000 {
                    return Err(io::Error::other("generated tables would reach 1 GB"));
                }
                // Extending first keeps APFS from reserving extra blocks
                // beyond the end of a large sequential write.
                file.set_len(size)?;
                file.write_all(&result.section)?;
            }
        }
        last = next;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_king_rows_are_answered_by_the_index() -> io::Result<()> {
        let mat = Material::new([Rook.of(White), Pawn.of(White), Rook.of(Black)]);
        let mut wdl = vec![0; WDL_FRAME + 4 * ROW];
        let last = &mut wdl[WDL_FRAME..];
        last[..ROW].fill(0x55);
        last[ROW..2 * ROW].fill(0xaa);
        last[2 * ROW] = 0x21;
        let mut bytes = Vec::new();
        encode(&wdl, mat, false, &mut bytes)?;
        let body = &bytes[12..];
        let offset = |i| u32::from_le_bytes(body[i..i + 4].try_into().unwrap()) as usize;
        let (a, b, c) = (offset(0), offset(4), offset(8));
        assert!(zstd::bulk::decompress(&body[a..b], WDL_FRAME)?.is_empty());
        assert_eq!(
            zstd::bulk::decompress(&body[b..c], WDL_FRAME)?,
            wdl[WDL_FRAME + 2 * ROW..WDL_FRAME + 3 * ROW]
        );
        let rows = zstd::bulk::decompress(&body[c..], wdl.len() / (4 * ROW))?;
        let (&last, first) = rows.split_last().unwrap();
        assert!(first.iter().all(|&b| b == 0));
        assert_eq!(last, 1 | (2 << 2) | (3 << 4));
        Ok(())
    }

    #[test]
    fn distances_follow_uniform_losses_then_mixed_losses() {
        let mut data = [0; 4 * ROW * 4];
        data[2] = 1; // mate
        data[3] = 2; // win, ignored
        data[4] = 201; // loss in 100
        data[64..128].fill(11);
        data[156] = 9;
        data[192..].fill(31);
        let mut packed = [0; 256];
        let used = compact_losses(&data, &mut packed);
        assert_eq!(used, 131);
        assert_eq!(packed[..64], [5; 64]);
        assert_eq!(packed[64..128], [15; 64]);
        assert_eq!(packed[128..used], [0, 100, 4]);
    }

    #[test]
    fn independently_checked_frames_with_a_partial_tail() -> io::Result<()> {
        let mut bytes = Vec::new();
        let mat = Material::new([Rook.of(White), Pawn.of(White), Rook.of(Black)]);
        let data = vec![7; FRAME + 3];
        encode(&data, mat, true, &mut bytes)?;
        let word = |i| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as usize;
        assert_eq!((word(0), word(4), word(8)), (mat.id(), 2, bytes.len() - 12));
        let (a, b, end) = (12 + word(12), 12 + word(16), 12 + word(20));
        assert_eq!((a, end), (24, bytes.len()));
        assert_eq!(zstd::bulk::decompress(&bytes[a..b], FRAME)?, vec![3; FRAME]);
        let tail = zstd::bulk::decompress(&bytes[b..end], FRAME)?;
        assert_eq!(tail, [3; 3]);
        bytes[b - 1] ^= 1;
        assert!(zstd::bulk::decompress(&bytes[a..b], FRAME).is_err());
        assert_eq!(zstd::bulk::decompress(&bytes[b..end], FRAME)?, tail);
        Ok(())
    }
}
