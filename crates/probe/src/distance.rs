//! One-sided distance to zeroing. A win is a minimum over losing children,
//! so only the defender's distances need space in the four-piece file.
//! Draws have distance zero. Mates take zero further plies internally.
use super::{
    BYTES, Tablebase, Wdl,
    dense::{self, CLASSES},
    index,
    index::Indexed,
    material::ROLES,
};
use shakmaty::{Board, Chess, Color, Position};
use std::{
    fs::File,
    io::{self, Read, Write},
    path::Path,
    sync::OnceLock,
};

pub(super) const MAGIC: &[u8] = b"TB4DTZ01";

struct Losses {
    // Number of losses before each 32-position word in the packed WDL.
    // Rebuilt when loading, never stored on disk.
    before: Vec<u32>,
    plies: Vec<u8>,
}

const LOSS_BITS: u64 = 0xaaaa_aaaa_aaaa_aaaa;

impl Losses {
    fn new(wdl: &[u8], plies: Vec<u8>) -> Self {
        let mut count = 0;
        let before = wdl
            .as_chunks::<8>()
            .0
            .iter()
            .map(|block| {
                let offset = count;
                count += (u64::from_le_bytes(*block) & LOSS_BITS).count_ones();
                offset
            })
            .collect();
        assert_eq!(plies.len(), count as usize);
        Self { before, plies }
    }

    fn get(&self, wdl: &[u8], i: usize) -> u8 {
        let block = i / 32;
        let word = u64::from_le_bytes(wdl[block * 8..block * 8 + 8].try_into().unwrap());
        let lower = (1u64 << (2 * (i % 32))) - 1;
        let rank = self.before[block] + (word & lower & LOSS_BITS).count_ones();
        self.plies[rank as usize]
    }
}

pub(super) struct Distances {
    sliders: Vec<u8>,
    four: Vec<Losses>,
    pawn: [OnceLock<Vec<u8>>; 64],
}

impl Distances {
    pub(super) fn save(&self, tb: &Tablebase, path: &Path) -> io::Result<()> {
        let mut file = File::create(path)?;
        file.write_all(MAGIC)?;
        let mut out = zstd::stream::write::Encoder::new(file, 19)?;
        out.include_checksum(true)?;
        out.write_all(&tb.bits)?;
        out.write_all(&self.sliders)?;
        for (bits, losses) in tb.four.0.iter().zip(&self.four) {
            out.write_all(bits)?;
            out.write_all(&losses.plies)?;
        }
        out.finish()?;
        Ok(())
    }
}

pub(super) fn load(frame: &[u8]) -> io::Result<Tablebase> {
    let mut input = zstd::stream::read::Decoder::new(frame)?;
    input.window_log_max(25)?;
    let mut read = |n: usize| -> io::Result<Vec<u8>> {
        let mut buf = vec![0; n];
        input.read_exact(&mut buf)?;
        Ok(buf)
    };
    let bits = read(BYTES)?;
    let sliders = read(BYTES * 8)?;
    let mut tables = Vec::new();
    let mut losses = Vec::new();
    for mat in CLASSES.iter() {
        let wdl = read(mat.layout().len() / 4)?;
        let count = wdl.iter().map(|b| (b & 0xaa).count_ones() as usize).sum();
        losses.push(read(count)?);
        tables.push(wdl);
    }
    if input.read(&mut [0])? != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "trailing DTZ data",
        ));
    }
    Ok(Tablebase::from_three(bits)
        .with_four(tables)
        .with_distances(sliders, losses))
}

impl Tablebase {
    /// Attach retrograde distances in the same order as the WDL indices.
    /// For four pieces, include one byte per losing side to move.
    pub fn with_distances(mut self, sliders: Vec<u8>, losses: Vec<Vec<u8>>) -> Self {
        assert_eq!(sliders.len(), BYTES * 8);
        assert_eq!(losses.len(), self.four.0.len());
        let four = self
            .four
            .0
            .iter()
            .zip(losses)
            .map(|(bits, plies)| Losses::new(bits, plies))
            .collect();
        self.distances = Some(Distances {
            sliders,
            four,
            pawn: std::array::from_fn(|_| OnceLock::new()),
        });
        self
    }

    /// Signed distance to a pawn move, capture or checkmate. Positive favors
    /// the side to move. Use -1 for an already checkmated side.
    /// The caller applies the current halfmove count separately.
    pub fn probe_dtz(&self, pos: &Chess) -> Option<i32> {
        let wdl = self.probe_wdl(pos).ok()?;
        // An en passant capture can be the only legal defense.
        if wdl == Wdl::Loss
            && pos.legal_ep_square().is_some()
            && self.probe_board(pos.board(), pos.turn()).ok()? != Wdl::Loss
        {
            return Some(-1);
        }
        self.dtz_from_board(pos.board(), pos.turn(), wdl, || self.winning_dtz(pos))
    }

    // Four- and five-piece wins need legal successors to reconstruct the distance.
    pub(super) fn dtz_from_board(
        &self,
        board: &Board,
        turn: Color,
        wdl: Wdl,
        winning: impl FnOnce() -> Option<i32>,
    ) -> Option<i32> {
        if wdl == Wdl::Draw {
            return Some(0);
        }
        let data = self.distances.as_ref()?;
        if board.occupied().count() == 3 {
            let plies = if let Some(i) = index(board, turn) {
                data.sliders[i]
            } else {
                let (pawn, slot) = crate::rules::kpk::distance_key(board, turn)?;
                if pawn.to_usize() >= 48 {
                    crate::coverage::promotions();
                }
                let distances = data.pawn[pawn.to_usize()]
                    .get_or_init(|| crate::rules::kpk::distances(self, pawn));
                distances[slot]
            };
            return Some(if wdl == Wdl::Win {
                i32::from(plies)
            } else {
                -i32::from(plies.max(1))
            });
        }
        if wdl == Wdl::Loss {
            return Some(-i32::from(self.loss_plies(data, board, turn)?.max(1)));
        }
        winning()
    }

    pub(super) fn winning_dtz(&self, pos: &Chess) -> Option<i32> {
        if pos.board().occupied().count() == 5 {
            return self
                .archive
                .as_ref()?
                .winning(pos, || self.best_distance(pos));
        }
        self.best_distance(pos)
    }

    fn best_distance(&self, pos: &Chess) -> Option<i32> {
        let data = self.distances.as_ref()?;
        let mut best = i32::MAX;
        // An immediate reset wins in one ply. Check those first so that
        // we need no distance packets for any preceding quiet moves.
        let mut moves = pos.legal_moves();
        moves.sort_unstable_by_key(|m| !m.is_zeroing());
        for m in moves {
            let mut child = pos.clone();
            child.play_unchecked(m);
            // All remaining candidates are quiet. A two-ply win can
            // only be improved by mating. To improve on three plies the
            // defender must have no quiet reply.
            if best <= 3 {
                if child.is_checkmate() {
                    return Some(1);
                }
                if best == 2 || child.legal_moves().iter().any(|m| !m.is_zeroing()) {
                    continue;
                }
            }
            crate::coverage::dependency(child.board());
            if self.probe_wdl(&child).ok()? == Wdl::Loss {
                if m.is_zeroing() {
                    return Some(1);
                }
                best = best.min(1 + i32::from(self.loss_plies(data, child.board(), child.turn())?));
                if best == 1 {
                    return Some(best);
                }
            }
        }
        (best != i32::MAX).then_some(best)
    }

    fn loss_plies(&self, data: &Distances, board: &Board, turn: Color) -> Option<u8> {
        if board.occupied().count() == 5 {
            return self.archive.as_ref()?.loss_plies(board, turn);
        }
        let (id, i) = dense::address(board, turn);
        Some(data.four[id].get(&self.four.0[id], i))
    }
}

// Hash logical tables separately in the benchmark, independent of compression.
// For implicit tables, presence (especially DTZ availability) still matters.
impl Tablebase {
    pub fn visit_payloads(&self, mut visit: impl FnMut(&str, &[u8], Option<&[u8]>)) {
        let classes = self.material_classes();
        for (i, pieces) in classes.iter().take_while(|p| p.len() <= 4).enumerate() {
            let name = super::material_name(pieces);
            let (wdl, dtz) = if pieces.len() == 4 {
                let id = i - (ROLES.len() + 1);
                (
                    self.four.0[id].as_slice(),
                    self.distances.as_ref().map(|d| d.four[id].plies.as_slice()),
                )
            } else if matches!(name.as_str(), "KQvK" | "KRvK") {
                let start = usize::from(name == "KRvK") * BYTES / 2;
                (
                    &self.bits[start..start + BYTES / 2],
                    self.distances
                        .as_ref()
                        .map(|d| &d.sliders[start * 8..(start + BYTES / 2) * 8]),
                )
            } else {
                (&[][..], self.distances.as_ref().map(|_| &[][..]))
            };
            visit(&name, wdl, dtz);
        }
        if let Some(a) = &self.archive {
            a.visit(visit)
        }
    }
}
