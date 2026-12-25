use shakmaty::{CastlingMode, Chess, Color::*, Position, Role::*, Setup, Square};
use std::collections::VecDeque;
use tablebase_probe::{
    Tablebase, Wdl,
    four::{LAYOUTS, Layout, PLANE, address, key, read, with_ep},
};

fn positions(layout: &Layout, pair: [Square; 2], mut visit: impl FnMut([Square; 2], Chess)) {
    let mat = layout.material;
    let mut base = Setup::empty();
    base.board.set_piece_at(pair[0], mat.first.of(White));
    base.board.set_piece_at(
        pair[1],
        mat.second.of(if mat.split { Black } else { White }),
    );
    for wk in Square::ALL {
        if pair.contains(&wk) {
            continue;
        }
        for bk in Square::ALL {
            if pair.contains(&bk) || wk.distance(bk) <= 1 {
                continue;
            }
            let mut setup = base.clone();
            setup.board.set_piece_at(wk, King.of(White));
            setup.board.set_piece_at(bk, King.of(Black));
            for turn in [White, Black] {
                setup.turn = turn;
                if let Ok(pos) = setup.clone().position(CastlingMode::Standard) {
                    visit([wk, bk], pos);
                }
            }
        }
    }
}

fn solve(layout: &Layout, tb: &Tablebase, completed: &[Vec<u8>]) -> Vec<u8> {
    let mut bits = vec![0; layout.size()];
    let mut start = 0;
    let progress = |&p: &[Square; 2]| layout.material.progress(p);
    for group in layout.pairs.chunk_by(|a, b| progress(a) == progress(b)) {
        let mut graph = Graph::new(group.len() * PLANE);
        // Pawn pushes within this class lead into the solved prefix.
        // Captures and promotions lead to already completed classes.
        let prefix = &bits[..start / 4];
        let lookup = |p: &Chess| {
            if p.board().occupied().count() < 4 {
                return tb.probe(p);
            }
            let (id, j) = address(p.board(), p.turn());
            if LAYOUTS[id].material == layout.material {
                Ok(read(prefix, j))
            } else {
                Ok(read(&completed[id], j))
            }
        };
        for (plane, &pair) in group.iter().enumerate() {
            positions(layout, pair, |kings, pos| {
                let turn = pos.turn();
                let i = plane * PLANE + key(kings) * 2 + usize::from(turn == Black);
                let moves = pos.legal_moves();
                if moves.is_empty() {
                    if pos.is_check() {
                        graph.mark(i, Wdl::Loss);
                    }
                    return;
                }
                graph.remaining[i] = moves.len() as u8;
                for m in moves {
                    if m.is_capture() || m.role() == Pawn {
                        let mut child = pos.clone();
                        child.play_unchecked(m);
                        graph.visit(i, with_ep(&child, lookup).unwrap());
                        if graph.result[i] == Wdl::Win {
                            break;
                        }
                    } else {
                        // Only reversible moves need edges in the current graph.
                        let mut next = pair;
                        let mut next_kings = kings;
                        if m.role() == King {
                            next_kings[usize::from(turn == Black)] = m.to();
                        } else {
                            next[usize::from(m.from() != Some(pair[0]))] = m.to();
                        }
                        let j = layout.index(next, next_kings, !turn) - start;
                        graph.parents[j].push(i as u32);
                    }
                }
            });
        }
        graph.finish(&mut bits[start / 4..]);
        start += group.len() * PLANE;
    }
    bits
}
struct Graph {
    parents: Vec<Vec<u32>>,
    remaining: Vec<u8>,
    result: Vec<Wdl>,
    queue: VecDeque<usize>,
}

impl Graph {
    fn new(n: usize) -> Self {
        Self {
            parents: vec![Vec::new(); n],
            remaining: vec![0; n],
            result: vec![Wdl::Draw; n],
            queue: VecDeque::new(),
        }
    }
    fn mark(&mut self, i: usize, w: Wdl) {
        self.result[i] = w;
        self.queue.push_back(i);
    }
    fn visit(&mut self, i: usize, child: Wdl) {
        if self.result[i] != Wdl::Draw {
            return;
        }
        match child {
            Wdl::Loss => self.mark(i, Wdl::Win),
            Wdl::Win => {
                self.remaining[i] -= 1;
                if self.remaining[i] == 0 {
                    self.mark(i, Wdl::Loss);
                }
            }
            Wdl::Draw => (),
        }
    }
    fn finish(mut self, bits: &mut [u8]) {
        while let Some(i) = self.queue.pop_front() {
            let w = self.result[i];
            bits[i / 4] |= (if w == Wdl::Win { 1 } else { 2 }) << (2 * (i % 4));
            for p in std::mem::take(&mut self.parents[i]) {
                self.visit(p as usize, w);
            }
        }
    }
}

/// Generate all WDL tables through four pieces, including promotions.
pub fn generate_four() -> Tablebase {
    let tb = crate::generate();
    let mut completed = Vec::new();
    // Each promotion reduces the pawn count by one. Finish that entire
    // dependency layer before starting the next, limiting peak graph memory.
    let pawns =
        |l: &Layout| usize::from(l.material.first == Pawn) + usize::from(l.material.second == Pawn);
    for batch in LAYOUTS
        .chunk_by(|a, b| pawns(a) == pawns(b))
        .flat_map(|layer| layer.chunks(4))
    {
        let tables: Vec<_> = std::thread::scope(|scope| {
            let workers: Vec<_> = batch
                .iter()
                .map(|l| scope.spawn(|| solve(l, &tb, &completed)))
                .collect();
            workers.into_iter().map(|w| w.join().unwrap()).collect()
        });
        completed.extend(tables);
        eprintln!(
            "Solved {}/{} four-man material classes",
            completed.len(),
            LAYOUTS.len()
        );
    }
    tb.with_four(completed)
}
