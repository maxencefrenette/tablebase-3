//! Offline proof by legal successors, independent of the retrograde solver.
//! cargo test --release --test verify -- --ignored
use shakmaty::{
    CastlingMode, Chess,
    Color::{Black, White},
    File, Position, Rank,
    Role::{Bishop, King, Knight, Pawn, Queen, Rook},
    Setup, Square,
};
use std::{path::Path, time::Instant};
use tablebase_probe::{
    Tablebase, Wdl,
    four::{LAYOUTS, Layout, address},
};

fn with_kings(mut setup: Setup, mut visit: impl FnMut(Chess)) {
    for wk in Square::ALL {
        if setup.board.occupied().contains(wk) {
            continue;
        }
        setup.board.set_piece_at(wk, King.of(White));
        for bk in Square::ALL {
            if setup.board.occupied().contains(bk) || wk.distance(bk) <= 1 {
                continue;
            }
            setup.board.set_piece_at(bk, King.of(Black));
            for side in [White, Black] {
                setup.turn = side;
                if let Ok(pos) = setup.clone().position::<Chess>(CastlingMode::Standard)
                    && (setup.ep_square.is_none() || pos.legal_ep_square().is_some())
                {
                    visit(pos);
                }
            }
            let _ = setup.board.remove_piece_at(bk);
        }
        let _ = setup.board.remove_piece_at(wk);
    }
}

fn positions(layout: &Layout, mut visit: impl FnMut(Chess)) {
    let mat = layout.material;
    for &[a, b] in &layout.pairs {
        let mut setup = Setup::empty();
        setup.board.set_piece_at(a, mat.first.of(White));
        setup
            .board
            .set_piece_at(b, mat.second.of(if mat.split { Black } else { White }));
        with_kings(setup, &mut visit);
    }
}

const MATE: i8 = -127;
const ABSENT: i8 = -128;

fn distance(tb: &Tablebase, pos: &Chess) -> i8 {
    let d = i8::try_from(tb.probe_dtz(pos).unwrap()).unwrap();
    assert!(d.abs() <= 100);
    let result = match d.cmp(&0) {
        std::cmp::Ordering::Greater => Wdl::Win,
        std::cmp::Ordering::Equal => Wdl::Draw,
        std::cmp::Ordering::Less => Wdl::Loss,
    };
    assert_eq!(tb.probe_wdl(pos), Ok(result));
    if d == -1 && pos.is_checkmate() {
        MATE
    } else {
        d
    }
}

fn by_moves(tb: &Tablebase, pos: &Chess, lookup: impl Fn(&Chess) -> i8) -> i8 {
    pos.legal_moves()
        .into_iter()
        .map(|m| {
            let mut child = pos.clone();
            child.play_unchecked(m);
            if m.is_zeroing() {
                match tb.probe_wdl(&child).unwrap() {
                    Wdl::Loss => 1,
                    Wdl::Win => -1,
                    Wdl::Draw => 0,
                }
            } else {
                match lookup(&child) {
                    ABSENT => panic!("missing successor {child:?}"),
                    MATE => 1,
                    d => -d - d.signum(),
                }
            }
        })
        // Prefer wins, then draws, then losses. Minimize winning distance
        // and maximize losing distance.
        .max_by_key(|d| (d.signum(), -d))
        .unwrap_or(if pos.is_check() { MATE } else { 0 })
}

fn verify_small(tb: &Tablebase) {
    let mut count = 0;
    let mut check = |pos: Chess| {
        let expected = by_moves(tb, &pos, |child| distance(tb, child));
        assert_eq!(distance(tb, &pos), expected, "{pos:?}");
        count += 1;
    };
    with_kings(Setup::empty(), &mut check);
    for role in [Pawn, Knight, Bishop, Rook, Queen] {
        for color in [White, Black] {
            for sq in Square::ALL {
                let mut setup = Setup::empty();
                setup.board.set_piece_at(sq, role.of(color));
                with_kings(setup, &mut check);
            }
        }
    }
    assert_eq!(count, 7_224 + 3_891_168);
    println!("Verified {count} legal two- and three-piece positions");
}

fn verify_ep(tb: &Tablebase) {
    let mut count = 0;
    for (rank, mover, behind) in [(Rank::Fourth, White, -8), (Rank::Fifth, Black, 8)] {
        for file in File::ALL {
            let pawn = Square::from_coords(file, rank);
            for adjacent in [file.offset(-1), file.offset(1)].into_iter().flatten() {
                let mut setup = Setup::empty();
                setup.board.set_piece_at(pawn, Pawn.of(mover));
                setup
                    .board
                    .set_piece_at(Square::from_coords(adjacent, rank), Pawn.of(!mover));
                setup.ep_square = pawn.offset(behind);
                with_kings(setup, |pos| {
                    let expected = by_moves(tb, &pos, |child| distance(tb, child));
                    assert_eq!(distance(tb, &pos), expected, "{pos:?}");
                    count += 1;
                });
            }
        }
    }
    assert_eq!(count, 87_572);
    println!("Verified {count} legal en passant positions");
}

fn verify_four(tb: &Tablebase, id: usize) -> u64 {
    let layout = &LAYOUTS[id];
    // A reversible move stays in this material class. Cache observed
    // distances once, without the generator's reverse edges or queue.
    let mut distances = vec![ABSENT; layout.size() * 4];
    positions(layout, |pos| {
        distances[address(pos.board(), pos.turn()).1] = distance(tb, &pos);
    });
    let mut count = 0;
    positions(layout, |pos| {
        let actual = distances[address(pos.board(), pos.turn()).1];
        let expected = by_moves(tb, &pos, |child| {
            let (material, j) = address(child.board(), child.turn());
            assert_eq!(material, id);
            distances[j]
        });
        assert_eq!(actual, expected, "{pos:?}");
        count += 1;
    });
    count
}

#[test]
#[ignore = "checks all positions in generated data/4man.wdl, run in release mode"]
fn verify_native_tables() {
    let start = Instant::now();
    let tb =
        Tablebase::load(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/4man.wdl")).unwrap();
    verify_small(&tb);
    verify_ep(&tb);
    let mut total = 0;
    for (id, l) in LAYOUTS.iter().enumerate() {
        let n = verify_four(&tb, id);
        total += n;
        eprintln!(
            "{:?} {n} in {:.1}s cumulative",
            l.material,
            start.elapsed().as_secs_f64()
        );
    }
    assert_eq!(total, 136_166_318);
    println!("Verified {total} canonical legal four-piece positions");
}
