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
    index::{Indexed, address},
    material::Material,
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

fn positions(mat: Material<2>, mut visit: impl FnMut(Chess)) {
    for plane in &mat.layout().planes {
        let mut setup = Setup::empty();
        for (sq, piece) in plane.extra.into_iter().zip(mat.pieces()) {
            setup.board.set_piece_at(sq, piece);
        }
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
                    // Spending a ply before a 100-ply reset draws.
                    100 | -100 => 0,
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

fn verify_four(tb: &Tablebase, mat: Material<2>) -> u64 {
    // A reversible move stays in this material class. Cache observed
    // distances once, without the generator's reverse edges or queue.
    let mut distances = vec![ABSENT; mat.layout().len()];
    positions(mat, |pos| {
        distances[address::<2>(pos.board(), pos.turn()).1] = distance(tb, &pos);
    });
    let mut count = 0;
    positions(mat, |pos| {
        let actual = distances[address::<2>(pos.board(), pos.turn()).1];
        let expected = by_moves(tb, &pos, |child| {
            let (material, j) = address::<2>(child.board(), child.turn());
            assert_eq!(material, mat);
            distances[j]
        });
        assert_eq!(actual, expected, "{pos:?}");
        count += 1;
    });
    count
}

// KRPvKBP stores distances only for the bishop side to move. With
// blocked pawns, every quiet reply returns to the same pawn placement
// and bishop color. A capture always reaches a complete five-piece WDL.
fn verify_blocked_pawns(tb: &Tablebase) {
    use Square::*;
    for (pawn, blocker, rook, bishop) in [(A3, A4, H1, G8), (A4, A5, A8, B8), (C4, C5, H2, H4)] {
        let mut setup = Setup::empty();
        setup.board.set_piece_at(pawn, Pawn.of(White));
        setup.board.set_piece_at(blocker, Pawn.of(Black));
        setup.board.set_piece_at(rook, Rook.of(White));
        setup.board.set_piece_at(bishop, Bishop.of(Black));
        with_kings(setup, |pos| {
            if pos.turn() == Black {
                let expected = by_moves(tb, &pos, |child| {
                    by_moves(tb, child, |reply| distance(tb, reply))
                });
                assert_eq!(distance(tb, &pos), expected, "{pos:?}");
            }
        });
    }
}

#[test]
#[ignore = "checks small tables and installed blocked-pawn distances, run in release mode"]
fn verify_native_tables() {
    let start = Instant::now();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/tablebase");
    let tb = Tablebase::load(if dir.join("large.wdl").exists() {
        dir.join("large.wdl")
    } else {
        dir.join("4man.wdl")
    })
    .unwrap();
    verify_small(&tb);
    verify_ep(&tb);
    if tb.max_pieces() == 6 {
        verify_blocked_pawns(&tb);
    }
    let mut total = 0;
    for mat in Material::<2>::classes() {
        let n = verify_four(&tb, mat);
        total += n;
        eprintln!(
            "{} {n} in {:.1}s cumulative",
            mat.name(),
            start.elapsed().as_secs_f64()
        );
    }
    assert_eq!(total, 136_166_318);
    println!("Verified {total} canonical legal four-piece positions");
}

// Check the encoded tables through both public interfaces. This exercises
// decompression, move generation and color reversal independently of the
// generator's own checks on the uncompressed, canonical positions.
#[test]
#[ignore = "requires generate --five, run in release mode"]
fn verify_five() {
    use shakmaty::EnPassantMode;
    use tablebase_probe::{Wdl, material_name};

    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/tablebase");
    let path = if dir.join("large.wdl").exists() {
        dir.join("large.wdl")
    } else {
        dir.join("5man.wdl")
    };
    assert!(tablebase_probe::format::size(&path).unwrap() <= tablebase_probe::format::LIMIT);
    let tb = Tablebase::load(path).unwrap();

    // ...Qg4 reaches a loss in exactly 100 plies for White with a fresh
    // clock. The quiet move itself costs a ply, so Black cannot force a
    // win from the parent under the 50-move rule.
    for (fen, d) in [
        ("3k4/7R/6K1/5P2/2q5/8/8/8 b - - 0 1", 0),
        ("3k4/7R/6K1/5P2/6q1/8/8/8 w - - 0 1", -100),
        // WDL-only play drew these two won endgames at the 50-move limit.
        // Cover both reconstruction of a win and a stored losing distance.
        ("8/8/5Bb1/2k5/8/6K1/8/1R6 w - - 0 78", 33),
        ("1r3b2/8/8/3K1k2/2N5/8/8/8 w - - 0 74", -24),
        // White promoted to a second queen and then repeated under checks.
        ("Q1Q5/1K2k1q1/8/8/8/8/8/8 b - - 0 129", -10),
        ("Q7/4k3/1KQ5/8/8/8/1q6/8 w - - 35 147", 9),
        // The same board wins a reset sooner with en passant. Neither
        // probe may reuse the other distance from the win cache.
        ("8/7P/4k3/2Pp4/2K5/8/8/8 w - - 0 1", 3),
        ("8/7P/4k3/2Pp4/2K5/8/8/8 w - d6 0 1", 1),
        ("8/7P/4k3/2Pp4/2K5/8/8/8 w - - 0 1", 3),
    ] {
        let pos = fen
            .parse::<shakmaty::fen::Fen>()
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        assert_eq!(distance(&tb, &pos), d);
    }
    let mut dtz = std::collections::BTreeSet::new();
    tb.visit_payloads(|name, _, d| {
        if d.is_some() {
            dtz.insert(name.to_owned());
        }
    });
    let classes: Vec<_> = tb
        .material_classes()
        .into_iter()
        .filter(|c| c.len() == 5)
        .collect();
    assert_eq!(classes.len(), 110);
    let mut rng = fastrand::Rng::with_seed(123456);
    for pieces in classes {
        let has_dtz = dtz.contains(&material_name(&pieces));
        for i in 0..100 {
            let ep = i < 25 && pieces.contains(&Pawn.of(Black)) && pieces.contains(&Pawn.of(White));
            let pos: Chess = loop {
                let mut setup = Setup::empty();
                setup.turn = if rng.bool() { White } else { Black };
                let mut squares = Square::ALL;
                rng.shuffle(&mut squares);
                if ep {
                    setup.turn = White;
                    setup.ep_square = Some(Square::D6);
                    for (piece, square) in
                        [(Pawn.of(White), Square::C5), (Pawn.of(Black), Square::D5)]
                    {
                        let i = pieces.iter().position(|&p| p == piece).unwrap();
                        let j = squares.iter().position(|&s| s == square).unwrap();
                        squares.swap(i, j);
                    }
                }
                for (&p, &sq) in pieces.iter().zip(squares.iter()) {
                    setup.board.set_piece_at(sq, p);
                }
                if let Ok(pos) = setup.position::<Chess>(CastlingMode::Standard)
                    && (!ep || pos.legal_ep_square().is_some())
                {
                    break pos;
                }
            };
            let wdl = tb.probe_wdl(&pos).unwrap();
            let d = tb.probe_dtz(&pos);
            if has_dtz {
                let expected = by_moves(&tb, &pos, |child| distance(&tb, child));
                assert_eq!(distance(&tb, &pos), expected, "{pos:?}");
            } else {
                // All classes hitting the 100-ply horizon store distances.
                let expected = by_moves(&tb, &pos, |child| match tb.probe_wdl(child).unwrap() {
                    Wdl::Win => 1,
                    Wdl::Draw => 0,
                    Wdl::Loss => -1,
                });
                assert_eq!(
                    wdl,
                    if expected > 0 {
                        Wdl::Win
                    } else if expected < 0 {
                        Wdl::Loss
                    } else {
                        Wdl::Draw
                    },
                    "{pos:?}"
                );
                assert_eq!(d, (wdl == Wdl::Draw).then_some(0));
            }
            let mut other = pos.to_setup(EnPassantMode::Legal);
            other.mirror();
            let mirror: Chess = other.position(CastlingMode::Standard).unwrap();
            let b = mirror.board();
            let side = i32::from(mirror.turn() == Black);
            let ep = mirror.legal_ep_square().map_or(64, |sq| sq as i32);
            assert_eq!(
                tb.probe_wdl_stockfish(
                    b.white().0,
                    b.black().0,
                    b.pawns().0,
                    b.knights().0,
                    b.bishops().0,
                    b.rooks().0,
                    b.queens().0,
                    b.kings().0,
                    side,
                    ep,
                ),
                Ok(wdl)
            );
            assert_eq!(
                tb.probe_dtz_stockfish(
                    b.white().0,
                    b.black().0,
                    b.pawns().0,
                    b.knights().0,
                    b.bishops().0,
                    b.rooks().0,
                    b.queens().0,
                    b.kings().0,
                    side,
                    ep,
                ),
                d
            );
        }
    }
}

#[test]
#[ignore = "regenerates a class in both formats and verifies all probes"]
fn targeted_round_trip() {
    use std::{fs, process::Command};
    let file = std::env::temp_dir().join(format!("tb-class-{}.wdl", std::process::id()));
    let run = |args: &[&str]| {
        let result = Command::new(env!("CARGO_BIN_EXE_tablebase-3"))
            .args(args)
            .arg("--tables")
            .arg(&file)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    };
    assert!(!file.exists());
    run(&["generate", "--table", "KBBvK", "--compression", "dense"]);
    let before = fs::read(&file).unwrap();
    run(&["generate", "--table", "KBBvK", "--compression", "packets"]);
    assert_ne!(before, fs::read(&file).unwrap());
    run(&["verify", "--table", "KvKBB"]);
    run(&["generate", "--table", "KBBvK", "--compression", "dense"]);
    assert_eq!(before, fs::read(&file).unwrap());
    fs::remove_file(file).unwrap();
}
