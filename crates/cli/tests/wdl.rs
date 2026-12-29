use shakmaty::{CastlingMode, Chess, Color::*, Position, Role::*, Setup, Square, fen::Fen};
use tablebase_3::{Tablebase, Wdl::*};

#[test]
fn rejects_zero_generation_workers() {
    assert!(matches!(
        tablebase_3::generate_four(0),
        Err(e) if e.kind() == std::io::ErrorKind::InvalidInput
    ));
}

#[test]
fn round_trip() {
    let path = std::env::temp_dir().join(format!("tb3-{}.wdl", std::process::id()));
    tablebase_3::generate().save(&path).unwrap();
    assert_eq!(path.metadata().unwrap().len(), 8 + 2 * 12 + 20 * 1024 + 32);
    let tb = Tablebase::load(&path).unwrap();
    // Keep the live mapping immutable when publishing a broken replacement.
    let replacement = path.with_extension("bad");
    std::fs::write(&replacement, b"bad").unwrap();
    std::fs::rename(replacement, &path).unwrap();
    assert!(Tablebase::load(&path).is_err());
    std::fs::remove_file(path).unwrap();

    for (fen, result) in [
        ("k7/1Q6/2K5/8/8/8/8/8 b - - 0 1", Loss),
        ("k7/2Q5/2K5/8/8/8/8/8 b - - 0 1", Draw),
        ("k7/1R6/8/8/8/8/8/7K b - - 0 1", Draw),
        ("7k/P7/8/8/8/8/8/7K w - - 0 1", Win),
        ("7k/8/8/8/8/8/p7/7K b - - 0 1", Win),
        ("k7/P7/K7/8/8/8/8/8 w - - 0 1", Draw),
        // Direct opposition, then the same geometry two ranks higher.
        ("8/8/4k3/8/4K3/4P3/8/8 w - - 0 1", Draw),
        ("8/8/4k3/8/4K3/4P3/8/8 b - - 0 1", Loss),
        ("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1", Win),
        // Trapped king and stalemate exceptions.
        ("K1k5/P7/8/8/8/8/8/8 w - - 0 1", Draw),
        ("k7/8/1PK5/8/8/8/8/8 w - - 0 1", Draw),
        ("2k5/8/KP6/8/8/8/8/8 w - - 0 1", Win),
        ("k7/8/8/8/8/8/8/7K w - - 0 1", Draw),
    ] {
        let pos = fen
            .parse::<Fen>()
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        assert_eq!(tb.probe_wdl(&pos), Ok(result), "{fen}");
        // WDL alone tells us that a draw has DTZ zero. A decisive
        // result needs distance data, absent from a WDL-only archive.
        assert_eq!(tb.probe_dtz(&pos), (result == Draw).then_some(0), "{fen}");
    }
    assert!(tb.probe_wdl(&Chess::default()).is_err());
    assert_eq!(tb.probe_dtz(&Chess::default()), None);
    // An en passant capture into a smaller table does not cover the root.
    let ep = "8/8/8/8/2pP4/8/8/K5k1 b - d3 0 1"
        .parse::<Fen>()
        .unwrap()
        .into_position(CastlingMode::Standard)
        .unwrap();
    assert!(tb.probe_wdl(&ep).is_err());
}

#[test]
#[ignore = "full board census, run with cargo test --release -- --include-ignored"]
fn exhaustive() {
    let tb = tablebase_3::generate();
    for role in [Pawn, Knight, Bishop, Rook, Queen] {
        for owner in [White, Black] {
            let mut wins = 0;
            for extra in Square::ALL {
                for wk in Square::ALL {
                    for bk in Square::ALL {
                        if wk == bk || extra == wk || extra == bk {
                            continue;
                        }
                        let mut setup = Setup::empty();
                        setup.board.set_piece_at(wk, King.of(White));
                        setup.board.set_piece_at(bk, King.of(Black));
                        setup.board.set_piece_at(extra, role.of(owner));
                        for turn in [White, Black] {
                            setup.turn = turn;
                            let Ok(pos) = setup.clone().position::<Chess>(CastlingMode::Standard)
                            else {
                                continue;
                            };
                            let actual = tb.probe_wdl(&pos).unwrap();
                            let moves = pos.legal_moves();
                            let mut best = if moves.is_empty() && !pos.is_check() {
                                Draw
                            } else {
                                Loss
                            };
                            for m in moves {
                                let mut child = pos.clone();
                                child.play_unchecked(m);
                                match tb.probe_wdl(&child).unwrap() {
                                    Loss => {
                                        best = Win;
                                        break;
                                    }
                                    Draw => best = Draw,
                                    Win => (),
                                }
                            }
                            assert_eq!(actual, best, "{pos:?}");
                            if actual != Draw {
                                assert_eq!(actual == Win, turn == owner);
                                wins += 1;
                            }
                        }
                    }
                }
            }
            println!("{owner:?} {role:?}: {wins}");
            match role {
                Pawn => assert_eq!(wins, 222_564),
                Knight | Bishop => assert_eq!(wins, 0),
                Rook => assert_eq!(wins, 376_868),
                Queen => assert_eq!(wins, 345_404),
                King => unreachable!(),
            }
        }
    }
}

#[test]
#[ignore = "generates all four-man tables, run in release mode"]
fn four_man_round_trip() {
    let path = std::env::temp_dir().join(format!("tb4-{}.wdl", std::process::id()));
    tablebase_3::generate_four(1).unwrap().save(&path).unwrap();
    let tb = Tablebase::load(&path).unwrap();
    // Even with distances, the compressed file should beat the old WDL-only layout.
    let mut bytes = std::fs::read(&path).unwrap();
    assert!(bytes.len() < 47_534_088);
    *bytes.last_mut().unwrap() ^= 1;
    let replacement = path.with_extension("bad");
    std::fs::write(&replacement, bytes).unwrap();
    std::fs::rename(replacement, &path).unwrap();
    assert!(Tablebase::load(&path).is_err());
    std::fs::remove_file(path).unwrap();

    for (fen, expected) in [
        // Minor-piece mates and bishop square colors.
        ("7k/8/8/8/8/8/8/KBN5 w - - 0 1", Win),
        ("7k/8/8/8/8/8/8/KNN5 w - - 0 1", Draw),
        ("7k/8/8/8/8/8/8/KBB5 w - - 0 1", Win),
        ("7k/8/8/8/8/8/8/KB1B4 w - - 0 1", Draw),
        // Promotion race and color reversal.
        ("7k/P7/8/8/8/8/6p1/K7 w - - 0 1", Win),
        ("k7/6P1/8/8/8/8/p7/7K b - - 0 1", Win),
        // The same placement changes from loss to win with en passant.
        ("8/8/8/8/2pP4/8/8/K5k1 b - - 0 1", Loss),
        ("8/8/8/8/2pP4/8/8/K5k1 b - d3 0 1", Win),
        ("8/8/8/8/Pp6/8/8/K3k3 b - a3 0 1", Draw),
        // Smaller tables remain available in the combined file.
        ("7k/P7/8/8/8/8/8/7K w - - 0 1", Win),
    ] {
        let pos = fen
            .parse::<Fen>()
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        assert_eq!(tb.probe_wdl(&pos), Ok(expected), "{fen}");
    }

    for (fen, expected) in [
        ("k7/1Q6/2K5/8/8/8/8/8 b - - 0 1", -1),
        ("k7/2Q5/2K5/8/8/8/8/8 b - - 0 1", 0),
        ("7k/P7/8/8/8/8/8/7K w - - 0 1", 1),
        ("7k/8/8/8/8/8/p7/7K b - - 0 1", 1),
        // Opposition and its color/file reflection. No pawn DTZ on disk.
        ("8/8/4k3/8/4K3/4P3/8/8 b - - 0 1", -8),
        ("8/8/3p4/3k4/8/3K4/8/8 w - - 0 1", -8),
        ("8/8/8/8/2pP4/8/8/K5k1 b - d3 0 1", 1),
        // ...Ke8 blocks promotion. Qf5 forces ...Kxe7 on ply three.
        ("3k4/4P3/8/8/8/7Q/8/6K1 b - - 0 1", -3),
    ] {
        let pos = fen
            .parse::<Fen>()
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        assert_eq!(tb.probe_dtz(&pos), Some(expected), "{fen}");
    }
}
