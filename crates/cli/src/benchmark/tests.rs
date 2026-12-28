use super::*;
use crate::positions::sample;
use fastrand::Rng;
use shakmaty::{CastlingMode, EnPassantMode, Position, fen::Fen};
use std::collections::BTreeSet;
// Some UCI tests require an exact four-piece cut-off. Extract just that
// fixture from the installed family instead of keeping a fourth archive.
struct FourMan {
    path: std::path::PathBuf,
    temporary: bool,
}
impl FourMan {
    fn open() -> Result<Self> {
        use tablebase_probe::{Tablebase, format, material::Material};
        let dir = crate::workspace_root().join("data/tablebase");
        let file = dir.join("4man.wdl");
        if file.exists() {
            return Ok(Self {
                path: file,
                temporary: false,
            });
        }
        let path = std::env::temp_dir().join(format!("four-{}.wdl", fastrand::u64(..)));
        let tb = Tablebase::load(crate::installed_archive(&dir))?;
        let mut writer = format::Writer::new(File::create_new(&path)?)?;
        let fixture = Self {
            path,
            temporary: true,
        };
        let keys: BTreeSet<_> = Material::<2>::classes()
            .into_iter()
            .map(|m| m.key())
            .collect();
        for stream in tb.streams() {
            for r in format::records(stream) {
                let r = r?;
                if r.kind == format::Kind::Slider || keys.contains(&r.key) {
                    writer.append(&stream[r.whole])?
                }
            }
        }
        writer.finish()?;
        Ok(fixture)
    }
}
impl Drop for FourMan {
    fn drop(&mut self) {
        if self.temporary {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

#[test]
#[ignore = "requires mise run benchmark-setup"]
fn trace_includes_misses_and_resets_between_games() -> Result<()> {
    let fixture = FourMan::open()?;
    let path = fixture.path.clone();
    let mut engine = Engine::start(&default_binary(), Some(&path), Mode::Trace)?;
    let fen = "7k/8/8/8/8/8/p2K4/R5r1 w - - 0 1";
    let pos = fen
        .parse::<Fen>()?
        .into_position::<Chess>(CastlingMode::Standard)?;
    engine.choose(&pos, &format!("position fen {fen}"), "go nodes 1000")?;
    engine.send("tb3coverage")?;
    let keys = engine.until("tb3coverage")?;
    assert!(keys.split_whitespace().any(|s| s == "w:KRPvKR"));
    assert!(keys.split_whitespace().any(|s| s == "d:KRPvKR"));
    assert!(keys.split_whitespace().any(|s| s == "w:KRvKR"));
    engine.send("tb3coverage")?;
    assert_eq!(engine.until("tb3coverage")?, "");
    Ok(())
}

#[test]
#[ignore = "requires Stockfish and the five-piece tables"]
fn trace_repeats_dependencies_after_cached_answers() -> Result<()> {
    let path = crate::installed_archive(&crate::workspace_root().join("data/tablebase"));
    let mut engine = Engine::start(&default_binary(), Some(&path), Mode::Trace)?;
    engine.send("position fen 7k/8/r7/8/8/4K3/1P6/R7 w - - 0 1")?;
    for _ in 0..2 {
        for _ in 0..2 {
            engine.send("d")?;
            assert_eq!(engine.until("Tablebases DTZ:")?.trim(), "1 (Success)");
        }
        // Rxa6 wins immediately and probes the four-piece child.
        assert!(engine.coverage()?.iter().any(|k| k == "i:KRPvK"));
    }
    Ok(())
}

#[test]
#[ignore = "requires mise run benchmark-setup"]
fn coverage_cannot_rank_a_forced_capture_above_the_table_limit() -> Result<()> {
    // Kxa2 is forced. Every child of this five-piece root is covered by
    // four pieces, but Stockfish normally searches the root unaided.
    let fixture = FourMan::open()?;
    let path = fixture.path.clone();
    let fen = "8/5pp1/8/8/8/8/r1k5/K7 w - - 0 1";
    let pos = fen
        .parse::<Fen>()?
        .into_position::<Chess>(CastlingMode::Standard)?;
    let search = |mode| -> Result<_> {
        let mut engine = Engine::start(&default_binary(), Some(&path), mode)?;
        let mv = engine.choose(&pos, &format!("position fen {fen}"), "go nodes 8192")?;
        if mode == Mode::Trace {
            assert!(engine.coverage()?.iter().any(|k| k == "w:KRPPvK"));
        }
        Ok((mv, engine.last_nodes, engine.last_hits))
    };
    let native = search(Mode::Native)?;
    assert_eq!(native, search(Mode::Trace)?);
    assert_eq!(native, search(Mode::Plain)?);
    Ok(())
}

#[test]
#[ignore = "requires mise run benchmark-setup"]
fn trace_preserves_search_results() -> Result<()> {
    let fixture = FourMan::open()?;
    let path = fixture.path.clone();
    let starts = select(
        read_book(
            &crate::workspace_root().join(BOOK),
            None,
            Default::default(),
        )?,
        42,
        0,
        8,
    )?;
    let search = |mode| -> Result<_> {
        let mut engine = Engine::start(&default_binary(), Some(&path), mode)?;
        let mut results = Vec::new();
        for pos in &starts {
            engine.new_game()?;
            let fen = Fen::from_position(pos, EnPassantMode::Legal);
            let mv = engine.choose(pos, &format!("position fen {fen}"), "go depth 8")?;
            results.push((mv, engine.last_nodes, engine.last_hits));
        }
        Ok(results)
    };
    let native = search(Mode::Native)?;
    assert_eq!(native, search(Mode::Plain)?);
    assert_eq!(native, search(Mode::Trace)?);
    Ok(())
}

#[test]
#[ignore = "requires mise run benchmark-setup"]
fn probes_agree_with_rust() -> Result<()> {
    use tablebase_probe::{Tablebase, Wdl};
    let dir = crate::workspace_root().join("data/tablebase");
    let path = crate::installed_archive(&dir);
    let tb = Tablebase::load(&path)?;
    let mut engine = Engine::start(&default_binary(), Some(&path), Mode::Native)?;
    let mut check = |pos: Chess| -> Result<()> {
        let fen = Fen::from_position(&pos, EnPassantMode::Legal);
        engine.send(&format!("position fen {fen}"))?;
        engine.send("d")?;
        let reply = engine.until("Tablebases WDL:")?;
        let expected = match tb.probe_wdl(&pos) {
            Ok(Wdl::Loss) => "Loss (Success)",
            Ok(Wdl::Draw) => "Draw (Success)",
            Ok(Wdl::Win) => "Win (Success)",
            Err(_) if pos.board().occupied().count() == 6 => "Draw (Failed)",
            Err(err) => return Err(err.into()),
        };
        assert_eq!(reply.trim(), expected, "{fen}");
        assert_eq!(
            engine.until("Tablebases DTZ:")?.trim(),
            tb.probe_dtz(&pos)
                .map_or_else(|| "0 (Failed)".into(), |d| format!("{d} (Success)")),
            "{fen}"
        );
        Ok(())
    };
    let mut rng = Rng::with_seed(42);
    for mut pieces in tb.material_classes() {
        for _ in 0..32 {
            check(sample(&mut rng, &pieces))?;
            for piece in &mut pieces {
                piece.color = !piece.color;
            }
        }
    }
    for ep in ["d3", "-"] {
        let fen = format!("8/8/8/8/2pP4/8/8/K5k1 b - {ep} 0 1");
        check(fen.parse::<Fen>()?.into_position(CastlingMode::Standard)?)?;
    }
    // In this six-piece ending both rook moves preserve WDL at a reset
    // clock. Only Rh8 keeps the next reset within the 85 remaining plies.
    let mut partial_dtz = false;
    tb.visit_payloads(|name, _, dtz| partial_dtz |= name == "KRPvKBP" && dtz.is_some());
    if partial_dtz {
        for (fen, distance) in [
            ("1B5r/6p1/6k1/8/8/7P/6K1/8 w - - 15 53", -84),
            ("1B6/6p1/6k1/6r1/8/7P/6K1/8 w - - 15 53", -86),
        ] {
            let pos = fen.parse::<Fen>()?.into_position(CastlingMode::Standard)?;
            assert_eq!(tb.probe_wdl(&pos), Ok(Wdl::Loss));
            assert_eq!(tb.probe_dtz(&pos), Some(distance));
            check(pos)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires mise run benchmark-setup"]
fn probes_inside_search() -> Result<()> {
    let fixture = FourMan::open()?;
    let path = fixture.path.clone();
    let fen = "7k/8/8/8/8/8/p2K4/R5r1 w - - 0 1";
    let pos = fen
        .parse::<Fen>()?
        .into_position::<Chess>(CastlingMode::Standard)?;
    for option in [None, Some(path.as_path())] {
        let mut engine = Engine::start(&default_binary(), option, Mode::Native)?;
        engine.new_game()?;
        engine.choose(&pos, &format!("position fen {fen}"), "go nodes 1000")?;
        assert_eq!(engine.interior_hits > 0, option.is_some());
    }
    Ok(())
}
