//! Paired endgame matches between two instances of the same Stockfish build.
use crate::benchmark::sample;
use fastrand::Rng;
use shakmaty::{
    Chess,
    Color::{self, Black, White},
    EnPassantMode, Move, Position,
    Role::{Bishop, King, Knight, Pawn, Queen, Rook},
    fen::Fen,
    uci::UciMove,
};
use std::{
    error::Error,
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Child, ChildStdout, Command, Stdio},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const HELP: &str =
    "usage: tablebase-3 benchmark elo [--nodes 100] [--pairs 1000] [--pieces 5|6] [--seed 42]
Build with mise run stockfish and generate the tables first. Both sides have a king
and the same random piece (P/N/B/R/Q). White has an extra pawn, as does Black
with --pieces 6. Play both colors from each start. Only one engine loads our WDL.";

struct Engine {
    child: Child,
    output: BufReader<ChildStdout>,
    loaded: bool,
    last_hits: u64,
    interior_hits: u64,
    total_hits: u64,
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.send("quit");
        let _ = self.child.wait();
    }
}

impl Engine {
    fn start(table: Option<&Path>) -> Result<Self> {
        let binary = Path::new(env!("CARGO_MANIFEST_DIR")).join("stockfish/src/stockfish");
        if !binary.is_file() {
            return Err("build the local engine with mise run stockfish".into());
        }
        let mut child = Command::new(binary)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let output = BufReader::new(child.stdout.take().unwrap());
        let mut engine = Self {
            child,
            output,
            loaded: false,
            last_hits: 0,
            interior_hits: 0,
            total_hits: 0,
        };
        engine.send("uci")?;
        let name = engine.until("id name ")?;
        engine.until("uciok")?;
        for (option, value) in [("Threads", 1), ("Hash", 4)] {
            engine.send(&format!("setoption name {option} value {value}"))?;
        }
        if let Some(path) = table {
            engine.send(&format!(
                "setoption name SyzygyPath value tb3:{}",
                path.display()
            ))?;
        }
        engine.send("isready")?;
        engine.until("readyok")?;
        if engine.loaded != table.is_some() {
            return Err("failed to activate the four-man WDL file in Stockfish".into());
        }
        eprintln!(
            "{name} | 1 thread, 4 MiB hash | Rust WDL {}",
            if engine.loaded { "on" } else { "off" }
        );
        Ok(engine)
    }

    fn send(&mut self, cmd: &str) -> Result<()> {
        writeln!(self.child.stdin.as_mut().unwrap(), "{cmd}")?;
        Ok(())
    }

    fn until(&mut self, prefix: &str) -> Result<String> {
        let mut line = String::new();
        loop {
            line.clear();
            if self.output.read_line(&mut line)? == 0 {
                return Err("Stockfish exited unexpectedly".into());
            }
            if line.trim_end() == "info string tb3 cardinality 4" {
                self.loaded = true;
            }
            // UCI reports cumulative hits for this search at each iteration.
            if let Some((_, tail)) = line.split_once(" tbhits ") {
                self.last_hits = tail
                    .split_whitespace()
                    .next()
                    .ok_or("missing tbhits")?
                    .parse()?;
            }
            if let Some(value) = line.trim_end().strip_prefix(prefix) {
                return Ok(value.to_owned());
            }
        }
    }

    fn new_game(&mut self) -> Result<()> {
        self.send("ucinewgame")?;
        self.send("isready")?;
        self.until("readyok")?;
        Ok(())
    }

    fn choose(&mut self, pos: &Chess, history: &str, nodes: u64) -> Result<Move> {
        self.last_hits = 0;
        self.send(history)?;
        self.send(&format!("go nodes {nodes}"))?;
        let reply = self.until("bestmove ")?;
        self.total_hits += self.last_hits;
        if pos.board().occupied().count() > 4 {
            self.interior_hits += self.last_hits;
        }
        if !self.loaded && self.last_hits != 0 {
            return Err("unexpected tablebase hits in control".into());
        }
        let m = reply
            .split_whitespace()
            .next()
            .ok_or("empty bestmove")?
            .parse::<UciMove>()?
            .to_move(pos)?;
        Ok(m)
    }
}

fn starting_position(rng: &mut Rng, count: usize) -> Chess {
    let role = [Pawn, Knight, Bishop, Rook, Queen][rng.usize(..5)];
    let pieces = [
        King.of(White),
        King.of(Black),
        role.of(White),
        role.of(Black),
        Pawn.of(White),
        Pawn.of(Black),
    ];
    loop {
        let pos = sample(rng, &pieces[..count]);
        if !pos.is_game_over() {
            return pos;
        }
    }
}

// Return half-points for the assisted side. Never adjudicate a game using WDL.
fn play(engines: &mut [Engine; 2], mut pos: Chess, assisted: Color, nodes: u64) -> Result<usize> {
    for engine in &mut *engines {
        engine.new_game()?;
    }
    let mut history = format!(
        "position fen {} moves",
        Fen::from_position(&pos, EnPassantMode::Legal)
    );
    let mut seen = Vec::new();
    loop {
        if pos.is_game_over() {
            return Ok(match pos.outcome().winner() {
                Some(winner) if winner == assisted => 2,
                Some(_) => 0,
                None => 1,
            });
        }
        if pos.halfmoves() == 0 {
            seen.clear();
        }
        if pos.halfmoves() >= 100 || seen.iter().filter(|&p| p == &pos).count() >= 2 {
            return Ok(1);
        }
        seen.push(pos.clone());
        let enabled = pos.turn() == assisted;
        let m = engines[usize::from(enabled)].choose(&pos, &history, nodes)?;
        history.push_str(&format!(" {}", UciMove::from_standard(m)));
        pos.play_unchecked(m);
    }
}

fn elo(score: f64) -> f64 {
    400.0 * (score / (1.0 - score)).log10()
}

// Resample whole starting positions so the two colors stay paired.
fn report(results: [usize; 3], pairs: &[usize]) {
    let score = pairs.iter().sum::<usize>() as f64 / (4 * pairs.len()) as f64;
    let [losses, draws, wins] = results;
    println!(
        "Assisted W/D/L {wins}/{draws}/{losses} | score {:.2}% | endgame Elo {:+.1}",
        score * 100.0,
        elo(score)
    );
    if pairs.iter().all(|&p| p == pairs[0]) {
        println!("No variation between pairs; confidence interval unavailable.");
        return;
    }
    let mut rng = Rng::with_seed(123);
    let mut totals = Vec::with_capacity(10000);
    for _ in 0..10000 {
        totals.push(
            (0..pairs.len())
                .map(|_| pairs[rng.usize(..pairs.len())])
                .sum::<usize>(),
        );
    }
    totals.sort_unstable();
    let bound = |i: usize| elo(totals[i] as f64 / (4 * pairs.len()) as f64);
    println!(
        "95% paired bootstrap interval [{:+.1}, {:+.1}] Elo",
        bound(250),
        bound(9749)
    );
}

pub fn run(args: &[String], path: &Path) -> Result<()> {
    let (mut nodes, mut pairs, mut seed) = (100u64, 1000usize, 42u64);
    let mut pieces = 5;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--pieces" => pieces = args.next().ok_or(HELP)?.parse()?,
            "--nodes" => nodes = args.next().ok_or(HELP)?.parse()?,
            "--pairs" => pairs = args.next().ok_or(HELP)?.parse()?,
            "--seed" => seed = args.next().ok_or(HELP)?.parse()?,
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            _ => return Err(HELP.into()),
        }
    }
    if nodes == 0 || pairs == 0 {
        return Err("nodes and pairs must be positive".into());
    }
    if !matches!(pieces, 5 | 6) {
        return Err(HELP.into());
    }
    let mut engines = [Engine::start(None)?, Engine::start(Some(path))?];
    println!("{pairs} pairs | {nodes} nodes/move | seed {seed} | {pieces}-man starts");
    let mut rng = Rng::with_seed(seed);
    let mut results = [0; 3];
    let mut scores = vec![];
    for i in 1..=pairs {
        let start = starting_position(&mut rng, pieces);
        let mut score = 0;
        for side in [White, Black] {
            let points = play(&mut engines, start.clone(), side, nodes)?;
            results[points] += 1;
            score += points;
        }
        scores.push(score);
        if i % 100 == 0 {
            eprintln!("{i}/{pairs} pairs complete");
        }
    }
    println!(
        "UCI tbhits {} assisted, {} control | {} assisted hits from roots above four pieces",
        engines[1].total_hits, engines[0].total_hits, engines[1].interior_hits
    );
    report(results, &scores);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::CastlingMode;

    #[test]
    fn elo_scale() {
        assert_eq!(elo(0.5), 0.0);
        assert!((elo(0.75) - 190.849).abs() < 0.001);
        assert!((elo(0.25) + elo(0.75)).abs() < 1e-10);
    }

    #[test]
    #[ignore = "requires mise run stockfish and data/4man.wdl"]
    fn probes_agree_with_rust() -> Result<()> {
        use tablebase_probe::{Tablebase, Wdl};
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/4man.wdl");
        let tb = Tablebase::load(&path)?;
        let mut engine = Engine::start(Some(&path))?;
        let mut check = |pos: Chess| -> Result<()> {
            let fen = Fen::from_position(&pos, EnPassantMode::Legal);
            engine.send(&format!("position fen {fen}"))?;
            engine.send("d")?;
            let reply = engine.until("Tablebases WDL:")?;
            let expected = match tb.probe(&pos)? {
                Wdl::Loss => -2,
                Wdl::Draw => 0,
                Wdl::Win => 2,
            };
            assert_eq!(reply.trim(), format!("{expected} (1)"), "{fen}");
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
        Ok(())
    }

    #[test]
    #[ignore = "requires mise run stockfish and data/4man.wdl"]
    fn probes_inside_search() -> Result<()> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/4man.wdl");
        let fen = "7k/8/8/8/8/8/p2K4/R5r1 w - - 0 1";
        let pos = fen
            .parse::<Fen>()?
            .into_position::<Chess>(CastlingMode::Standard)?;
        for option in [None, Some(path.as_path())] {
            let mut engine = Engine::start(option)?;
            engine.new_game()?;
            engine.choose(&pos, &format!("position fen {fen}"), 1000)?;
            assert_eq!(engine.interior_hits > 0, option.is_some());
        }
        Ok(())
    }
}
