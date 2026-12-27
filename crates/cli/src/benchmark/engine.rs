//! Stockfish process lifetime, UCI protocol and search telemetry.
use super::Result;
use shakmaty::{Chess, Move, Position, uci::UciMove};
use std::{
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdout, Command, Stdio},
    time::{Duration, Instant},
};
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Mode {
    Native,
    Queries,
    #[cfg(test)]
    Plain,
    Trace,
}

pub(super) struct Engine {
    pub(super) mode: Mode,
    child: Child,
    output: BufReader<ChildStdout>,
    pub(super) cardinality: usize,
    pub(super) last_hits: u64,
    pub(super) last_wdl: f64,
    pub(super) last_nodes: u64,
    pub(super) nodes: u64,
    pub(super) interior_hits: u64,
    pub(super) total_hits: u64,
    pub(super) elapsed: Duration,
    pub(super) plies: u64,
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.send("quit");
        let _ = self.child.wait();
    }
}

impl Engine {
    pub(super) fn start(binary: &Path, table: Option<&Path>, mode: Mode) -> Result<Self> {
        if !binary.is_file() {
            return Err(format!(
                "missing engine {} (build with mise run stockfish)",
                binary.display()
            )
            .into());
        }
        let mut child = Command::new(binary)
            .env(
                "TB3_BENCHMARK",
                match mode {
                    Mode::Native => "",
                    Mode::Queries => "queries",
                    #[cfg(test)]
                    Mode::Plain => "plain",
                    Mode::Trace => "trace",
                },
            )
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let output = BufReader::new(child.stdout.take().unwrap());
        let mut engine = Self {
            mode,
            child,
            output,
            cardinality: 0,
            last_hits: 0,
            last_wdl: 0.0,
            last_nodes: 0,
            nodes: 0,
            interior_hits: 0,
            total_hits: 0,
            elapsed: Duration::ZERO,
            plies: 0,
        };
        engine.send("uci")?;
        engine.until("id name ")?;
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
        if (engine.cardinality != 0) != table.is_some() {
            return Err("failed to activate the tablebase in Stockfish".into());
        }
        if !matches!(mode, Mode::Native | Mode::Queries) && engine.cardinality != 7 {
            return Err(
                "rebuild Stockfish with mise run stockfish for seven-piece benchmark probes".into(),
            );
        }
        Ok(engine)
    }

    pub(super) fn send(&mut self, cmd: &str) -> Result<()> {
        writeln!(self.child.stdin.as_mut().unwrap(), "{cmd}")?;
        Ok(())
    }

    pub(super) fn until(&mut self, prefix: &str) -> Result<String> {
        let mut line = String::new();
        loop {
            line.clear();
            if self.output.read_line(&mut line)? == 0 {
                return Err("Stockfish exited unexpectedly".into());
            }
            if let Some(count) = line.strip_prefix("info string tb3 cardinality ") {
                self.cardinality = count.trim().parse()?;
            }
            if line.starts_with("Unknown command")
                || line.starts_with("info string ERROR:")
                || line.starts_with("No such option:")
            {
                return Err(line.trim().to_owned().into());
            }
            // Only the last iteration's counters apply to this search.
            for (field, target) in [
                (" tbhits ", &mut self.last_hits),
                (" nodes ", &mut self.last_nodes),
            ] {
                if let Some((_, tail)) = line.split_once(field) {
                    *target = tail
                        .split_whitespace()
                        .next()
                        .ok_or("missing UCI counter")?
                        .parse()?;
                }
            }
            if let Some((_, tail)) = line.split_once(" wdl ") {
                let mut values = tail.split_whitespace();
                let w: f64 = values.next().ok_or("missing UCI wins")?.parse()?;
                let l: f64 = values.nth(1).ok_or("missing UCI losses")?.parse()?;
                self.last_wdl = (w - l) / 1000.0;
            }
            if let Some(value) = line.trim_end().strip_prefix(prefix) {
                return Ok(value.to_owned());
            }
        }
    }

    pub(super) fn new_game(&mut self) -> Result<()> {
        self.last_wdl = 0.0;
        self.send("ucinewgame")?;
        self.send("isready")?;
        self.until("readyok")?;
        Ok(())
    }

    pub(super) fn coverage(&mut self) -> Result<Vec<String>> {
        self.send("tb3coverage")?;
        Ok(self
            .until("tb3coverage")?
            .split_whitespace()
            .map(str::to_owned)
            .collect())
    }

    pub(super) fn choose(&mut self, pos: &Chess, history: &str, go: &str) -> Result<Move> {
        self.last_hits = 0;
        self.last_wdl = 0.0;
        self.last_nodes = 0;
        self.send(history)?;
        let start = Instant::now();
        self.send(go)?;
        let reply = self.until("bestmove ")?;
        self.elapsed += start.elapsed();
        self.plies += 1;
        self.nodes += self.last_nodes;
        self.total_hits += self.last_hits;
        if pos.board().occupied().count() > self.cardinality {
            self.interior_hits += self.last_hits;
        }
        if self.cardinality == 0 && self.last_hits != 0 {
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

pub(super) fn default_binary() -> PathBuf {
    crate::workspace_root().join("stockfish/src/stockfish")
}
