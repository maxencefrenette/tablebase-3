use super::*;
use flate2::read::MultiGzDecoder;
use pgn_reader::{RawTag, Reader, SanPlus, Visitor};
use shakmaty::{CastlingMode, fen::Fen};
use std::{
    io::Read,
    ops::ControlFlow::{self, Break, Continue},
    process::Command,
    thread,
};

pub(super) const REV: &str = "809182e12465b75df6b62a1515eb0b4c32288603";
const DATASET: &str = "official-stockfish/fishtest_pgns";

struct First;
impl Visitor for First {
    type Tags = Chess;
    type Movetext = Chess;
    type Output = Result<Option<Row>>;
    fn begin_tags(&mut self) -> ControlFlow<Self::Output, Chess> {
        Continue(Chess::default())
    }
    fn tag(
        &mut self,
        pos: &mut Chess,
        name: &[u8],
        value: RawTag<'_>,
    ) -> ControlFlow<Self::Output> {
        if name == b"FEN" {
            match Fen::from_ascii(value.as_bytes())
                .map_err(|e| e.to_string())
                .and_then(|p| {
                    p.into_position(CastlingMode::Standard)
                        .map_err(|e| e.to_string())
                }) {
                Ok(p) => *pos = p,
                Err(e) => return Break(Err(e.into())),
            }
        }
        Continue(())
    }
    fn begin_movetext(&mut self, pos: Chess) -> ControlFlow<Self::Output, Chess> {
        match pos.board().occupied().count() {
            0..PIECES => Break(Ok(None)),
            PIECES => Break(Ok(first(&pos))),
            _ => Continue(pos),
        }
    }
    fn san(&mut self, pos: &mut Chess, san: SanPlus) -> ControlFlow<Self::Output> {
        let m = match san.san.to_move(pos) {
            Ok(m) => m,
            Err(e) => return Break(Err(format!("illegal PGN move {san}: {e}").into())),
        };
        pos.play_unchecked(m);
        if pos.board().occupied().count() == PIECES {
            Break(Ok(first(pos)))
        } else {
            Continue(())
        }
    }
    fn end_game(&mut self, _: Chess) -> Self::Output {
        Ok(None)
    }
}
fn first(pos: &Chess) -> Option<Row> {
    (!pos.is_game_over() && pos.halfmoves() < 100).then(|| Row::pack(pos))
}

fn download(url: &str, dest: &Path) -> Result<()> {
    let status = Command::new("curl")
        .args([
            "-fsSL",
            "--retry",
            "5",
            "--connect-timeout",
            "20",
            "--max-time",
            "600",
            "-o",
        ])
        .arg(dest)
        .arg(url)
        .status()?;
    if !status.success() {
        return Err(format!("download failed: {url}").into());
    }
    Ok(())
}

fn parse(input: impl Read) -> Result<Vec<Row>> {
    let mut reader = Reader::new(input);
    let mut rows = Vec::new();
    let mut games = 0;
    while let Some(result) = reader.read_game(&mut First)? {
        games += 1;
        if let Some(row) = result.map_err(|e| format!("game {games}: {e}"))? {
            rows.push(row);
        }
    }
    Ok(rows)
}

fn extract(dir: &Path, name: &str) -> Result<Vec<Row>> {
    let file = dir.join(name.rsplit('/').next().unwrap());
    let cache = file.with_extension("parquet");
    if cache.is_file() {
        return storage::checkpoint(&cache);
    }
    download(
        &format!("https://huggingface.co/datasets/{DATASET}/resolve/{REV}/{name}"),
        &file,
    )?;
    let rows = parse(MultiGzDecoder::new(fs::File::open(&file)?))?;
    fs::remove_file(&file)?;
    let temp = file.with_extension("tmp");
    if temp.try_exists()? {
        fs::remove_file(&temp)?;
    }
    storage::save(&temp, &rows, 1)?;
    fs::rename(temp, cache)?;
    Ok(rows)
}

pub(super) fn collect(work: &Path, count: usize, jobs: usize) -> Result<Vec<Row>> {
    let info = work.join("source.json");
    download(
        &format!("https://huggingface.co/api/datasets/{DATASET}/revision/{REV}"),
        &info,
    )?;
    let meta: serde_json::Value = serde_json::from_slice(&fs::read(info)?)?;
    if meta["sha"] != REV {
        return Err("unexpected source revision".into());
    }
    let mut names: Vec<_> = meta["siblings"]
        .as_array()
        .ok_or("missing files")?
        .iter()
        .filter_map(|v| v["rfilename"].as_str())
        .filter(|n| n.ends_with(".pgn.gz") && n.starts_with("26-"))
        .collect();
    // Avoid chronological bias. Consume completed jobs in this same order
    // regardless of worker count. A repeated position retains its weight.
    names.sort_by_cached_key(|s| *blake3::hash(s.as_bytes()).as_bytes());
    let mut rows = Vec::with_capacity(count);
    for batch in names.chunks(jobs) {
        thread::scope(|scope| -> Result<()> {
            let jobs: Vec<_> = batch
                .iter()
                .map(|&name| {
                    scope.spawn(move || extract(work, name).map_err(|e| format!("{name}: {e}")))
                })
                .collect();
            for job in jobs {
                let part = job.join().unwrap()?;
                rows.extend(part.into_iter().take(count - rows.len()));
                eprintln!("{} / {count} positions", rows.len());
                if rows.len() == count {
                    break;
                }
            }
            Ok(())
        })?;
        if rows.len() == count {
            return Ok(rows);
        }
    }
    Err(format!("only {} positions available", rows.len()).into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_capture_to_ten_keeps_duplicates_and_stops() -> Result<()> {
        let game = r#"[Event "test"]
[SetUp "1"]
[FEN "4k2r/ppppp3/8/8/8/8/1PPP4/R3K3 w Qk - 0 1"]

1. Rxa7 {+0.04/20 1s} (1. Ra6) Rh1+ 2. Ke2 Re1+ 3. Kxe1 d6 *

"#;
        let rows = parse(format!("{game}{game}[Event \"short\"]\n\n1. e4 e5 *\n").as_bytes())?;
        let expected: Chess = "4k3/Rpppp3/8/8/8/8/1PPP4/4K3 b - - 0 3"
            .parse::<Fen>()?
            .into_position(CastlingMode::Standard)?;
        assert_eq!(rows, vec![Row::pack(&expected); 2]);
        Ok(())
    }
}
