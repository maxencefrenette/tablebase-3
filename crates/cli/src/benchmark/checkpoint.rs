//! Append only complete pairs. A torn final line is never a committed pair.
use super::{Game, Result, cache};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, Write},
    path::PathBuf,
};

#[derive(Serialize, Deserialize, PartialEq, Debug)]
pub(super) struct Header {
    pub args: Vec<String>,
    pub version: String,
    pub engine: String,
    pub book: String,
    pub database: String,
    pub baseline: Option<String>,
    pub incumbent: Option<String>,
    pub settings: cache::Settings,
}
#[derive(Serialize, Deserialize)]
struct Pair {
    id: usize,
    games: [Game; 2],
    reference: [Option<Game>; 2],
}
fn write_line(out: &mut File, v: &impl Serialize) -> Result<()> {
    let bytes = serde_json::to_vec(v)?;
    writeln!(
        out,
        "{} {}",
        blake3::hash(&bytes),
        std::str::from_utf8(&bytes)?
    )?;
    out.sync_data()?;
    Ok(())
}
fn decode<T: DeserializeOwned>(line: &str) -> Result<T> {
    let (hash, json) = line
        .strip_suffix('\n')
        .and_then(|s| s.split_once(' '))
        .ok_or("invalid checkpoint")?;
    if hash != blake3::hash(json.as_bytes()).to_hex().as_str() {
        return Err("checkpoint checksum mismatch".into());
    }
    Ok(serde_json::from_str(json)?)
}
pub(super) struct Journal {
    path: PathBuf,
    file: File,
}
impl Journal {
    pub fn open(name: &str, resume: bool) -> Result<Self> {
        let path = cache::path(name)?.with_extension("partial");
        fs::create_dir_all(cache::directory())?;
        let file = OpenOptions::new()
            .read(true)
            .append(true)
            .create_new(!resume)
            .open(&path)
            .map_err(|e| {
                format!(
                    "cannot open {} ({e}), use --resume NAME for unfinished runs",
                    path.display()
                )
            })?;
        file.try_lock().map_err(|_| "benchmark already running")?;
        Ok(Self { path, file })
    }
    pub fn header(&self) -> Result<Header> {
        let mut line = String::new();
        BufReader::new(File::open(&self.path)?).read_line(&mut line)?;
        decode(&line)
    }
    pub fn start(&mut self, header: &Header) -> Result<()> {
        write_line(&mut self.file, header)
    }
    pub fn restore(
        &mut self,
        header: &Header,
        selected: &[bool],
        games: &mut [Option<Game>],
        refs: &mut [Option<Game>],
    ) -> Result<()> {
        let mut input = BufReader::new(File::open(&self.path)?);
        let mut line = String::new();
        let mut good = input.read_line(&mut line)? as u64;
        if decode::<Header>(&line)? != *header {
            return Err(
                "checkpoint inputs changed (engine, book, selection, tables or protocol)".into(),
            );
        }
        loop {
            let mut bytes = Vec::new();
            let n = input.read_until(b'\n', &mut bytes)?;
            if n == 0 {
                break;
            }
            if bytes.last() != Some(&b'\n') {
                self.file.set_len(good)?;
                break;
            }
            let pair: Pair = decode(std::str::from_utf8(&bytes)?)?;
            let i = pair.id;
            if !i.is_multiple_of(2)
                || !selected.get(i).copied().unwrap_or(false)
                || games[i].is_some()
                || pair.games.iter().any(|g| g.points > 2)
                || pair
                    .reference
                    .iter()
                    .any(|r| r.is_some() != header.incumbent.is_some())
            {
                return Err("invalid checkpoint pair".into());
            }
            for (j, (game, r)) in pair.games.into_iter().zip(pair.reference).enumerate() {
                games[i + j] = Some(game);
                refs[i + j] = r;
            }
            good += n as u64;
        }
        Ok(())
    }
    pub fn record(
        &mut self,
        id: usize,
        games: &[Option<Game>],
        refs: &[Option<Game>],
    ) -> Result<()> {
        let i = id & !1;
        if let [Some(a), Some(b)] = &games[i..i + 2] {
            write_line(
                &mut self.file,
                &Pair {
                    id: i,
                    games: [a.clone(), b.clone()],
                    reference: [refs[i].clone(), refs[i + 1].clone()],
                },
            )?;
        }
        Ok(())
    }
    pub fn finish(self) -> Result<()> {
        fs::remove_file(self.path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn restore_only_intact_pairs_from_identical_inputs() -> Result<()> {
        let path = std::env::temp_dir().join(format!("tb3-{}.partial", fastrand::u64(..)));
        let file = File::create_new(&path)?;
        let mut j = Journal { file, path };
        let mut h = Header {
            args: vec![],
            version: cache::VERSION.into(),
            engine: "engine".into(),
            book: "book".into(),
            database: "archive".into(),
            baseline: None,
            incumbent: None,
            settings: Default::default(),
        };
        j.start(&h)?;
        let mut g = [Some(Game::default()), None];
        let mut refs = [None, None];
        j.record(0, &g, &refs)?;
        g[1] = Some(Game::default());
        j.record(1, &g, &refs)?;
        let len = j.file.metadata()?.len();
        j.file.write_all(b"incomplete")?;
        let mut restored = [None, None];
        h.database.push('x');
        assert!(
            j.restore(&h, &[true, true], &mut restored, &mut refs)
                .is_err()
        );
        h.database.pop();
        j.restore(&h, &[true, true], &mut restored, &mut refs)?;
        assert_eq!(j.file.metadata()?.len(), len);
        assert!(restored.iter().all(Option::is_some));
        j.record(1, &g, &refs)?;
        assert!(
            j.restore(&h, &[true, true], &mut [None, None], &mut refs)
                .is_err()
        );
        j.finish()
    }
}
