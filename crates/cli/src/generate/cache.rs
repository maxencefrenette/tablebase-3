//! Content-addressed intermediate results. Executable identity deliberately
//! invalidates even unversioned changes to the solver or packet layout.
use std::{
    fs,
    io::{self, Write},
    path::Path,
};

pub struct Cache<'a> {
    dir: &'a Path,
    version: blake3::Hash,
    fresh: bool,
}
impl<'a> Cache<'a> {
    pub fn new(dir: &'a Path, fresh: bool) -> io::Result<Self> {
        fs::create_dir_all(dir)?;
        let version = blake3::Hasher::new()
            .update_reader(fs::File::open(std::env::current_exe()?)?)?
            .finalize();
        Ok(Self {
            dir,
            version,
            fresh,
        })
    }
    pub fn get(
        &self,
        label: &str,
        key: blake3::Hash,
        solve: impl FnOnce() -> io::Result<Vec<u8>>,
    ) -> io::Result<Vec<u8>> {
        let key = blake3::keyed_hash(self.version.as_bytes(), key.as_bytes());
        let path = self.dir.join(format!("{label}-{key}.bin"));
        if !self.fresh
            && let Ok(mut data) = fs::read(&path)
            && let Some((body, digest)) = data.split_last_chunk::<32>()
            && blake3::keyed_hash(key.as_bytes(), body).as_bytes() == digest
        {
            data.truncate(body.len());
            eprintln!("Reused {label}");
            return Ok(data);
        }
        let data = solve()?;
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        let mut f = fs::File::create(&tmp)?;
        f.write_all(&data)?;
        f.write_all(blake3::keyed_hash(key.as_bytes(), &data).as_bytes())?;
        f.sync_all()?;
        fs::rename(tmp, path)?;
        Ok(data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reuse_requires_matching_inputs_binary_and_checksum() -> io::Result<()> {
        let dir = std::env::temp_dir().join(format!("tb3-generation-{}", fastrand::u64(..)));
        fs::create_dir(&dir)?;
        let mut cache = Cache {
            dir: &dir,
            version: blake3::hash(b"one"),
            fresh: false,
        };
        let key = blake3::hash(b"inputs");
        cache.get("group", key, || Ok(vec![1]))?;
        assert_eq!(cache.get("group", key, || panic!("should hit"))?, [1]);
        fs::write(fs::read_dir(&dir)?.next().unwrap()?.path(), b"partial")?;
        assert_eq!(cache.get("group", key, || Ok(vec![2]))?, [2]);
        assert_eq!(
            cache.get("group", blake3::hash(b"changed"), || Ok(vec![3]))?,
            [3]
        );
        cache.version = blake3::hash(b"two");
        assert_eq!(cache.get("group", key, || Ok(vec![4]))?, [4]);
        cache.fresh = true;
        assert_eq!(cache.get("group", key, || Ok(vec![5]))?, [5]);
        fs::remove_dir_all(dir)
    }
}
