//! A flat archive and its optional incremental layers. The material key includes
//! arity. Record headers contain three little-endian u32s (key, kind, size).
//! The archive ends with a digest covering the headers and payloads.
use std::{
    io::{self, Write},
    ops::Range,
};
pub(crate) mod packet;
/// A tier is a prefix of these files. Other filenames are standalone archives.
pub const LAYERS: [&str; 3] = ["small.wdl", "medium.wdl", "large.wdl"];
/// Decimal storage budget for all installed layers together, including headers.
pub const LIMIT_GB: u64 = 2;
pub const LIMIT: u64 = LIMIT_GB * 1_000_000_000;

/// The two extension filenames are reserved. Their records depend on every
/// earlier layer, identified by a chain of BLAKE3 digests.
pub fn files(path: &std::path::Path) -> Vec<std::path::PathBuf> {
    match LAYERS
        .iter()
        .position(|name| path.file_name() == Some(name.as_ref()))
    {
        Some(i) => LAYERS[..=i]
            .iter()
            .map(|s| path.with_file_name(s))
            .collect(),
        None => vec![path.to_owned()],
    }
}

pub fn size(path: &std::path::Path) -> io::Result<u64> {
    files(path)
        .iter()
        .try_fold(0, |n, p| Ok(n + p.metadata()?.len()))
}

const EXTENSION: &[u8; 8] = b"TB3PLUS1";
const MAGIC: &[u8; 8] = b"TBCLASS1";
/// Version 1. Changing a discriminant or a material key requires a new magic.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum Kind {
    Slider = 1,
    Dense = 2,
    Outcomes = 3,
    Distances = 4,
    BareKing = 5,
    Slices = 6,
    Rows = 7,
    ZstdRows = 8,
    Nnue = 9,
    Sparse = 10,
}

impl TryFrom<u32> for Kind {
    type Error = io::Error;
    fn try_from(value: u32) -> io::Result<Self> {
        match value {
            1 => Ok(Self::Slider),
            2 => Ok(Self::Dense),
            3 => Ok(Self::Outcomes),
            4 => Ok(Self::Distances),
            5 => Ok(Self::BareKing),
            6 => Ok(Self::Slices),
            7 => Ok(Self::Rows),
            8 => Ok(Self::ZstdRows),
            9 => Ok(Self::Nnue),
            10 => Ok(Self::Sparse),
            _ => Err(invalid()),
        }
    }
}

pub const fn first_key(extras: usize) -> usize {
    (10usize.pow(extras as u32) - 1) / 9
}
const HEADER: usize = 12;
pub const OVERHEAD: usize = MAGIC.len() + blake3::OUT_LEN;
pub const LAYER_OVERHEAD: usize = OVERHEAD + blake3::OUT_LEN;

pub(crate) fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid material archive")
}

/// Stream records without retaining a second copy of the generated database.
pub struct Writer<W> {
    out: W,
    hash: blake3::Hasher,
}
impl<W: Write> Writer<W> {
    pub fn new(mut out: W) -> io::Result<Self> {
        out.write_all(MAGIC)?;
        Ok(Self {
            out,
            hash: blake3::Hasher::new(),
        })
    }
    /// Start an incremental layer bound to the preceding layer's digest.
    pub fn extend(mut out: W, parent: blake3::Hash) -> io::Result<Self> {
        out.write_all(EXTENSION)?;
        let mut writer = Self {
            out,
            hash: blake3::Hasher::new(),
        };
        writer.append(parent.as_bytes())?;
        Ok(writer)
    }
    pub fn digest(&self) -> blake3::Hash {
        self.hash.finalize()
    }
    pub fn append(&mut self, records: &[u8]) -> io::Result<()> {
        self.hash.update(records);
        self.out.write_all(records)
    }
    /// Copy unrelated records verbatim. A class may have separate WDL
    /// and DTZ records, or switch to a single combined record.
    pub fn replace<'a>(
        &mut self,
        streams: impl IntoIterator<Item = &'a [u8]>,
        key: usize,
        replacement: &[u8],
    ) -> io::Result<()> {
        let mut pending = Some(replacement);
        for data in streams {
            for r in records(data) {
                let r = r?;
                if r.key != key {
                    self.append(&data[r.whole])?;
                } else if let Some(section) = pending.take() {
                    self.append(section)?;
                }
            }
        }
        if let Some(section) = pending {
            self.append(section)?
        }
        Ok(())
    }
    pub fn finish(mut self) -> io::Result<()> {
        self.out.write_all(self.hash.finalize().as_bytes())
    }
}

pub fn record_header(key: usize, kind: Kind, size: usize) -> [u8; HEADER] {
    [
        u32::try_from(key).expect("material key too large"),
        kind as u32,
        u32::try_from(size).expect("record too large"),
    ]
    .map(u32::to_le_bytes)
    .as_flattened()
    .try_into()
    .unwrap()
}

pub fn record(key: usize, kind: Kind, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER + payload.len());
    out.extend(record_header(key, kind, payload.len()));
    out.extend_from_slice(payload);
    out
}

pub(crate) fn body(data: &[u8]) -> &[u8] {
    &data[MAGIC.len()..data.len() - blake3::OUT_LEN]
}

pub(crate) fn layer(
    data: &[u8],
    parent: Option<blake3::Hash>,
) -> io::Result<(usize, blake3::Hash)> {
    if let Some(prev) = parent {
        if data.len() < LAYER_OVERHEAD
            || !data.starts_with(EXTENSION)
            || !body(data).starts_with(prev.as_bytes())
            || blake3::hash(body(data)).as_bytes() != &data[data.len() - blake3::OUT_LEN..]
        {
            return Err(io::Error::other(
                "invalid incremental layer or mismatched parent",
            ));
        }
    } else {
        validate(data)?;
    }
    let skip = if parent.is_some() { blake3::OUT_LEN } else { 0 };
    Ok((
        skip,
        blake3::Hash::from_bytes(data[data.len() - blake3::OUT_LEN..].try_into().unwrap()),
    ))
}

pub(crate) fn validate(data: &[u8]) -> io::Result<()> {
    if data.len() < OVERHEAD
        || !data.starts_with(MAGIC)
        || blake3::hash(body(data)).as_bytes() != &data[data.len() - blake3::OUT_LEN..]
    {
        return Err(invalid());
    }
    Ok(())
}

/// Both ranges are relative to the archive body, excluding magic and digest.
pub struct Record {
    pub key: usize,
    pub kind: Kind,
    pub payload: Range<usize>,
    pub whole: Range<usize>,
}
impl Record {
    fn read(data: &[u8], start: usize) -> io::Result<Self> {
        let header = data[start..].get(..HEADER).ok_or_else(invalid)?;
        let word = |n: usize| u32::from_le_bytes(header[n..n + 4].try_into().unwrap());
        let key = word(0) as usize;
        let kind = Kind::try_from(word(4))?;
        let payload = start + HEADER;
        let end = payload
            .checked_add(word(8) as usize)
            .filter(|&n| n <= data.len())
            .ok_or_else(invalid)?;
        Ok(Self {
            key,
            kind,
            payload: payload..end,
            whole: start..end,
        })
    }
}

/// Iterate over the body of a validated archive or an in-memory record list.
pub fn records(data: &[u8]) -> impl Iterator<Item = io::Result<Record>> + '_ {
    let mut pos = 0;
    std::iter::from_fn(move || {
        if pos == data.len() {
            return None;
        }
        let record = Record::read(data, pos);
        pos = record.as_ref().map_or(data.len(), |r| r.whole.end);
        Some(record)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_layers_bind_the_entire_prefix() -> io::Result<()> {
        let mut out = Vec::new();
        let mut w = Writer::new(&mut out)?;
        w.append(b"small")?;
        w.finish()?;
        let (_, small) = layer(&out, None)?;
        let mut parent = small;
        for extra in [b"medium".as_slice(), b"large"] {
            out.clear();
            let mut w = Writer::extend(&mut out, parent)?;
            w.append(extra)?;
            let next = w.digest();
            w.finish()?;
            let (skip, hash) = layer(&out, Some(parent))?;
            assert_eq!(&body(&out)[skip..], extra);
            assert_eq!(next, hash);
            assert!(layer(&out, None).is_err());
            assert!(layer(&out, Some(blake3::hash(b"wrong"))).is_err());
            assert!(layer(&out[..out.len() - 1], Some(parent)).is_err());
            out[40] ^= 1;
            assert!(layer(&out, Some(parent)).is_err());
            parent = hash;
        }
        Ok(())
    }

    #[test]
    fn replacement_keeps_unrelated_records_and_updates_digest() {
        let first = record(12, Kind::Outcomes, b"wdl");
        let second = record(13, Kind::Dense, b"unchanged");
        let last = record(12, Kind::Distances, b"dtz");
        let data = [first.as_slice(), second.as_slice(), last.as_slice()];
        let mut archive = Vec::new();
        let mut w = Writer::new(&mut archive).unwrap();
        let replacement = record(12, Kind::Dense, b"new");
        w.replace(data, 12, &replacement).unwrap();
        w.finish().unwrap();
        validate(&archive).unwrap();
        assert_eq!(body(&archive), [replacement, second].concat());
        archive[7] = b'2';
        assert!(validate(&archive).is_err());
    }
}
