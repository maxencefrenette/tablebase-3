//! Two-bit outcomes in solver order, with one distance per losing position.
use crate::Wdl;
use std::io;
/// Read a two-bit outcome, also used for transient promotion tables.
pub fn read(bits: &[u8], i: usize) -> Wdl {
    match (bits[i / 4] >> (2 * (i % 4))) & 3 {
        1 => Wdl::Win,
        2 => Wdl::Loss,
        _ => Wdl::Draw,
    }
}

pub(crate) struct Losses {
    // Count losses before each 512-position block. Only DTZ needs a
    // rank query, so keep this index sparse for match workers.
    // Rebuilt when loading, never stored on disk.
    before: Vec<u32>,
    packed: Vec<u8>,
    shift: u32,
    width: usize,
    count: u32,
}

const BLOCK_BYTES: usize = 128;
const LOSS_BITS: u64 = 0xaaaa_aaaa_aaaa_aaaa;

fn count_losses(bytes: &[u8]) -> u32 {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&word| (u64::from_le_bytes(word) & LOSS_BITS).count_ones())
        .sum()
}

impl Losses {
    fn new(wdl: &[u8], plies: Vec<u8>) -> Self {
        let mut count = 0;
        let before = wdl
            .as_chunks::<BLOCK_BYTES>()
            .0
            .iter()
            .map(|block| {
                let offset = count;
                count += count_losses(block);
                offset
            })
            .collect();
        assert_eq!(plies.len(), count as usize);
        // The distance range depends on material. Some classes use
        // only even distances, so omit low zero bits as well. A group
        // of eight values always occupies a whole number of bytes.
        let used = plies.iter().fold(0u8, |bits, d| bits | d);
        let shift = used.trailing_zeros().min(7);
        let width = (8 - (used >> shift).leading_zeros()) as usize;
        let mut packed = Vec::with_capacity(width * plies.len().div_ceil(8) + 2);
        for part in plies.chunks(8) {
            let word = part
                .iter()
                .rev()
                .fold(0u64, |word, &d| word << width | u64::from(d >> shift));
            packed.extend_from_slice(&word.to_le_bytes()[..width]);
        }
        // A zero-width class and a value in the last byte can both
        // be read with the same two-byte window.
        packed.extend([0, 0]);
        Self {
            before,
            packed,
            shift,
            width,
            count,
        }
    }

    fn unpack(&self, rank: u32) -> u8 {
        let bit = rank as usize * self.width;
        let i = bit / 8;
        let word = u16::from_le_bytes(self.packed[i..i + 2].try_into().unwrap());
        let value = (word >> (bit % 8)) & ((1 << self.width) - 1);
        (value as u8) << self.shift
    }

    // Preserve the original payload for benchmark change detection.
    pub(crate) fn expand(&self) -> Vec<u8> {
        (0..self.count).map(|rank| self.unpack(rank)).collect()
    }

    pub(crate) fn get(&self, wdl: &[u8], i: usize) -> u8 {
        let block = i / (4 * BLOCK_BYTES);
        let word_start = i / 32 * 8;
        let word = u64::from_le_bytes(wdl[word_start..word_start + 8].try_into().unwrap());
        let lower = (1u64 << (2 * (i % 32))) - 1;
        let rank = self.before[block]
            + count_losses(&wdl[block * BLOCK_BYTES..word_start])
            + (word & lower & LOSS_BITS).count_ones();
        self.unpack(rank)
    }
}

pub(crate) struct Dense {
    pub bits: Vec<u8>,
    pub losses: Losses,
}

impl Dense {
    pub fn load(payload: &[u8], slots: usize) -> io::Result<Self> {
        use std::io::Read;
        let mut decoder = zstd::stream::read::Decoder::new(payload)?;
        decoder.window_log_max(25)?;
        let mut bits = vec![0; slots / 4];
        decoder.read_exact(&mut bits)?;
        let count = count_losses(&bits) as usize;
        let mut plies = vec![0; count];
        decoder.read_exact(&mut plies)?;
        if decoder.read(&mut [0])? != 0 {
            return Err(crate::format::invalid());
        }
        Ok(Self {
            losses: Losses::new(&bits, plies),
            bits,
        })
    }
}

#[cfg(feature = "encode")]
use super::ILLEGAL;
#[cfg(feature = "encode")]
pub(super) fn encode(key: usize, data: &[u8]) -> io::Result<Vec<u8>> {
    use std::io::Write;
    // Illegal positions are never queried. Store them as draws so
    // they cannot contribute to the rank of a subsequent real loss.
    let mut out = zstd::stream::write::Encoder::new(Vec::new(), 19)?;
    out.include_checksum(true)?;
    out.write_all(&pack_wdl(data))?;
    let losses: Vec<_> = data
        .iter()
        .filter(|&&v| v != ILLEGAL && v & 1 != 0)
        .map(|v| v / 2)
        .collect();
    out.write_all(&losses)?;
    Ok(crate::format::record(
        key,
        crate::format::Kind::Dense,
        &out.finish()?,
    ))
}

#[cfg(feature = "encode")]
pub fn pack_wdl(values: &[u8]) -> Vec<u8> {
    values
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| {
            let mut bits = 0;
            for (j, &v) in chunk.iter().enumerate() {
                bits |= match v {
                    0 | ILLEGAL => 0,
                    _ => 1 + (v & 1),
                } << (2 * j);
            }
            bits
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distances_round_trip_at_every_width_and_alignment() {
        for width in 0..=8 {
            let mask = ((1u16 << width) - 1) as u8;
            for shift in 0..=(8 - width).min(7) {
                for len in 8..16 {
                    let mut bits = [0; BLOCK_BYTES];
                    let mut plies = Vec::new();
                    for i in 0..len {
                        bits[i / 4] |= 2 << (2 * (i % 4));
                        plies.push((mask & !(i as u8)) << shift);
                    }
                    let losses = Losses::new(&bits, plies.clone());
                    assert_eq!(losses.width, width);
                    assert_eq!(losses.expand(), plies);
                    for (i, &value) in plies.iter().enumerate() {
                        assert_eq!(losses.get(&bits, i), value);
                    }
                }
            }
        }
    }

    #[test]
    fn dense_ranks_cross_word_and_block_boundaries() {
        let mut bits = [0u8; 3 * BLOCK_BYTES];
        let mut plies = Vec::new();
        for i in 0..bits.len() * 4 {
            let code = if i % 5 < 2 || i % 32 == 31 { 2 } else { i % 2 };
            bits[i / 4] |= (code as u8) << (2 * (i % 4));
            if code == 2 {
                plies.push((i % 101) as u8);
            }
        }
        let losses = Losses::new(&bits, plies);
        assert_eq!(losses.before.len(), 3);
        for i in 0..bits.len() * 4 {
            if read(&bits, i) == Wdl::Loss {
                assert_eq!(losses.get(&bits, i), (i % 101) as u8);
            }
        }
    }
}
