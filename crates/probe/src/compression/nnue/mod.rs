//! Exact neural WDL. The network orders the three outcomes. Only positions
//! where the first choice is wrong need an entry in the correction stream.
//!
//! Wire order: quantized network, one calibration byte per 4096 king pairs,
//! eight canonical Huffman length tables, one u32 per page plus a sentinel,
//! then the correction lists. All multi-byte fields are little-endian.
//! The number of pages follows from the material layout.
#[cfg(feature = "encode")]
mod encode;
mod network;
#[cfg(feature = "encode")]
pub(super) use encode::encode;

use crate::{Wdl, format::invalid};
use network::{Network, WEIGHTS};
use std::io;

const PAGE: usize = 4096;
const LIST: usize = 1024;
const BOOKS: usize = 8;
const BITS: usize = 12;
const MASK: usize = (1 << 25) - 1;
const LENGTHS: usize = BOOKS * 256;

// Two bits select which king coordinates vary fastest. The writer chooses
// the traversal with the cheapest gaps for each non-king placement and turn.
fn position(i: usize, order: usize) -> usize {
    let (w, b) = (i / 64, i % 64);
    match order {
        0 => i,
        1 => b * 64 + w,
        2 => (w / 8) * 512 + (b / 8) * 64 + (w % 8) * 8 + b % 8,
        _ => {
            let mut x = 0;
            for k in (0..3).rev() {
                x = x * 16
                    + ((w >> (k + 3)) & 1) * 8
                    + ((b >> (k + 3)) & 1) * 4
                    + ((w >> k) & 1) * 2
                    + ((b >> k) & 1);
            }
            x
        }
    }
}

fn codes(lengths: &[u8]) -> io::Result<[usize; 256]> {
    let mut words = [0; 256];
    let mut next = 0usize;
    for len in 1..=BITS {
        for (symbol, &width) in lengths.iter().enumerate() {
            if width as usize == len {
                words[symbol] = next.reverse_bits() >> (usize::BITS as usize - BITS);
                next += (1 << BITS) >> len;
            }
        }
    }
    if next != 1 << BITS || lengths.iter().any(|&v| !(1..=BITS).contains(&(v as usize))) {
        return Err(invalid());
    }
    Ok(words)
}

pub(crate) struct Table {
    network: Network,
    directory: usize,
    stream: usize,
    decode: Box<[u16]>,
}

fn entry(data: &[u8], offset: usize) -> usize {
    u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap()) as usize
}

// Tie order after the best score is cyclic, shared by both sides of the codec.
fn best(s: [i32; 3]) -> usize {
    let a = usize::from(s[1] > s[0]);
    if s[2] > s[a] { 2 } else { a }
}
fn alternate(s: [i32; 3], a: usize, rank: usize) -> usize {
    let (x, y) = ((a + 1) % 3, (a + 2) % 3);
    if (s[x] >= s[y]) == (rank == 1) { x } else { y }
}

impl Table {
    pub fn load(data: &[u8], pages: usize) -> io::Result<Self> {
        let directory = WEIGHTS + pages + LENGTHS;
        let stream = directory + 4 * (pages + 1);
        if data.len() < stream + 8
            || entry(data, directory) & MASK != 0
            || entry(data, stream - 4) + stream + 8 != data.len()
        {
            return Err(invalid());
        }
        let mut decode = vec![0; BOOKS << BITS].into_boxed_slice();
        for (lengths, table) in data[WEIGHTS + pages..directory]
            .as_chunks::<256>()
            .0
            .iter()
            .zip(decode.as_chunks_mut::<{ 1 << BITS }>().0.iter_mut())
        {
            let words = codes(lengths)?;
            for (k, &length) in lengths.iter().enumerate() {
                for j in (words[k]..1 << BITS).step_by(1 << length) {
                    table[j] = (k as u16) << 4 | u16::from(length);
                }
            }
        }
        Ok(Self {
            network: Network::load(data)?,
            directory,
            stream,
            decode,
        })
    }

    // A zero gap marks a third-choice correction. 255 skips 254 squares
    // without correcting the landing square. All-one padding is shorter
    // than the longest code and never produces another complete symbol.
    fn rank(&self, data: &[u8], i: usize) -> Option<usize> {
        let offset = self.directory + (i / PAGE) * 4;
        let head = entry(data, offset);
        let start = head & MASK;
        let end = entry(data, offset + 4) & MASK;
        if start == end {
            return Some(0);
        }
        let page = data.get(self.stream + start..self.stream + end)?;
        let mapped = position(i % PAGE, head >> 30);
        let part = mapped / LIST;
        let lengths = page.get(..3)?;
        let pos = 3 + lengths[..part]
            .iter()
            .map(|&x| usize::from(x))
            .sum::<usize>();
        let stop = if part == 3 {
            page.len()
        } else {
            pos + lengths[part] as usize
        };
        if stop > page.len() || pos > stop {
            return None;
        }
        let bytes = &data[self.stream + start + pos..];
        let table = &self.decode[((head >> 25) & 7) << BITS..];
        let mut target = mapped % LIST + 1;
        let mut rank = 1;
        let mut bit = 0;
        let limit = 8 * (stop - pos);
        while bit < limit {
            let word = entry(bytes, bit / 8) >> (bit % 8);
            let code = table[word & ((1 << BITS) - 1)] as usize;
            bit += code & 15;
            if bit > limit {
                break;
            }
            match code >> 4 {
                0 => rank = 2,
                255 => {
                    if target <= 254 {
                        break;
                    }
                    target -= 254;
                }
                gap => {
                    if gap >= target {
                        return Some(if gap == target { rank } else { 0 });
                    }
                    rank = 1;
                    target -= gap;
                }
            }
        }
        Some(0)
    }
    pub fn lookup<const N: usize>(
        &self,
        data: &[u8],
        mat: crate::material::Material<N>,
        i: usize,
        extra: [usize; N],
    ) -> Option<Wdl> {
        let scores = self.network.scores(data, mat, i, extra);
        let a = best(scores);
        let rank = self.rank(data, i)?;
        let result = if rank == 0 {
            a
        } else {
            alternate(scores, a, rank)
        };
        Some([Wdl::Draw, Wdl::Win, Wdl::Loss][result])
    }
}

#[cfg(feature = "training")]
pub mod train;
