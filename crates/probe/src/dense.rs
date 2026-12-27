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
    // Number of losses before each 32-position word in the packed WDL.
    // Rebuilt when loading, never stored on disk.
    before: Vec<u32>,
    pub(crate) plies: Vec<u8>,
}

const LOSS_BITS: u64 = 0xaaaa_aaaa_aaaa_aaaa;

impl Losses {
    fn new(wdl: &[u8], plies: Vec<u8>) -> Self {
        let mut count = 0;
        let before = wdl
            .as_chunks::<8>()
            .0
            .iter()
            .map(|block| {
                let offset = count;
                count += (u64::from_le_bytes(*block) & LOSS_BITS).count_ones();
                offset
            })
            .collect();
        assert_eq!(plies.len(), count as usize);
        Self { before, plies }
    }

    pub(crate) fn get(&self, wdl: &[u8], i: usize) -> u8 {
        let block = i / 32;
        let word = u64::from_le_bytes(wdl[block * 8..block * 8 + 8].try_into().unwrap());
        let lower = (1u64 << (2 * (i % 32))) - 1;
        let rank = self.before[block] + (word & lower & LOSS_BITS).count_ones();
        self.plies[rank as usize]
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
        let count = bits.iter().map(|b| (b & 0xaa).count_ones() as usize).sum();
        let mut plies = vec![0; count];
        decoder.read_exact(&mut plies)?;
        if decoder.read(&mut [0])? != 0 {
            return Err(crate::storage::invalid());
        }
        Ok(Self {
            losses: Losses::new(&bits, plies),
            bits,
        })
    }
}
