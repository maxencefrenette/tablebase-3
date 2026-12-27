//! Four possible answers per legal position: win, loss, draw and unknown.
//! Mask priority is in that order. Never merge an unknown with a draw.
use super::super::slices::{self, BLOCK, COUNT, RECOVER, TRANSPOSED};
use super::*;

#[derive(Default, Clone, Copy)]
pub struct Row {
    pub valid: u64,
    pub win: u64,
    pub loss: u64,
    pub draw: u64,
    pub winning_capture: u64,
    pub drawing_capture: u64,
}

pub(in crate::compression::packets) fn transpose(plane: &mut Plane) {
    let mut step = 32;
    let mut mask = 0xffff_ffffu64;
    while step != 0 {
        for group in plane.chunks_exact_mut(2 * step) {
            let (a, b) = group.split_at_mut(step);
            for (i, j) in a.iter_mut().zip(b) {
                let delta = ((*i >> step) ^ *j) & mask;
                *i ^= delta << step;
                *j ^= delta;
            }
        }
        step /= 2;
        mask ^= mask << step;
    }
}

fn masks(rows: &[Row; 64], recover: bool) -> [Plane; 6] {
    let mut result = [[0; 64]; 6];
    for (i, &r) in rows.iter().enumerate() {
        let unknown = r.valid & !(r.win | r.loss | r.draw);
        let omit_win = if recover { r.winning_capture } else { 0 };
        let omit_draw = if recover { r.drawing_capture } else { 0 };
        result[0][i] = r.win & !omit_win;
        result[1][i] = r.valid & !r.win;
        result[2][i] = r.loss;
        result[3][i] = unknown | (r.draw & !omit_draw);
        result[4][i] = r.draw;
        result[5][i] = unknown;
    }
    result
}

fn tokenize(tokens: &mut Tokens, planes: &[Plane; 6], prices: Option<&Prices>) -> u8 {
    let mut tag = 0;
    for (i, pair) in planes.as_chunks::<2>().0.iter().enumerate() {
        let code = tokens.plane(&pair[0], &pair[1], prices);
        tag |= code << (2 * i);
        if code == FULL {
            break;
        }
    }
    tag
}

/// Encode one pair of pawn squares. Each group of 64 rows is indexed by
/// the two mobile pieces, then side to move. Illegal squares are don't-cares.
pub fn encode(rows: impl Fn(usize) -> [Row; 64]) -> io::Result<Staged> {
    let mut sample = Histogram::new(WDL_MODELS);
    let mut block = Tokens::default();
    for i in (0..COUNT).step_by(13) {
        block.0.clear();
        let mut planes = masks(&rows(i), true);
        tokenize(&mut block, &planes, None);
        for p in &mut planes {
            transpose(p)
        }
        tokenize(&mut block, &planes, None);
        sample.add(&block.0);
    }
    let prices = Prices::learn(sample);
    let mut freq = Histogram::new(WDL_MODELS);
    let mut tokens = Tokens::default();
    let mut packets = Vec::with_capacity(COUNT);
    for i in 0..COUNT {
        let input = rows(i);
        let mut best = u32::MAX;
        let mut tag = 0;
        let start = tokens.0.len();
        for recover in [true, false] {
            let mut planes = masks(&input, recover);
            for swapped in [false, true] {
                if swapped {
                    for p in &mut planes {
                        transpose(p)
                    }
                }
                block.0.clear();
                let flags = tokenize(&mut block, &planes, Some(&prices));
                let cost = block
                    .0
                    .iter()
                    .map(|s| prices.get(s.model, s.value))
                    .sum::<u32>()
                    + if recover { 96 } else { 0 };
                if cost < best {
                    tag = flags
                        | if recover { RECOVER } else { 0 }
                        | if swapped { TRANSPOSED } else { 0 };
                    best = cost;
                    tokens.0.truncate(start);
                    tokens.0.extend_from_slice(&block.0);
                }
                if best == 0 {
                    break;
                }
            }
        }
        freq.add(&tokens.0[start..]);
        packets.push((tag, tokens.0.len() as u32));
    }
    let data = Staged {
        packets,
        symbols: tokens.0,
    };
    // Verify the masks while the full minimax solution is live. Shared
    // model encoding below independently checks the same token sequence.
    let local = Codebook::new(&freq)?;
    let bytes = local.write(&data, true)?;
    super::super::slices::Slice::load(&bytes)?.verify(&bytes, rows)?;
    Ok(data)
}

/// The token stream is substantially smaller than the full solver state.
/// Share one immutable entropy model across the ranks of a file pair.
pub struct Staged {
    packets: Vec<(u8, u32)>,
    symbols: Vec<Symbol>,
}
pub struct Codebook {
    encoder: Encoder,
    models: super::super::Models,
    header: Vec<u8>,
}
impl Codebook {
    fn new(freq: &Histogram) -> io::Result<Self> {
        let mut header = Vec::new();
        let encoder = freq.finish(&mut header);
        let models = super::super::Models::load(&header, WDL_MODELS)?;
        let header = zstd::bulk::compress(&header, 5)?;
        Ok(Self {
            encoder,
            models,
            header,
        })
    }
    pub fn train<'a>(data: impl Iterator<Item = &'a Staged>) -> io::Result<Self> {
        let mut freq = Histogram::new(WDL_MODELS);
        for s in data {
            freq.add(&s.symbols)
        }
        Self::new(&freq)
    }
    /// Only the first placement in directory order for this pair of
    /// files carries the model. All later ones start with a zero length.
    pub fn write(&self, layer: &Staged, first: bool) -> io::Result<Vec<u8>> {
        let header = if first { self.header.as_slice() } else { &[] };
        let mut out = (header.len() as u32).to_le_bytes().to_vec();
        out.extend(header);
        let mut stream = Vec::new();
        let mut begin = 0;
        for (i, &(tag, end)) in layer.packets.iter().enumerate() {
            let tail = stream.len();
            if i % BLOCK == 0 {
                out.extend_from_slice(&(tail as u32).to_le_bytes());
            }
            let block = &layer.symbols[begin..end as usize];
            self.encoder.write(block, &mut stream);
            out.extend_from_slice(&slices::entry(tag, stream.len() - tail)?);
            if !block.is_empty() {
                let mut reader = super::super::Decoder::new(&stream[tail..], &self.models)
                    .ok_or_else(invalid)?;
                if block.iter().any(|s| reader.read(s.model) != s.value) || !reader.done() {
                    return Err(invalid());
                }
            }
            begin = end as usize;
        }
        out.extend_from_slice(&(stream.len() as u32).to_le_bytes());
        out.extend(stream);
        Ok(out)
    }
}

/// One optional DTZ packet per mobile piece pair and turn. Each packet
/// is indexed by white then black king. Zero means unknown even for decisive
/// WDL. Only u8::MAX (invalid, drawn or missing WDL) can be filled freely.
pub fn encode_distances(packet: impl Fn(usize) -> Option<[u8; 4096]>) -> io::Result<Vec<u8>> {
    let mut bytes = vec![0; (slices::DTZ_GROUPS + 1) * 4];
    let mut codec = zstd::bulk::Compressor::new(19)?;
    let mut check = [0u8; 4 * 4096];
    let mut block = Vec::with_capacity(4 * 4096);
    for group in 0..slices::DTZ_GROUPS {
        let offset = (bytes.len() as u32).to_le_bytes();
        bytes[group * 4..][..4].copy_from_slice(&offset);
        block.clear();
        let mut mask = 0;
        for k in 0..4 {
            let Some(values) = packet(slices::swap_mobile(group * 4 + k)) else {
                continue;
            };
            if !values.iter().any(|d| (1..=100).contains(d)) {
                continue;
            }
            mask |= 1 << k;
            // Adjacent rook-side king squares often have the same distance.
            let mut previous = 1;
            for j in 0..4096 {
                let v = values[(j & 63) * 64 + j / 64];
                if v != u8::MAX {
                    previous = v;
                }
                block.push(previous);
            }
        }
        if mask == 0 {
            continue;
        }
        let frame = codec.compress(&block)?;
        let len = zstd::bulk::decompress_to_buffer(&frame, &mut check[..])?;
        if check[..len] != block {
            return Err(invalid());
        }
        bytes.push(mask);
        bytes.extend(frame);
    }
    let end = (bytes.len() as u32).to_le_bytes();
    bytes[slices::DTZ_GROUPS * 4..][..4].copy_from_slice(&end);
    Ok(bytes)
}
