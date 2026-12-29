//! Four possible answers per legal position: win, loss, draw and unknown.
//! Mask priority is in that order. Never merge an unknown with a draw.
use super::super::slices::{self, BLOCK, COUNT, MODELS, ORIENTATION, RECOVER};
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

/// Choose the cheaper king and square order independently for each mask.
/// One entropy-coded symbol describes the whole packet, including the
/// common case where every plane uses the same order.
fn tokenize(
    tokens: &mut Tokens,
    scratch: &mut Tokens,
    mut planes: [Plane; 6],
    prices: Option<&Prices>,
) -> (u8, u32) {
    let offset = tokens.0.len();
    tokens.emit(ORIENTATION, 0);
    let mut order = 0;
    let mut tag = 0;
    let mut cost = 0;
    for (i, pair) in planes.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let start = tokens.0.len();
        let mut best = u32::MAX;
        let mut code = 0;
        let mut chosen = 0;
        for (mode, toggle) in ORDERS {
            for p in pair.iter_mut() {
                orient(p, toggle);
            }
            scratch.0.clear();
            code = scratch.plane(&pair[0], &pair[1], prices);
            let bits = prices.map_or(0, |p| {
                scratch.0.iter().map(|s| p.get(s.model, s.value)).sum()
            });
            if bits < best {
                best = bits;
                chosen = mode;
                tokens.0.truncate(start);
                tokens.0.extend_from_slice(&scratch.0);
            }
            if code != MIXED || prices.is_none() {
                break;
            }
        }
        tag |= code << (2 * i);
        order |= chosen << (2 * i);
        cost += best;
        if code == FULL {
            break;
        }
    }
    if tokens.0.len() == offset + 1 {
        tokens.0.pop();
    } else {
        tokens.0[offset].value = order;
    }
    (tag, cost)
}

/// Encode one pair of pawn squares. Each group of 64 rows is indexed by
/// the two mobile pieces, then side to move. Illegal squares are don't-cares.
pub fn encode(rows: impl Fn(usize) -> [Row; 64]) -> io::Result<Staged> {
    encode_packets(COUNT, rows)
}

pub(crate) fn encode_packets(
    count: usize,
    rows: impl Fn(usize) -> [Row; 64],
) -> io::Result<Staged> {
    debug_assert!(count.is_multiple_of(BLOCK));
    let mut sample = Histogram::new(MODELS);
    let mut block = Tokens::default();
    let mut scratch = Tokens::default();
    for i in (0..count).step_by(13) {
        block.0.clear();
        let mut planes = masks(&rows(i), true);
        tokenize(&mut block, &mut scratch, planes, None);
        for p in &mut planes {
            orient(p, 1);
        }
        tokenize(&mut block, &mut scratch, planes, None);
        sample.add(&block.0);
    }
    // The first sample prices plain rows and their transposes. Refine
    // those estimates on the orientations the encoder actually chooses.
    // Reprice the same subset as its preferred row references settle.
    // Only the final pass needs to visit every packet.
    let mut prices = Prices::learn(sample);
    for _ in 0..3 {
        let mut sample = Histogram::new(MODELS);
        for i in (0..count).step_by(5) {
            block.0.clear();
            tokenize(
                &mut block,
                &mut scratch,
                masks(&rows(i), true),
                Some(&prices),
            );
            sample.add(&block.0);
        }
        prices = Prices::learn(sample);
    }
    let mut freq = Histogram::new(MODELS);
    let mut tokens = Tokens::default();
    let mut packets = Vec::with_capacity(count);
    for i in 0..count {
        let input = rows(i);
        let start = tokens.0.len();
        let (mut tag, cost) = tokenize(
            &mut tokens,
            &mut scratch,
            masks(&input, false),
            Some(&prices),
        );
        if cost > 96
            && input
                .iter()
                .any(|r| r.winning_capture & r.win != 0 || r.drawing_capture & r.draw != 0)
        {
            block.0.clear();
            let (flags, discounted) =
                tokenize(&mut block, &mut scratch, masks(&input, true), Some(&prices));
            if discounted + 96 <= cost {
                tag = flags | RECOVER;
                tokens.0.truncate(start);
                tokens.0.extend_from_slice(&block.0);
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
    super::super::slices::Slice::load(&bytes, count)?.verify(&bytes, rows)?;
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
        let models = super::super::Models::load(&header, MODELS)?;
        let header = zstd::bulk::compress(&header, 5)?;
        Ok(Self {
            encoder,
            models,
            header,
        })
    }
    pub fn train<'a>(data: impl Iterator<Item = &'a Staged>) -> io::Result<Self> {
        let mut freq = Histogram::new(MODELS);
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
