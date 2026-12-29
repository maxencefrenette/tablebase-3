//! Train one entropy model per material and side to move. All predictions
//! are lossless: a packet records the differences needed on legal squares.
use crate::{
    compression::{ILLEGAL, Policy},
    format::{self, Kind, packet::*},
    index::{Indexed, PLANE},
    material::Material,
    rules::by_king,
};
use std::io;
#[derive(Clone, Copy)]
struct Symbol {
    model: u8,
    value: u8,
}

struct Histogram(Vec<[u32; 256]>);

impl Histogram {
    fn new(models: usize) -> Self {
        Self(vec![[0; 256]; models])
    }

    fn add(&mut self, symbols: &[Symbol]) {
        for s in symbols {
            self.0[s.model as usize][s.value as usize] += 1;
        }
    }

    fn cost(&self) -> f64 {
        let cost = |n: u32| f64::from(n) * f64::from(n.max(1)).log2();
        self.0
            .iter()
            .map(|model| cost(model.iter().sum()) - model.iter().copied().map(cost).sum::<f64>())
            .sum()
    }

    fn finish(&self, header: &mut Vec<u8>) -> Encoder {
        let mut tables = Vec::new();
        for model in &self.0 {
            let sum = u64::from(model.iter().sum::<u32>()).max(1);
            let mut frequencies = model.map(|n| {
                ((u64::from(n) * TOTAL as u64 + sum / 2) / sum).max(u64::from(n != 0)) as u32
            });
            let mut used = frequencies.iter().sum::<u32>();
            if used == 0 {
                frequencies[0] = TOTAL as u32;
                used = TOTAL as u32;
            }
            while used != TOTAL as u32 {
                let add = used < TOTAL as u32;
                let i = (0..256)
                    .filter(|&i| model[i] != 0 && (add || frequencies[i] > 1))
                    .max_by_key(|&i| {
                        // Price one more (or less) slot by the change in
                        // encoded length, n * log((f + 1) / f). Use the
                        // midpoint slope so ties are reproducible in integers.
                        let f = i64::from(frequencies[i]);
                        let weight = i64::from(model[i]) << 31;
                        if add {
                            weight / (2 * f + 1)
                        } else {
                            -weight / (2 * f - 1)
                        }
                    })
                    .unwrap();
                if add {
                    frequencies[i] += 1;
                    used += 1;
                } else {
                    frequencies[i] -= 1;
                    used -= 1;
                }
            }
            let mut start = 0;
            tables.push(frequencies.map(|freq| {
                header.extend_from_slice(&(freq as u16).to_le_bytes());
                let prev = start;
                start += freq;
                (prev, freq)
            }));
        }
        Encoder(tables)
    }
}

struct Encoder(Vec<[(u32, u32); 256]>);

impl Encoder {
    // Invert Decoder::read in reverse symbol order. The known packet
    // shape determines the end, so the terminal state is simply zero.
    fn write(&self, symbols: &[Symbol], out: &mut Vec<u8>) {
        if symbols.is_empty() {
            return;
        }
        let mut state = 0u32;
        for symbol in symbols.iter().rev() {
            let (base, freq) = self.0[symbol.model as usize][symbol.value as usize];
            if (state >> (32 - SCALE)) >= freq {
                out.extend_from_slice(&(state as u16).to_le_bytes());
                state >>= 16;
            }
            state = ((state / freq) << SCALE) + state % freq + base;
        }
        let len = 4 - state.leading_zeros().min(31) / 8;
        out.extend_from_slice(&state.to_le_bytes()[..len as usize]);
    }
}

#[derive(Default)]
struct Packets {
    header: Vec<u8>,
    directory: Vec<u8>,
    bytes: Vec<u8>,
}

impl Packets {
    fn push(&mut self, tag: u8, encoder: &Encoder, symbols: &[Symbol]) -> io::Result<()> {
        let before = self.bytes.len();
        encoder.write(symbols, &mut self.bytes);
        self.record(tag, before)
    }

    fn record(&mut self, tag: u8, before: usize) -> io::Result<()> {
        let len = self.bytes.len() - before;
        self.directory.extend_from_slice(&entry(tag, len)?);
        Ok(())
    }

    fn finish<const N: usize>(
        mut self,
        mat: Material<N>,
        kind: Kind,
        out: &mut Vec<u8>,
    ) -> io::Result<()>
    where
        Material<N>: Indexed<N>,
    {
        self.header.extend_from_slice(&self.directory);
        let header = zstd::bulk::compress(&self.header, 10)?;
        let size = 4 + header.len() + self.bytes.len();
        out.extend(format::record_header(mat.key(), kind, size));
        out.extend_from_slice(&(header.len() as u32).to_le_bytes());
        out.extend_from_slice(&header);
        out.extend_from_slice(&self.bytes);
        Ok(())
    }
}

#[derive(Default)]
struct Tokens(Vec<Symbol>);

impl Tokens {
    fn emit(&mut self, model: u8, value: u8) {
        self.0.push(Symbol { model, value });
    }
}

// Price candidate references in 1/32 bits using the sample for this side.
// Until the histogram is available, favor nearby rows and small changes.
struct Prices(Vec<[u16; 256]>);

impl Prices {
    fn learn(sample: Histogram) -> Self {
        Self(
            sample
                .0
                .into_iter()
                .map(|row| {
                    let sum = f64::from(row.iter().sum::<u32>());
                    row.map(|n| {
                        let bits = ((sum + 4.) / (f64::from(n) + 0.125)).log2();
                        (32. * bits.min(SCALE as f64)).round() as u16
                    })
                })
                .collect(),
        )
    }

    fn get(&self, model: u8, value: u8) -> u32 {
        u32::from(self.0[model as usize][value as usize])
    }
}

// Collapse each nonempty rank into its low bit, without crossing a rank
// boundary in any of the eight bits we keep.
fn rank_flags(mut x: u64) -> u64 {
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x & 0x0101_0101_0101_0101
}

fn changed_ranks(mask: u64) -> u8 {
    // Gather the flags into the high byte, a1 in the least significant bit.
    (rank_flags(mask).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
}

// One or two changed squares have short codes. For larger differences,
// send the affected ranks, followed by their eight-bit file patterns.
// Pricing can stop as soon as this candidate cannot beat the incumbent.
fn changes(mask: u64, reference: u8, square: u8, mut emit: impl FnMut(u8, u8) -> bool) {
    let model = row::change(reference);
    match mask.count_ones() {
        1 => {
            emit(model, mask.trailing_zeros() as u8 ^ square);
        }
        2 => {
            let first = mask.trailing_zeros() as u8;
            let gap = 63 - mask.leading_zeros() as u8 - first;
            if emit(model, 63 + gap) {
                emit(row::PAIR_START, first ^ square);
            }
        }
        _ => {
            let mut ranks = changed_ranks(mask);
            if !emit(model, 127) || !emit(row::ranks(reference), ranks) {
                return;
            }
            let mut prev = 0;
            while ranks != 0 {
                let byte = (mask >> (8 * ranks.trailing_zeros())) as u8;
                if !emit(row::byte(prev, ranks, true), prev ^ byte) {
                    break;
                }
                prev = byte;
                ranks &= ranks - 1;
            }
        }
    }
}

// Direct dictionary rows always take the longest compatible run.
fn run(yes: &Plane, no: &Plane, i: usize) -> (usize, u64, u64) {
    let (mut ones, mut zeros) = (yes[i], no[i]);
    let mut end = i + 1;
    while end < 64 && (ones & no[end]) | (zeros & yes[end]) == 0 {
        ones |= yes[end];
        zeros |= no[end];
        end += 1;
    }
    (end, ones, zeros)
}

// A row instruction and an optional repeat. Illegal positions let us
// shift the boundary between adjacent runs to reduce the encoded size.
#[derive(Clone, Copy)]
struct Run {
    start: usize,
    bits: u32,
    word: u64,
    change: u64,
    op: u8,
    next: u8,
}

impl Run {
    const EMPTY: Self = Self {
        start: 0,
        bits: u32::MAX,
        word: 0,
        change: 0,
        op: 0,
        next: row::START,
    };

    fn choose(rows: &[u64], context: u8, ones: u64, zeros: u64, prices: Option<&Prices>) -> Self {
        let i = rows.len();
        let mut best = Self::EMPTY;
        let delta = |base: u64| (base ^ ones) & (ones | zeros);
        let mut offer = |base: u64, code: u8, penalty: u32| {
            let change = delta(base);
            let op = code + row::XOR * u8::from(change != 0);
            let op = if op == 0 { row::EMPTY } else { op };
            let bits = if let Some(p) = prices {
                let mut cost = p.get(row::instruction(context, i), op);
                if cost >= best.bits {
                    return;
                }
                if change != 0 {
                    changes(change, code, i as u8, |m, v| {
                        cost += p.get(m, v);
                        cost < best.bits
                    });
                }
                cost
            } else {
                penalty + change_cost(change)
            };
            if bits < best.bits {
                let word = base ^ change;
                best = Self {
                    start: i,
                    bits,
                    word,
                    change,
                    op,
                    next: row::next(word, change != 0),
                };
            }
        };
        if i > 0 {
            offer(rows[i - 1], 2, 0);
        }
        if i >= 8 {
            offer(rows[i - 8], 9, 6);
        }
        offer(0, 0, 7);
        offer(!0, 1, 7);
        if ones != 0 && zeros != 0 && (i < 8 || delta(rows[i - 8]) != 0) {
            for d in 2..=i {
                offer(rows[i - d], d as u8 + 1, 11 + 2 * d.ilog2());
            }
        }
        best
    }

    fn repeat(self, end: usize) -> (u8, u8) {
        (
            row::instruction(row::next(self.word, self.change != 0), self.start + 1),
            if end == 64 {
                0
            } else {
                row::RUN + (end - self.start - 2) as u8
            },
        )
    }
}

impl Tokens {
    fn plane(&mut self, yes: &Plane, no: &Plane, prices: Option<&Prices>) -> u8 {
        if yes.iter().all(|&x| x == 0) {
            return 0;
        }
        if no.iter().all(|&x| x == 0) {
            return FULL;
        }
        // Keep only the cheapest known encoding of each prefix. This
        // approximates the optimum because later references depend on the
        // exact words used for the earlier rows.
        // The pilot pass has no prices yet and takes the longest possible run.
        let mut path = [Run::EMPTY; 65];
        path[0].bits = 0;
        let mut rows = [0u64; 64];
        let mut previous = 0;
        for i in 0..64 {
            if path[i].bits == u32::MAX {
                continue;
            }
            // Reuse the previous prefix whenever this one extends it.
            let mut k = i;
            while k != 0 && k != previous {
                let node = path[k];
                rows[node.start..k].fill(node.word);
                k = node.start;
            }
            previous = i;
            let (mut ones, mut zeros) = (0, 0);
            // Reuse the same instruction while adding a row imposes no new bits.
            let mut candidate = Run::EMPTY;
            for j in i..64 {
                if (ones & no[j]) | (zeros & yes[j]) != 0 {
                    break;
                }
                let end = j + 1;
                if (yes[j] & !ones) | (no[j] & !zeros) != 0 {
                    candidate = Run::EMPTY;
                }
                ones |= yes[j];
                zeros |= no[j];
                if prices.is_none() && end < 64 && (ones & no[end]) | (zeros & yes[end]) == 0 {
                    continue;
                }
                if candidate.bits == u32::MAX {
                    candidate = Run::choose(&rows[..i], path[i].next, ones, zeros, prices);
                }
                let mut node = candidate;
                node.bits += path[i].bits;
                if end > i + 1 {
                    if let Some(p) = prices {
                        let (m, v) = node.repeat(end);
                        node.bits += p.get(m, v);
                    }
                    node.next += row::AFTER_RUN;
                }
                if node.bits < path[end].bits {
                    path[end] = node;
                }
            }
        }
        // Walk the selected boundaries backwards, then emit in wire order.
        let mut ends = [0; 64];
        let mut n = 0;
        let mut end = 64;
        while end > 0 {
            ends[n] = end;
            n += 1;
            end = path[end].start;
        }
        for &end in ends[..n].iter().rev() {
            let node = path[end];
            let i = node.start;
            self.emit(row::instruction(path[i].next, i), node.op);
            if node.change != 0 {
                changes(node.change, node.op - row::XOR, i as u8, |m, v| {
                    self.emit(m, v);
                    true
                });
            }
            if end > i + 1 {
                let (m, v) = node.repeat(end);
                self.emit(m, v);
            }
        }
        MIXED
    }
}

fn change_cost(x: u64) -> u32 {
    match x.count_ones() {
        0 => 0,
        1 => 15,
        2 => 25,
        n => {
            let used = rank_flags(x);
            let edges = used & rank_flags(x ^ (x >> 8));
            17 + 4 * used.count_ones() + 7 * edges.count_ones() + n.min(18)
        }
    }
}

fn constraints<const N: usize>(
    data: &[u8],
    resets: &[u64],
    mat: Material<N>,
    number: usize,
    flags: u8,
) -> ([Plane; 4], bool)
where
    Material<N>: Indexed<N>,
{
    let values = &data[number * SIDE..][..SIDE];
    let resets = &resets[number * 64..];
    let side = number % 2;
    let king = if flags & KING != 0 && mat.layout().planes[number / 2].symmetries == 0 {
        by_king(&data[(number ^ 1) * SIDE..][..SIDE], side)
    } else {
        [0; 64]
    };
    let mut used = false;
    let mut win = [0; 64];
    let mut loss = [0; 64];
    let mut draw = [0; 64];
    let mut free = [0; 64];
    for (i, &v) in values.iter().enumerate() {
        if v == ILLEGAL {
            continue;
        }
        let a = i / 64;
        let b = i % 64;
        let (j, k) = if flags & TRANSPOSE == 0 {
            (a, b)
        } else {
            (b, a)
        };
        let bit = 1u64 << k;
        if flags & CAPTURES != 0 && (resets[a] >> b) & 1 != 0 {
            free[j] |= bit;
        }
        if v == 0 {
            draw[j] |= bit;
        } else if v & 1 != 0 {
            loss[j] |= bit;
        } else {
            win[j] |= bit;
            let (x, y) = if side == 0 { (b, a) } else { (a, b) };
            if king[x] >> y & 1 != 0 && free[j] & bit == 0 {
                free[j] |= bit;
                used = true;
            }
        }
    }
    let wins = std::array::from_fn(|i| win[i] & !free[i]);
    let masks = if flags & LOSS_FIRST != 0 {
        // A DTZ packet needs all real losses, even before checking resets.
        [loss, std::array::from_fn(|i| win[i] | draw[i]), wins, draw]
    } else {
        [
            wins,
            std::array::from_fn(|i| loss[i] | draw[i]),
            loss,
            std::array::from_fn(|i| draw[i] & !free[i]),
        ]
    };
    (masks, used)
}

fn packet<const N: usize>(
    data: &[u8],
    resets: &[u64],
    mat: Material<N>,
    number: usize,
    flags: u8,
    tokens: &mut Tokens,
    prices: Option<&Prices>,
) -> u8
where
    Material<N>: Indexed<N>,
{
    let ([yes, no, yes2, no2], used) = constraints(data, resets, mat, number, flags);
    let first = tokens.plane(&yes, &no, prices);
    let second = tokens.plane(&yes2, &no2, prices);
    let tag = first | second << 2;
    if used && second != FULL {
        tag ^ 15
    } else {
        tag
    }
}

fn choose<const N: usize>(
    data: &[u8],
    resets: &[u64],
    mat: Material<N>,
    side: usize,
    policy: Policy,
) -> (u8, Prices)
where
    Material<N>: Indexed<N>,
{
    let mut best = f64::INFINITY;
    let mut winner = (0, Histogram::new(0));
    let mut tokens = Tokens::default();
    let count = data.len() / PLANE;
    for flags in [
        0,
        TRANSPOSE,
        CAPTURES,
        CAPTURES | TRANSPOSE,
        KING,
        KING | TRANSPOSE,
        KING | CAPTURES,
        KING | CAPTURES | TRANSPOSE,
    ] {
        if !policy.capture_rule && flags & CAPTURES != 0 {
            continue;
        }
        if !policy.king_rule && flags & KING != 0 {
            continue;
        }
        let flags = flags
            | if policy.dtz_tile_budget.is_some() {
                LOSS_FIRST
            } else {
                0
            };
        let mut freq = Histogram::new(WDL_MODELS);
        let mut cost = 0.;
        for i in (0..count).step_by(count.div_ceil(512)) {
            tokens.0.clear();
            packet(data, resets, mat, 2 * i + side, flags, &mut tokens, None);
            if !tokens.0.is_empty() {
                cost += 24.;
            }
            freq.add(&tokens.0);
        }
        cost += freq.cost();
        if flags & CAPTURES != 0 {
            cost *= 1.04;
        }
        if flags & KING != 0 {
            cost *= 1.12;
        }
        if cost < best {
            winner = (flags, freq);
            best = cost;
        }
    }
    (winner.0, Prices::learn(winner.1))
}

// Direct rows pay for each run plus the number of distinct dictionary
// words. Prefer uniform rows, then sparse masks or their complements.
// This also makes different packets more likely to reuse the same words.
fn direct(mut masks: [Plane; 4]) -> (u8, [Plane; 2]) {
    let mut best = usize::MAX;
    let mut selected = (0, [[0; 64]; 2]);
    for (order, toggle) in ORDERS {
        for p in &mut masks {
            orient(p, toggle)
        }
        let mut cost = 0;
        let mut planes = [[0; 64]; 2];
        for (rows, [yes, no]) in planes.iter_mut().zip(masks.as_chunks::<2>().0) {
            let mut i = 0;
            while i < 64 {
                let (end, ones, zeros) = run(yes, no, i);
                let n = ones.count_ones().min(zeros.count_ones());
                cost += if n == 0 { 1 } else { 3 + n.min(6) as usize / 2 };
                rows[i..end].fill(if ones.count_ones() <= zeros.count_ones() {
                    ones
                } else {
                    !zeros
                });
                i = end;
            }
        }
        if cost < best {
            best = cost;
            selected = (order, planes);
        }
    }
    selected
}

pub(in crate::compression) fn rows<const N: usize>(
    mat: Material<N>,
    data: &[u8],
    resets: &[u64],
) -> io::Result<Vec<u8>>
where
    Material<N>: Indexed<N>,
{
    let policy = Policy::for_material(mat, true);
    let budget = policy.dtz_tile_budget.ok_or_else(invalid)?;
    let payload = super::rows::encode((0..data.len() / SIDE).map(|i| {
        let flags = TRANSPOSE | CAPTURES | LOSS_FIRST;
        direct(constraints(data, resets, mat, i, flags).0)
    }))?;
    let compressed = zstd::bulk::compress(&payload, 19)?;
    let mut out = format::record(mat.key(), Kind::ZstdRows, &compressed);
    distances(data, mat, budget, &mut out)?;
    Ok(out)
}

pub(in crate::compression) fn encode<const N: usize>(
    policy: Policy,
    mat: Material<N>,
    data: &[u8],
    resets: &[u64],
) -> io::Result<Vec<u8>>
where
    Material<N>: Indexed<N>,
{
    let mut out = Vec::new();
    wdl(data, resets, mat, policy, &mut out)?;
    if let Some(budget) = policy.dtz_tile_budget {
        distances(data, mat, budget, &mut out)?;
    }
    Ok(out)
}

fn wdl<const N: usize>(
    data: &[u8],
    resets: &[u64],
    mat: Material<N>,
    policy: Policy,
    out: &mut Vec<u8>,
) -> io::Result<()>
where
    Material<N>: Indexed<N>,
{
    let mut packs = Packets::default();
    for side in 0..policy.sides {
        let (flags, prices) = choose(data, resets, mat, side, policy);
        let pushes = policy.pawn_rule && flags & CAPTURES != 0;
        packs.header.push(flags | if pushes { PUSH } else { 0 });
        let mut freq = Histogram::new(WDL_MODELS);
        let mut tokens = Tokens::default();
        let mut packets = Vec::new();
        for i in (side..data.len() / SIDE).step_by(2) {
            let before = tokens.0.len();
            let tag = packet(data, resets, mat, i, flags, &mut tokens, Some(&prices));
            freq.add(&tokens.0[before..]);
            packets.push((tag, before..tokens.0.len()));
        }
        let encoder = freq.finish(&mut packs.header);
        for (tag, range) in packets {
            packs.push(tag, &encoder, &tokens.0[range])?;
        }
    }
    packs.finish(
        mat,
        if policy.sides == 1 {
            Kind::BareKing
        } else {
            Kind::Outcomes
        },
        out,
    )
}

use super::dtz::{LOCAL_KEYS, walk, winner};

type Counts = [u32; SYMBOLS];

// Cluster neighbor patterns by the cost of encoding their residuals.
// Start with the most frequent patterns, then alternate estimating
// frequencies and assigning patterns to the cheapest distribution.
fn group(counts: &[Counts]) -> (Vec<u8>, Histogram) {
    let mut active = counts
        .iter()
        .enumerate()
        .filter_map(|(key, row)| {
            let n = row.iter().sum::<u32>();
            (n != 0).then_some((key, n))
        })
        .collect::<Vec<_>>();
    active.sort_unstable_by_key(|&(key, n)| (std::cmp::Reverse(n), key));
    let k = active.len().clamp(1, 192);
    let mut groups = Histogram::new(k);
    let mut keys = vec![0; counts.len()];
    for (row, &(key, _)) in groups.0.iter_mut().zip(&active) {
        row[..SYMBOLS].copy_from_slice(&counts[key]);
    }
    for _ in 0..4 {
        let prices = Prices::learn(groups);
        groups = Histogram::new(k);
        for &(key, _) in &active {
            let row = &counts[key];
            let mut costs = [0u64; 256];
            for (i, &n) in row.iter().enumerate() {
                if n != 0 {
                    for (total, p) in costs.iter_mut().zip(&prices.0) {
                        *total += u64::from(n) * u64::from(p[i]);
                    }
                }
            }
            let best = (0..k).min_by_key(|&i| costs[i]).unwrap();
            keys[key] = best as u8;
            for (bin, n) in groups.0[best].iter_mut().zip(row) {
                *bin += n;
            }
        }
    }
    (keys, groups)
}

fn loss_packet(data: &[u8], threshold: u32) -> (u8, Plane) {
    let mut rows = [0u64; 64];
    let mut tag = 0;
    for (i, &v) in data.iter().enumerate() {
        if v & 1 != 0 && v != ILLEGAL {
            rows[i / 64] |= 1 << (i % 64);
            let d = v / 2 + 1;
            if tag == 0 {
                tag = d.min(PACKED);
            } else if tag != d {
                tag = PACKED;
            }
        }
    }
    if tag >= SPLIT {
        let losses = rows.iter().map(|row| row.count_ones()).sum::<u32>();
        let split = losses
            .div_ceil(threshold)
            .next_power_of_two()
            .ilog2()
            .min(4);
        tag = PACKED - split as u8;
    }
    (tag, rows)
}

fn visit_tile(
    part: &[u8],
    winner: Option<shakmaty::Color>,
    rows: &Plane,
    count: usize,
    tile: usize,
    mut emit: impl FnMut(usize, u8),
) {
    walk(rows, count, tile, winner, |i, n, key| {
        let value = part[i] / 2 + 1;
        emit(key, n.symbol(value));
        Some(value)
    })
    .unwrap();
}

pub(in crate::compression) fn distances<const N: usize>(
    data: &[u8],
    mat: Material<N>,
    budget: u32,
    out: &mut Vec<u8>,
) -> io::Result<()>
where
    Material<N>: Indexed<N>,
{
    // Count once, then encode one tile at a time. Keeping every intermediate
    // symbol and context would cost up to 800 MB per generation worker.

    let key_count = if crate::compression::encode::local_distances(mat) {
        LOCAL_KEYS
    } else {
        KEYS
    };
    let mut counts = vec![[0; SYMBOLS]; key_count];
    for (idx, part) in data.as_chunks::<SIDE>().0.iter().enumerate() {
        let (tag, rows) = loss_packet(part, budget);
        let count = tiles(tag);
        for tile in 0..count {
            visit_tile(
                part,
                winner(key_count, idx),
                &rows,
                count,
                tile,
                |key, value| {
                    counts[key][value as usize] += 1;
                },
            );
        }
    }
    let (header, freq) = group(&counts);
    drop(counts);
    let mut packs = Packets {
        header,
        ..Packets::default()
    };
    let encoder = freq.finish(&mut packs.header);
    let mut tokens = Tokens::default();
    let mut bytes = Vec::new();
    for (idx, part) in data.as_chunks::<SIDE>().0.iter().enumerate() {
        let (tag, rows) = loss_packet(part, budget);
        let count = tiles(tag);
        let start = packs.bytes.len();
        for tile in 0..count {
            tokens.0.clear();
            visit_tile(
                part,
                winner(key_count, idx),
                &rows,
                count,
                tile,
                |key, value| {
                    tokens.emit(packs.header[key], value);
                },
            );
            bytes.clear();
            encoder.write(&tokens.0, &mut bytes);
            if tile + 1 < count {
                packs
                    .bytes
                    .extend(std::iter::repeat_n(255, bytes.len() / 255));
                packs.bytes.push((bytes.len() % 255) as u8);
            }
            packs.bytes.extend_from_slice(&bytes);
        }
        packs.record(tag, start)?;
    }
    packs.finish(mat, Kind::Distances, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_mask_preserves_every_rank_subset() {
        for subset in 0..=u8::MAX {
            for file in 0..8 {
                let board = (0..8).fold(0u64, |bits, rank| {
                    bits | (u64::from(subset >> rank & 1) << (rank * 8 + file))
                });
                assert_eq!(changed_ranks(board), subset);
            }
        }
    }

    #[test]
    fn short_states_and_renormalization_match_the_decoder_format() {
        let mut header = Vec::new();
        let encoder = Histogram(vec![[1; 256]]).finish(&mut header);
        assert_eq!(header, 8u16.to_le_bytes().repeat(256));
        for (i, expected) in [
            &[8][..],
            &[8, 16],
            &[8, 16, 24],
            &[8, 16, 24, 32],
            &[16, 24, 8, 32, 40],
        ]
        .into_iter()
        .enumerate()
        {
            let symbols = (1..=i + 1)
                .map(|v| Symbol {
                    model: 0,
                    value: v as u8,
                })
                .collect::<Vec<_>>();
            let mut bytes = Vec::new();
            encoder.write(&symbols, &mut bytes);
            assert_eq!(bytes, expected);
        }
    }

    #[test]
    fn king_wins_do_not_wrap_or_cross_the_halfmove_limit() {
        use shakmaty::{Square, attacks};
        let mut values = [ILLEGAL; SIDE];
        let (a, b) = (Square::H1, Square::A8);
        let i = 64 * a.to_usize() + b.to_usize();
        values[i] = 199; // The defender loses in 99 plies.
        assert_eq!(
            by_king(&values, 0)[b.to_usize()],
            attacks::king_attacks(a).0
        );
        assert_eq!(
            by_king(&values, 1)[a.to_usize()],
            attacks::king_attacks(b).0
        );
        values[i] = 201;
        assert_eq!(by_king(&values, 0), [0; 64]);
        assert_eq!(by_king(&values, 1), [0; 64]);
    }

    #[test]
    fn row_boundaries_preserve_all_required_bits() {
        use crate::compression::packets::{Decoder, Models};
        // The eight middle rows have no requirements. Repeating the
        // previous word to the end of the gap is needlessly expensive.
        let mut yes = [0; 64];
        let mut no = [0; 64];
        yes[..8].fill(1);
        no[16..].fill(1);
        let mut prices = Prices(vec![[32; 256]; WDL_MODELS]);
        for row in &mut prices.0 {
            row[(row::RUN + 14) as usize] = 512;
        }
        for p in [None, Some(&prices)] {
            let mut tokens = Tokens::default();
            assert_eq!(tokens.plane(&yes, &no, p), MIXED);
            let mut freq = Histogram::new(WDL_MODELS);
            freq.add(&tokens.0);
            let mut header = Vec::new();
            let mut buf = Vec::new();
            freq.finish(&mut header).write(&tokens.0, &mut buf);
            let models = Models::load(&header, WDL_MODELS).unwrap();
            let mut decoder = Decoder::new(&buf, &models).unwrap();
            let mut plane = [0; 64];
            decoder.plane(&mut plane, 0, row::START, 64).unwrap();
            assert!(decoder.done());
            for i in 0..64 {
                assert_eq!(plane[i] & yes[i], yes[i]);
                assert_eq!(plane[i] & no[i], 0);
            }
            assert_eq!(plane[15] & 1, u64::from(p.is_none()));
        }
    }

    #[test]
    fn uniform_losses_need_no_distance_stream() {
        let mut data = [ILLEGAL; SIDE];
        assert_eq!(loss_packet(&data, 128).0, 0);
        data[..512].fill(1);
        data[512..1024].fill(0);
        assert_eq!(loss_packet(&data, 128).0, 1);
        data[0] = 3;
        assert_eq!(tiles(loss_packet(&data, 128).0), 4);
        data.fill(201);
        assert_eq!(tiles(loss_packet(&data, 128).0), 16);
    }
}

pub(super) mod slice;
