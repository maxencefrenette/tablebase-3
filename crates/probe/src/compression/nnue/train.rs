pub use super::network::{D, H, INPUTS, features};
use super::{network::OFFSETS, *};
use crate::{compression::ILLEGAL, index::Indexed, material::Material};
use std::{cmp::Reverse, collections::BinaryHeap, thread};

// Sweep thresholds for one logit, accounting for ties in best(). Prefer
// zero offsets whenever multiple settings produce the same error count.
fn fit(scores: &[[i32; 3]], labels: &[u8], a: usize, other: i32) -> usize {
    let b = 3 - a;
    let mut hist = [0i32; 17];
    for (s, &label) in scores.iter().zip(labels) {
        let y = usize::from(label);
        let rival = s[b] + other;
        let choice = if s[0] >= rival { 0 } else { b };
        if y != a && y != choice {
            continue;
        }
        let threshold = s[0].max(rival) - s[a] + i32::from(a > choice);
        let k = OFFSETS.partition_point(|&v| v < threshold);
        hist[k] += if y == a { 1 } else { -1 };
    }
    let mut total = 0;
    (0..16)
        .map(|j| {
            total += hist[j];
            (total * 16 - (j as i32 - 8).abs(), Reverse(j))
        })
        .max()
        .unwrap()
        .1
        .0
}

// Reuse the solver buffer for ranks, so training needs no second table.
fn calibrate<const N: usize>(
    mat: Material<N>,
    net: &Network,
    weights: &[u8],
    page: usize,
    cells: &mut [u8],
) -> (u8, usize, usize)
where
    Material<N>: Indexed<N>,
{
    let squares = mat.layout().planes[page / 2].extra.map(|s| s.to_usize());
    let mut scores = [[0; 3]; PAGE];
    let mut legal = 0;
    for (j, v) in cells.iter_mut().enumerate() {
        if *v == ILLEGAL {
            continue;
        }
        legal += 1;
        if *v != 0 {
            *v = 1 + *v % 2;
        }
        scores[j] = net.raw(weights, mat, page * PAGE + j, squares);
    }
    let mut w = fit(&scores, cells, 1, 0);
    let mut l = fit(&scores, cells, 2, OFFSETS[w]);
    w = fit(&scores, cells, 1, OFFSETS[l]);
    l = fit(&scores, cells, 2, OFFSETS[w]);
    let mut errors = 0;
    for (mut s, v) in scores.into_iter().zip(cells) {
        let y = usize::from(*v);
        *v = 0;
        if y == ILLEGAL as usize {
            continue;
        }
        s[1] += OFFSETS[w];
        s[2] += OFFSETS[l];
        let a = best(s);
        if a != y {
            errors += 1;
            *v = if alternate(s, a, 1) == y { 1 } else { 2 };
        }
    }
    ((w + 16 * l) as u8, legal, errors)
}

fn lengths(hist: [u64; 256]) -> [u8; 256] {
    // Increase smoothing until all symbols fit the reader's lookup width.
    let mut floor = 1;
    loop {
        let mut queue: BinaryHeap<_> = hist
            .iter()
            .enumerate()
            .map(|(i, &n)| Reverse((n + floor, i)))
            .collect();
        let mut parent = [0; 510];
        for node in 256..511 {
            let Reverse((a, i)) = queue.pop().unwrap();
            let Reverse((b, j)) = queue.pop().unwrap();
            parent[i] = node;
            parent[j] = node;
            queue.push(Reverse((a + b, node)));
        }
        let mut depth = [0u8; 511];
        for j in (0..510).rev() {
            depth[j] = 1 + depth[parent[j]];
        }
        if depth[..256].iter().all(|&d| usize::from(d) <= BITS) {
            return depth[..256].try_into().unwrap();
        }
        floor *= 2;
    }
}

fn error_pages(ranks: &[u8]) -> impl Iterator<Item = Vec<(usize, usize)>> + '_ {
    ranks
        .as_chunks::<PAGE>()
        .0
        .iter()
        .map(|cells| {
            cells
                .iter()
                .enumerate()
                .filter_map(|(j, &r)| (r != 0).then_some((j, usize::from(r))))
                .collect()
        })
        .filter(|page: &Vec<_>| !page.is_empty())
}

fn learn(ranks: &[u8], previous: Option<&[[u8; 256]; BOOKS]>) -> [[u8; 256]; BOOKS] {
    let mut hist = [[0; 256]; BOOKS];
    let books = previous.map(|p| p.each_ref().map(|x| x.as_slice()));
    for errors in error_pages(ranks) {
        let choice = books.as_ref().and_then(|b| encode::choose(b, &errors));
        let lists = encode::lists(&errors, choice.map_or(0, |c| c.0));
        let n = lists.iter().map(Vec::len).sum::<usize>();
        let id = choice.map_or((n.ilog2() as usize + 1).min(BOOKS - 1), |c| c.1);
        for x in lists.into_iter().flatten() {
            hist[id][x as usize] += 1;
        }
    }
    hist.map(lengths)
}

/// Fit per-page offsets, then learn gap codes by density and refine once
/// using the exact traversal and cost calculation from the encoder.
pub fn finish<const N: usize>(
    mat: Material<N>,
    mut labels: Vec<u8>,
    mut weights: Vec<u8>,
) -> io::Result<Vec<u8>>
where
    Material<N>: Indexed<N>,
{
    if weights.len() != WEIGHTS || labels.len() != mat.layout().len() {
        return Err(invalid());
    }
    let net = Network::load(&weights)?;
    let pages = labels.len() / PAGE;
    let chunk = pages.div_ceil(thread::available_parallelism()?.get());
    let mut biases = vec![0; pages];
    let (legal, errors) = thread::scope(|scope| {
        let mut jobs = Vec::new();
        let net = &net;
        let weights = &weights;
        for (k, (block, biases)) in labels
            .chunks_mut(chunk * PAGE)
            .zip(biases.chunks_mut(chunk))
            .enumerate()
        {
            jobs.push(scope.spawn(move || {
                let mut stats = (0, 0);
                for (j, cells) in block.as_chunks_mut::<PAGE>().0.iter_mut().enumerate() {
                    let (bias, n, e) = calibrate(mat, net, weights, k * chunk + j, cells);
                    stats.0 += n;
                    stats.1 += e;
                    biases[j] = bias;
                }
                stats
            }));
        }
        jobs.into_iter()
            .map(|h| h.join().unwrap())
            .fold((0, 0), |(n, e), (a, b)| (n + a, e + b))
    });
    eprintln!(
        "Calibrated integer model: {errors} errors / {legal} legal positions ({:.4}%)",
        100. * errors as f64 / legal as f64
    );
    let initial = learn(&labels, None);
    let books = learn(&labels, Some(&initial));
    // Measure the actual stream without a second solve or network evaluation.
    let widths = books.each_ref().map(|x| x.as_slice());
    let stream = error_pages(&labels).try_fold(0usize, |size, errors| {
        let (_, _, lengths) = encode::choose(&widths, &errors)?;
        let next = size + 3 + lengths.iter().sum::<usize>();
        (next <= MASK).then_some(next)
    });
    match stream {
        Some(bytes) => eprintln!(
            "Exact WDL payload including corrections: {} bytes",
            WEIGHTS + pages + LENGTHS + 4 * (pages + 1) + bytes + 8
        ),
        None => eprintln!(
            "Warning: corrections exceed the NNUE codec capacity. Saving the model for analysis only."
        ),
    }
    weights.extend(biases);
    weights.extend(books.into_iter().flatten());
    Ok(weights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::{Color::White, Role::Bishop};

    #[test]
    fn feature_ranges_are_disjoint_for_all_materials() {
        fn check<const N: usize>() {
            for mat in Material::<N>::classes() {
                for i in [63, 4096 + 63 * 64] {
                    let mut buf = [0; 25];
                    let ids = features(mat, i, std::array::from_fn(|j| 9 + j * 8), &mut buf);
                    assert!(ids.windows(2).all(|w| w[0] < w[1]));
                    assert!(usize::from(*ids.last().unwrap()) < INPUTS);
                }
            }
        }
        check::<1>();
        check::<2>();
        check::<3>();
        check::<4>();
    }

    #[test]
    fn calibrated_model_corrects_both_ranks_and_skips_holes() {
        let mat = Material::new([Bishop.of(White); 2]);
        let mut labels = vec![ILLEGAL; mat.layout().len()];
        labels[..100].fill(2);
        labels[2] = 0;
        labels[10] = 1;
        labels[PAGE..PAGE + 100].fill(1);
        labels[PAGE + 7] = 2;
        let weights = vec![0; WEIGHTS];
        let model = finish(mat, labels.clone(), weights).unwrap();
        let data = encode::encode(mat, &labels, Some(&model)).unwrap();
        let table = Table::load(&data, labels.len() / PAGE).unwrap();
        let squares = mat.layout().planes[0].extra.map(|s| s.to_usize());
        for (i, &v) in labels[..2 * PAGE].iter().enumerate() {
            if v != ILLEGAL {
                assert_eq!(
                    table.lookup(&data, mat, i, squares),
                    Some([Wdl::Draw, Wdl::Loss, Wdl::Win][v as usize])
                );
            }
        }
    }
}
