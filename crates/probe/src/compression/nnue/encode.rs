//! The frozen model includes fitted logit offsets and Huffman code lengths.
//! No answers are trusted at generation time. Rebuild corrections against
//! the solver, including mistakes where the true outcome ranks last.
use super::*;
use crate::{compression::ILLEGAL, index::Indexed, material::Material};

// Trained on this project's KQPvKQ solver labels (145k steps, seed 712).
// The encoder copies this prefix into the record so deployed readers never
// depend on the generator's current weights. To replace the model, supply
// 2864×96 signed embeddings, 32×96 and 3×32 signed weight matrices (each
// followed by its little-endian i32 biases), then the calibration bytes
// and code lengths. The exception lists are deliberately absent here.
const MODEL: &[u8] = include_bytes!("KQPvKQ.model");

struct Book<'a> {
    widths: &'a [u8],
    words: [usize; 256],
}

fn write_list(out: &mut Vec<u8>, symbols: &[u8], book: &Book) {
    let mut bits = 0;
    let mut n = 0;
    for &symbol in symbols {
        bits |= book.words[symbol as usize] << n;
        n += book.widths[symbol as usize];
        while n >= 8 {
            out.push(bits as u8);
            bits >>= 8;
            n -= 8;
        }
    }
    if n != 0 {
        out.push(bits as u8 | (0xff << n));
    }
}

pub(super) fn lists(errors: &[(usize, usize)], order: usize) -> [Vec<u8>; 4] {
    let mut sorted: Vec<_> = errors
        .iter()
        .map(|&(i, r)| (position(i, order), r))
        .collect();
    sorted.sort_unstable();
    let mut result: [Vec<u8>; 4] = std::array::from_fn(|_| Vec::new());
    let mut previous = [0; 4];
    for (i, rank) in sorted {
        let part = i / LIST;
        let list = &mut result[part];
        let mut gap = i % LIST + 1 - previous[part];
        previous[part] = i % LIST + 1;
        if rank == 2 {
            list.push(0);
        }
        while gap > 254 {
            list.push(255);
            gap -= 254;
        }
        list.push(gap as u8);
    }
    result
}

pub(super) fn choose(
    books: &[&[u8]; BOOKS],
    errors: &[(usize, usize)],
) -> Option<(usize, usize, [usize; 4])> {
    let mut cheapest = usize::MAX;
    let mut choice = None;
    for order in 0..4 {
        let groups = lists(errors, order);
        for (id, book) in books.iter().enumerate() {
            let lengths = groups.each_ref().map(|g| {
                g.iter()
                    .map(|&x| book[x as usize] as usize)
                    .sum::<usize>()
                    .div_ceil(8)
            });
            let size = lengths.iter().sum();
            if size < cheapest && lengths[..3].iter().all(|&n| n <= 255) {
                cheapest = size;
                choice = Some((order, id, lengths));
            }
        }
    }
    choice
}

fn write_page(
    out: &mut Vec<u8>,
    books: &[Book; BOOKS],
    errors: &[(usize, usize)],
) -> io::Result<u32> {
    if errors.is_empty() {
        return Ok(0);
    }
    let widths = books.each_ref().map(|b| b.widths);
    let choice = choose(&widths, errors);
    let (order, id, lengths) =
        choice.ok_or_else(|| io::Error::other("NNUE corrections exceed the page capacity"))?;
    out.extend(lengths[..3].iter().map(|&n| n as u8));
    for symbols in lists(errors, order) {
        write_list(out, &symbols, &books[id]);
    }
    Ok(((order as u32) << 30) | ((id as u32) << 25))
}

pub(in crate::compression) fn encode<const N: usize>(
    mat: Material<N>,
    data: &[u8],
    custom: Option<&[u8]>,
) -> io::Result<Vec<u8>>
where
    Material<N>: Indexed<N>,
{
    let layout = mat.layout();
    let pages = layout.len() / PAGE;
    let model = match custom {
        Some(bytes) => bytes,
        None if mat.name() == "KQPvKQ" => MODEL,
        None => return Err(invalid()),
    };
    if data.len() != layout.len() || model.len() != WEIGHTS + pages + LENGTHS {
        return Err(io::Error::other(
            "NNUE model or labels have the wrong length for this material",
        ));
    }
    let net = Network::load(model)?;
    let books: [Book; BOOKS] = model[WEIGHTS + pages..]
        .as_chunks::<256>()
        .0
        .iter()
        .map(|widths| {
            Ok(Book {
                widths,
                words: codes(widths)?,
            })
        })
        .collect::<io::Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| invalid())?;
    let mut out = model.to_vec();
    let stream = out.len() + 4 * (pages + 1);
    out.resize(stream, 0);
    let mut errors = Vec::new();
    for (page, cells) in data.as_chunks::<PAGE>().0.iter().enumerate() {
        let extra = layout.planes[page / 2].extra;
        let squares = extra.map(|s| s.to_usize());
        errors.clear();
        for (j, &v) in cells.iter().enumerate() {
            if v == ILLEGAL {
                continue;
            }
            let truth = if v == 0 { 0 } else { 1 + usize::from(v % 2) };
            let s = net.scores(model, mat, page * PAGE + j, squares);
            let a = best(s);
            if truth != a {
                errors.push((j, if alternate(s, a, 1) == truth { 1 } else { 2 }));
            }
        }
        let start = out.len() - stream;
        let flags = write_page(&mut out, &books, &errors)?;
        if out.len() - stream > MASK {
            return Err(io::Error::other(
                "NNUE corrections exceed the 32 MiB stream limit",
            ));
        }
        let slot = model.len() + 4 * page;
        out[slot..slot + 4].copy_from_slice(&(flags | start as u32).to_le_bytes());
    }
    let size = (out.len() - stream) as u32;
    out[stream - 4..stream].copy_from_slice(&size.to_le_bytes());
    out.extend([0; 8]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_logits_match_training_reference() {
        let network = Network::load(MODEL).unwrap();
        let mat = Material::<3>::classes()
            .into_iter()
            .find(|m| m.name() == "KQPvKQ")
            .unwrap();
        let extra = [35, 20, 55];
        assert_eq!(network.scores(MODEL, mat, 123, extra), [4329, 679, -6751]);
        assert_eq!(
            network.scores(MODEL, mat, PAGE + 123, extra),
            [8236, -6671, -3291]
        );
        assert!(matches!(
            crate::compression::Encoding::select(mat, true),
            crate::compression::Encoding::Nnue
        ));
    }

    #[test]
    fn sparse_corrections_round_trip_lists_skips_and_third_choices() {
        // A short synthetic stream with a second empty page.
        let mut data = MODEL[..WEIGHTS + 2].to_vec();
        let widths = &MODEL[MODEL.len() - LENGTHS..];
        data.extend_from_slice(widths);
        let books: [Book; BOOKS] = widths
            .as_chunks::<256>()
            .0
            .iter()
            .map(|lengths| Book {
                widths: lengths,
                words: codes(lengths).unwrap(),
            })
            .collect::<Vec<_>>()
            .try_into()
            .ok()
            .unwrap();
        let directory = data.len();
        data.extend([0; 12]);
        let errors = [
            (0, 1),
            (1, 2),
            (255, 1),
            (1023, 2),
            (1024, 2),
            (1891, 2),
            (3072, 1),
            (4095, 2),
        ];
        let flags = write_page(&mut data, &books, &errors).unwrap();
        let end = (data.len() - directory - 12) as u32;
        for (j, v) in [flags, end, end].into_iter().enumerate() {
            let at = directory + 4 * j;
            data[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        data.extend([0; 8]);
        let table = Table::load(&data, 2).unwrap();
        for i in 0..2 * PAGE {
            let expected = errors.iter().find(|e| e.0 == i).map_or(0, |e| e.1);
            assert_eq!(table.rank(&data, i), Some(expected), "{i}");
        }
        assert!(Table::load(&data[..data.len() - 1], 2).is_err());
        data[WEIGHTS + 2] = 0;
        assert!(Table::load(&data, 2).is_err());
    }
}
