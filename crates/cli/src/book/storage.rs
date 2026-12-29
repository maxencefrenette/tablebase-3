//! Squares are file-major from the mover's POV. Store our pawns ascending,
//! theirs descending, then our NBRQ, their NBRQ and the two kings. Thus the
//! same eight slots cover promotions, including multiple extra queens.
use super::*;
use parquet::{
    basic::{Compression, Encoding, ZstdLevel},
    data_type::{DataType, Int32Type},
    file::{
        properties::WriterProperties,
        reader::{FileReader, RowGroupReader, SerializedFileReader},
        writer::SerializedFileWriter,
    },
    schema::parser::parse_message_type,
};
use shakmaty::{CastlingMode, Piece, Setup};
use std::{fs::File, num::NonZeroU32};

const SCHEMA: &str = "message fishtest10_v1 {
 REQUIRED INT32 sq0; REQUIRED INT32 sq1; REQUIRED INT32 sq2; REQUIRED INT32 sq3;
 REQUIRED INT32 sq4; REQUIRED INT32 sq5; REQUIRED INT32 sq6; REQUIRED INT32 sq7;
 REQUIRED INT32 king_ours; REQUIRED INT32 king_theirs;
 REQUIRED INT32 state; REQUIRED INT32 fullmove;
 REQUIRED INT32 pawns_ours; REQUIRED INT32 knights_ours; REQUIRED INT32 bishops_ours;
 REQUIRED INT32 rooks_ours; REQUIRED INT32 queens_ours;
 REQUIRED INT32 pawns_theirs; REQUIRED INT32 knights_theirs; REQUIRED INT32 bishops_theirs;
 REQUIRED INT32 rooks_theirs; REQUIRED INT32 queens_theirs;
}";
const FULLMOVE: usize = PIECES + 1;
const MATERIAL: usize = FULLMOVE + 1;
const COLUMNS: usize = MATERIAL + ORDER.len();
const GROUP: usize = 262144;
// Checkpoints use the same columns in original PGN order. Only the final
// book is sorted, after the requested prefix of games has been selected.
pub(super) fn save(path: &Path, rows: &[Row], level: i32) -> Result<()> {
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_encoding(Encoding::BYTE_STREAM_SPLIT)
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(level)?))
        .build();
    let mut writer = SerializedFileWriter::new(
        File::create_new(path)?,
        parse_message_type(SCHEMA)?.into(),
        props.into(),
    )?;
    for chunk in rows.chunks(GROUP) {
        let mut g = writer.next_row_group()?;
        let mut values = Vec::with_capacity(chunk.len());
        for idx in 0..COLUMNS {
            values.clear();
            values.extend(chunk.iter().map(|r| match idx {
                0..SLOTS => r.squares[idx] as i32,
                SLOTS..PIECES => r.kings[idx - SLOTS] as i32,
                PIECES => r.state as i32,
                FULLMOVE => r.fullmove as i32,
                _ => r.counts[idx - MATERIAL] as i32,
            }));
            let mut col = g.next_column()?.unwrap();
            col.typed::<Int32Type>().write_batch(&values, None, None)?;
            col.close()?;
        }
        g.close()?;
    }
    writer.close()?;
    Ok(())
}

fn open(path: &Path) -> Result<SerializedFileReader<File>> {
    let file = SerializedFileReader::new(File::open(path)?)?;
    if file.metadata().file_metadata().schema() != &parse_message_type(SCHEMA)? {
        return Err("unexpected book schema, rerun prepare-book".into());
    }
    Ok(file)
}

fn columns(g: &dyn RowGroupReader, range: std::ops::Range<usize>) -> Result<Vec<Vec<i32>>> {
    let n = usize::try_from(g.metadata().num_rows())?;
    range
        .map(|idx| {
            let mut v = Vec::with_capacity(n);
            let mut reader = Int32Type::get_column_reader(g.get_column_reader(idx)?)
                .ok_or("invalid book column")?;
            if reader.read_records(n, None, None, &mut v)?.0 != n || v.len() != n {
                return Err("short book column".into());
            }
            Ok(v)
        })
        .collect()
}

fn material(cols: &[Vec<i32>], i: usize) -> [u8; 10] {
    std::array::from_fn(|j| cols[j][i] as u8)
}

fn read_rows(
    file: &SerializedFileReader<File>,
    mut visit: impl FnMut(Row) -> Result<()>,
) -> Result<()> {
    for i in 0..file.num_row_groups() {
        let g = file.get_row_group(i)?;
        let cols = columns(&*g, 0..COLUMNS)?;
        for j in 0..cols[0].len() {
            visit(Row::from_columns(material(&cols[MATERIAL..], j), &cols, j))?;
        }
    }
    Ok(())
}

pub(super) fn checkpoint(path: &Path) -> Result<Vec<Row>> {
    let mut rows = Vec::new();
    read_rows(&open(path)?, |row| {
        rows.push(row);
        Ok(())
    })?;
    Ok(rows)
}

impl Row {
    fn from_columns(counts: [u8; 10], cols: &[Vec<i32>], row: usize) -> Self {
        Self {
            counts,
            squares: std::array::from_fn(|i| cols[i][row] as u8),
            kings: [cols[SLOTS][row] as u8, cols[SLOTS + 1][row] as u8],
            state: cols[PIECES][row] as u32,
            fullmove: cols[FULLMOVE][row] as u32,
        }
    }
    fn decode(&self) -> Result<Chess> {
        let mut s = Setup::empty();
        let state = self.state;
        s.turn = if state & 1 == 0 { White } else { Black };
        let flip = if s.turn == Black { 56 } else { 0 };
        let mut put = |i: usize, piece: Piece| -> Result<()> {
            let slot = if i < SLOTS {
                self.squares[i]
            } else {
                self.kings[i - SLOTS]
            } as u32;
            if slot >= 64 {
                return Err("invalid square".into());
            }
            let sq = if i >= SLOTS {
                slot
            } else {
                slot % 8 * 8 + slot / 8
            };
            s.board.set_piece_at(Square::new(sq ^ flip), piece);
            Ok(())
        };
        let counts = self.counts;
        if counts.iter().map(|&c| usize::from(c)).sum::<usize>() != SLOTS {
            return Err("invalid material".into());
        }
        let mut i = 0;
        for j in ORDER {
            let color = if j < 5 { s.turn } else { !s.turn };
            for _ in 0..counts[j] {
                put(i, Role::ALL[j % 5].of(color))?;
                i += 1;
            }
        }
        put(SLOTS, Role::King.of(s.turn))?;
        put(SLOTS + 1, Role::King.of(!s.turn))?;
        if s.board.occupied().count() != PIECES {
            return Err("overlapping pieces".into());
        }
        for (i, sq) in CORNERS.into_iter().enumerate() {
            if state & (2 << i) != 0 {
                s.castling_rights.add(sq);
            }
        }
        let ep = (state >> 5) & 15;
        if ep > 8 {
            return Err("invalid ep file".into());
        }
        if ep != 0 {
            s.ep_square = Some(Square::new(if s.turn == White { 40 } else { 16 } + ep - 1));
        }
        s.halfmoves = state >> 9;
        s.fullmoves = NonZeroU32::new(self.fullmove).ok_or("invalid move number")?;
        Ok(s.position(CastlingMode::Standard)?)
    }
}
struct Span {
    end: usize,
    group: usize,
    start: usize,
    counts: [u8; 10],
}
pub(crate) struct Book {
    file: SerializedFileReader<File>,
    spans: Vec<Span>,
}
impl Book {
    pub fn open(path: &Path, mut matches: impl FnMut([u8; 10]) -> bool) -> Result<Self> {
        if !path.is_file() {
            return Err("missing Fishtest book, run tablebase-3 prepare-book".into());
        }
        let file = open(path)?;
        let mut spans = Vec::new();
        let mut end = 0;
        for i in 0..file.num_row_groups() {
            let g = file.get_row_group(i)?;
            let cols = columns(&*g, MATERIAL..COLUMNS)?;
            let mut start = 0;
            while start < cols[0].len() {
                let counts = material(&cols, start);
                // Restrict each binary search to the equal prefix of the
                // preceding columns so its predicate is monotone.
                let mut len = cols[0].len() - start;
                for col in &cols {
                    len = col[start..start + len].partition_point(|&v| v == col[start]);
                }
                if matches(counts) {
                    end += len;
                    spans.push(Span {
                        end,
                        group: i,
                        start,
                        counts,
                    });
                }
                start += len;
            }
        }
        Ok(Self { file, spans })
    }
    // Verify the complete file before atomically installing it.
    pub(super) fn verify(&self, rows: &[Row]) -> Result<()> {
        if rows.len() != self.len() {
            return Err("wrong position count".into());
        }
        let mut expected = rows.iter();
        read_rows(&self.file, |row| {
            if Some(&row) != expected.next() || Row::pack(&row.decode()?) != row {
                return Err("book round trip mismatch".into());
            }
            Ok(())
        })
    }

    pub fn len(&self) -> usize {
        self.spans.last().map_or(0, |s| s.end)
    }
    pub fn sample(&self, indices: &[usize]) -> Result<Vec<Chess>> {
        let mut selected = Vec::with_capacity(indices.len());
        for (out, &index) in indices.iter().enumerate() {
            let i = self.spans.partition_point(|s| s.end <= index);
            let span = &self.spans[i];
            let offset = if i == 0 { 0 } else { self.spans[i - 1].end };
            selected.push((span.group, span.start + index - offset, span.counts, out));
        }
        selected.sort_unstable();
        let mut result = vec![Chess::default(); indices.len()];
        for batch in selected.chunk_by(|a, b| a.0 == b.0) {
            let g = self.file.get_row_group(batch[0].0)?;
            let cols = columns(&*g, 0..MATERIAL)?;
            for &(_, row, counts, out) in batch {
                result[out] = Row::from_columns(counts, &cols, row).decode()?;
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::{EnPassantMode, fen::Fen};
    #[test]
    fn exact_round_trip_and_filter() -> Result<()> {
        let mut positions = Vec::new();
        for fen in [
            "r3k2r/1p6/8/3pP3/8/8/1P6/R3K2R w KQkq d6 0 17",
            "r3k2r/1p6/8/8/3Pp3/8/1P6/R3K2R b KQkq d3 0 21",
            "4k3/pppp4/8/8/8/8/PPPP4/4K3 b - - 8 44",
            "4k3/ppp5/8/8/8/8/PPP5/Q2QK3 w - - 4 32",
        ] {
            positions.push(
                fen.parse::<Fen>()?
                    .into_position::<Chess>(CastlingMode::Standard)?,
            );
        }
        let mut rows: Vec<_> = positions.iter().map(Row::pack).collect();
        let path = std::env::temp_dir().join(format!("book-{}.parquet", fastrand::u64(..)));
        save(&path, &rows, 1)?;
        assert_eq!(checkpoint(&path)?, rows);
        fs::remove_file(&path)?;
        rows.sort_unstable();
        save(&path, &rows, 19)?;
        let book = Book::open(&path, |_| true)?;
        book.verify(&rows)?;
        let pawns = Book::open(&path, |m| m[0] + m[5] == SLOTS as u8)?;
        fs::remove_file(path)?;
        assert_eq!(pawns.len(), 1);
        let fen = |p: &Chess| Fen::from_position(p, EnPassantMode::Always).to_string();
        assert_eq!(fen(&pawns.sample(&[0])?[0]), fen(&positions[2]));
        let mut expected: Vec<_> = positions.iter().map(fen).collect();
        let mut observed: Vec<_> = book.sample(&[2, 0, 3, 1])?.iter().map(fen).collect();
        expected.sort();
        observed.sort();
        assert_eq!(observed, expected);
        Ok(())
    }
}
