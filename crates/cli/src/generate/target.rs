//! Rebuild a single class. Captures decrease piece count and promotions
//! decrease pawn count, so a postorder traversal always terminates.
use super::*;
use shakmaty::Piece;
use tablebase_probe::compression::Policy;
mod verify;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Slider(Material<1>),
    Pair(Material<2>),
    Triple(Material<3>),
    Quad(Material<4>),
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum Codec<'a> {
    #[default]
    Auto,
    Dense,
    Packets,
    Model(&'a Path),
}

impl Target {
    pub fn from_pieces(pieces: &[Piece]) -> Result<Self, &'static str> {
        let extras: Vec<_> = pieces.iter().copied().filter(|p| p.role != King).collect();
        match extras.as_slice() {
            [p] if matches!(p.role, Queen | Rook) => Ok(Self::Slider(Material::new([*p]))),
            [] | [_] => Err("this class is solved by rules and has no stored record"),
            [a, b] => Ok(Self::Pair(Material::new([*a, *b]))),
            [a, b, c] => Ok(Self::Triple(Material::new([*a, *b, *c]))),
            [a, b, c, d] => {
                let m = Material::new([*a, *b, *c, *d]);
                if tablebase_probe::compression::slices::Family::new(m).is_some() {
                    Ok(Self::Quad(m))
                } else {
                    Err("use regions in config.yaml and generate --max-men 6 for this material")
                }
            }
            _ if extras.len() <= 8 => {
                Err("use regions in config.yaml and generate --max-men N for sparse classes")
            }
            _ => Err("at most ten pieces are supported"),
        }
    }

    pub fn key(self) -> usize {
        match self {
            Self::Slider(m) => m.key(),
            Self::Pair(m) => m.key(),
            Self::Triple(m) => m.key(),
            Self::Quad(m) => m.key(),
        }
    }

    pub fn name(self) -> String {
        match self {
            Self::Slider(m) => m.name(),
            Self::Pair(m) => m.name(),
            Self::Triple(m) => m.name(),
            Self::Quad(m) => m.name(),
        }
    }

    pub fn plan(self, order: &mut Vec<Self>) {
        if order.contains(&self) {
            return;
        }
        match self {
            Self::Slider(_) => (),
            Self::Quad(m) => {
                let [a, b, c, d] = m.pieces();
                // A capture removes one piece. The triple's own plan also
                // accounts for every promotion before or during that capture.
                for triple in [[a, b, c], [a, b, d], [a, c, d], [b, c, d]] {
                    Self::Triple(Material::new(triple)).plan(order);
                }
            }
            Self::Pair(m) => {
                for p in dependencies(m) {
                    Self::Pair(p).plan(order)
                }
            }
            Self::Triple(m) => {
                let [a, b, c] = m.pieces();
                for pair in [[a, b], [a, c], [b, c]] {
                    Self::Pair(Material::new(pair)).plan(order);
                }
                for p in dependencies(m) {
                    Self::Triple(p).plan(order)
                }
            }
        }
        order.push(self)
    }

    fn build(self, tb: &Tablebase, codec: Codec<'_>) -> io::Result<Vec<u8>> {
        eprintln!("Solving {}", self.name());
        match self {
            Self::Slider(_) => {
                if codec != Codec::Auto {
                    return Err(io::Error::other("slider tables use a fixed bitmap"));
                }
                let base = sliders::sliders(true);
                for r in format::records(base.records()) {
                    let r = r?;
                    if r.key == self.key() {
                        return Ok(base.records()[r.whole].to_vec());
                    }
                }
                Err(io::Error::other("missing generated slider"))
            }
            Self::Pair(m) => encode(m, tb, codec, true),
            Self::Triple(m) => encode(
                m,
                tb,
                codec,
                crate::config::Plan::workspace()?.distances(&m.name()),
            ),
            Self::Quad(m) => {
                if codec != Codec::Auto {
                    return Err(io::Error::other("this class uses a dedicated format"));
                }
                slices::record(m, tb)
            }
        }
    }

    // A fresh solve can need promotions from later tiers. Verification can
    // seed the traversal with classes whose own promotions aren't needed.
    fn complete(self, original: &Tablebase, mut order: Vec<Self>) -> io::Result<Option<Tablebase>> {
        let mut extra = None;
        self.plan(&mut order);
        order.pop();
        for dep in order {
            let tb = extra.as_ref().unwrap_or(original);
            if tb.has_dtz(dep.key()).is_none() {
                let section = dep.build(tb, Codec::Auto)?;
                let mut records = tb.streams().collect::<Vec<_>>().concat();
                records.extend(section);
                extra = Some(Tablebase::from_records(records)?);
            }
        }
        Ok(extra)
    }

    pub fn generate(
        self,
        base: &Path,
        out: &Path,
        codec: Codec<'_>,
        budget: u64,
    ) -> io::Result<()> {
        let tb = if base.try_exists()? {
            Tablebase::load(base)?
        } else {
            sliders::sliders(true)
        };
        let tb = self.complete(&tb, Vec::new())?.unwrap_or(tb);
        let section = self.build(&tb, codec)?;
        let mut writer = format::Writer::new(File::create_new(out)?)?;
        writer.replace(tb.streams(), self.key(), &section)?;
        writer.finish()?;
        if out.metadata()?.len() > budget {
            return Err(io::Error::other(format!(
                "generated archive exceeds its {budget}-byte budget"
            )));
        }
        drop(tb);
        Tablebase::load(out)?;
        Ok(())
    }

    pub(super) fn check_deps(self, tb: &Tablebase) -> io::Result<()> {
        let mut order = Vec::new();
        self.plan(&mut order);
        order.pop();
        for target in order {
            if tb.has_dtz(target.key()).is_none() {
                return Err(io::Error::other(format!("missing table {}", target.name())));
            }
        }
        Ok(())
    }

    /// Canonical solver bytes, including holes. Avoid decoding a compressed
    /// table back to labels, since some codecs synthesize outcomes at lookup.
    #[cfg(feature = "training")]
    pub fn training_labels(self, tb: &Tablebase) -> io::Result<Vec<u8>> {
        self.check_deps(tb)?;
        Ok(match self {
            Self::Pair(m) => solve(m, tb, &[], false).0,
            Self::Triple(m) => solve(m, tb, &[], false).0,
            _ => return Err(io::Error::other("expected a four- or five-piece class")),
        })
    }

    pub fn verify(self, tb: &Tablebase) -> io::Result<()> {
        let dtz = tb
            .has_dtz(self.key())
            .ok_or_else(|| io::Error::other(format!("missing table {}", self.name())))?;
        if dtz || !matches!(self, Self::Triple(_)) {
            self.check_deps(tb)?;
        }
        if let Self::Quad(_) = self {
            // Compare all positions including the unknowns. The encoder
            // checks each decoded packet against the fresh solve.
            let expected = self.build(tb, Codec::Auto)?;
            // Repacking may split one class across tiers. Compare the
            // exact encoded bytes of each placement, independent of order.
            type Segments<'a> = std::collections::BTreeMap<(bool, [shakmaty::Square; 2]), &'a [u8]>;
            fn segments<'a>(
                key: usize,
                streams: impl Iterator<Item = &'a [u8]>,
            ) -> io::Result<Segments<'a>> {
                let mut parts = std::collections::BTreeMap::new();
                for stream in streams {
                    for r in format::records(stream) {
                        let r = r?;
                        if r.key == key {
                            let dtz = r.kind == format::Kind::Distances;
                            for (pair, bytes) in
                                tablebase_probe::compression::slices::segments(&stream[r.payload])
                            {
                                if parts.insert((dtz, pair), bytes).is_some() {
                                    return Err(io::Error::other("duplicate pawn placement"));
                                }
                            }
                        }
                    }
                }
                Ok(parts)
            }
            if segments(self.key(), std::iter::once(expected.as_slice()))?
                != segments(self.key(), tb.streams())?
            {
                return Err(io::Error::other(format!(
                    "{} differs from regenerated records",
                    self.name()
                )));
            }
            println!("Verified {} (regenerated partial records)", self.name());
            return Ok(());
        }
        let checked = if dtz {
            verify::bellman(self, tb)?
        } else {
            verify::regenerate(self, tb)?
        };
        println!(
            "Verified {} on {checked} canonical legal positions ({})",
            self.name(),
            if dtz {
                "Bellman WDL and DTZ"
            } else {
                "regenerated WDL"
            }
        );
        Ok(())
    }
}

pub(super) fn encode<const N: usize>(
    mat: Material<N>,
    tb: &Tablebase,
    codec: Codec<'_>,
    dtz: bool,
) -> io::Result<Vec<u8>>
where
    Material<N>: Indexed<N>,
{
    let encoder = match codec {
        Codec::Auto => Encoding::select(mat, dtz),
        Codec::Model(_) => Encoding::Nnue,
        Codec::Dense => Encoding::Dense,
        Codec::Packets => Encoding::Packets(Policy::for_material(mat, dtz)),
    };
    let (data, resets) = solve(mat, tb, &[], encoder.pawn_rule());
    check(&data, mat, tb, &[]);
    if let Codec::Model(path) = codec {
        return Encoding::encode_nnue(mat, &data, Some(&std::fs::read(path)?));
    }
    encoder.encode(mat, &data, &resets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::Color::*;

    #[test]
    fn known_promotion_outcomes_stop_at_one_ply_but_keep_capture_dependencies() {
        let m = Material::new([Pawn.of(White), Pawn.of(White), Pawn.of(Black)]);
        let target = Target::Triple(m);
        let mut order: Vec<_> = dependencies(m).into_iter().map(Target::Triple).collect();
        let known = order.len();
        assert_eq!(known, 8);
        target.plan(&mut order);
        assert_eq!(order.pop(), Some(target));
        assert!(order[known..].iter().all(|d| matches!(d, Target::Pair(_))));
        for name in ["KPvKP", "KPPvK", "KQvKP", "KQPvK"] {
            assert!(order.iter().any(|t| t.name() == name), "{name}");
        }
    }

    #[test]
    fn promotion_and_capture_dependencies_are_unique_and_ordered() {
        let mut order = Vec::new();
        let target = Target::Triple(Material::new([
            Rook.of(White),
            Pawn.of(White),
            Rook.of(Black),
        ]));
        target.plan(&mut order);
        assert_eq!(order.last(), Some(&target));
        let names: Vec<_> = order.iter().map(|t| t.name()).collect();
        for name in [
            "KRvKR", "KRvKP", "KRPvK", "KQRvKR", "KRRvKR", "KRBvKR", "KRNvKR", "KQvKR",
        ] {
            assert_eq!(names.iter().filter(|n| *n == name).count(), 1, "{name}");
        }
        for (i, &t) in order.iter().enumerate() {
            let mut deps = Vec::new();
            t.plan(&mut deps);
            assert!(deps.iter().all(|d| order[..=i].contains(d)));
        }
    }
}
