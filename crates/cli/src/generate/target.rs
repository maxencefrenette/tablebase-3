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
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum Codec {
    #[default]
    Auto,
    Dense,
    Packets,
}

impl Target {
    pub fn from_pieces(pieces: &[Piece]) -> Result<Self, &'static str> {
        let extras: Vec<_> = pieces.iter().copied().filter(|p| p.role != King).collect();
        match extras.as_slice() {
            [p] if matches!(p.role, Queen | Rook) => Ok(Self::Slider(Material::new([*p]))),
            [] | [_] => Err("this class is solved by rules and has no stored record"),
            [a, b] => Ok(Self::Pair(Material::new([*a, *b]))),
            [a, b, c] => Ok(Self::Triple(Material::new([*a, *b, *c]))),
            _ => Err("only tables through five pieces are supported"),
        }
    }

    fn key(self) -> usize {
        match self {
            Self::Slider(m) => m.key(),
            Self::Pair(m) => m.key(),
            Self::Triple(m) => m.key(),
        }
    }

    fn name(self) -> String {
        match self {
            Self::Slider(m) => m.name(),
            Self::Pair(m) => m.name(),
            Self::Triple(m) => m.name(),
        }
    }

    fn plan(self, order: &mut Vec<Self>) {
        if order.contains(&self) {
            return;
        }
        match self {
            Self::Slider(_) => (),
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

    fn build(self, tb: &Tablebase, codec: Codec) -> io::Result<Vec<u8>> {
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
            Self::Pair(m) => encode(m, tb, codec),
            Self::Triple(m) => encode(m, tb, codec),
        }
    }

    pub fn generate(self, base: &Path, out: &Path, codec: Codec, budget: u64) -> io::Result<()> {
        let mut tb = if base.try_exists()? {
            Tablebase::load(base)?
        } else {
            sliders::sliders(true)
        };
        let mut order = Vec::new();
        self.plan(&mut order);
        order.pop();
        for dep in order {
            if tb.has_dtz(dep.key()).is_none() {
                let section = dep.build(&tb, Codec::Auto)?;
                let mut records = tb.records().to_vec();
                records.extend(section);
                tb = Tablebase::from_records(records)?;
            }
        }
        let section = self.build(&tb, codec)?;
        let mut writer = format::Writer::new(File::create_new(out)?)?;
        writer.replace(tb.records(), self.key(), &section)?;
        writer.finish()?;
        if out.metadata()?.len() >= budget {
            return Err(io::Error::other("generated tables would reach 1 GB"));
        }
        drop(tb);
        Tablebase::load(out)?;
        Ok(())
    }

    pub fn verify(self, tb: &Tablebase) -> io::Result<()> {
        let mut order = Vec::new();
        self.plan(&mut order);
        for target in order {
            if tb.has_dtz(target.key()).is_none() {
                return Err(io::Error::other(format!("missing table {}", target.name())));
            }
        }
        let dtz = tb.has_dtz(self.key()).expect("plan includes target");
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

fn encode<const N: usize>(mat: Material<N>, tb: &Tablebase, codec: Codec) -> io::Result<Vec<u8>>
where
    Material<N>: Indexed<N>,
{
    let encoder = match codec {
        Codec::Auto => Encoding::select(mat),
        Codec::Dense => Encoding::Dense,
        Codec::Packets => Encoding::Packets(Policy::for_material(mat)),
    };
    let (data, resets) = solve(mat, tb, &[], encoder.pawn_rule());
    check(&data, mat, tb, &[]);
    encoder.encode(mat, &data, &resets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::Color::*;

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
