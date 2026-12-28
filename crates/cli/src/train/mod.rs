//! Train from canonical solver labels, or sample known probes for classes
//! whose storage has no full king-pair layout.
mod net;
use crate::{Result, positions};
use burn::tensor::Device;
use fastrand::Rng;
use shakmaty::{Color::*, Position, Role::King};
use std::{fs, path::Path};
use tablebase_3::Target;
use tablebase_probe::{
    Tablebase, Wdl,
    compression::{ILLEGAL, train::features},
    index::{Indexed, PLANE},
    material::Material,
};

struct Config {
    device: Device,
    seed: u64,
    steps: usize,
    batch: usize,
    weights_only: bool,
}

fn example<const N: usize>(
    mat: Material<N>,
    i: usize,
    squares: [usize; N],
    mut label: usize,
    f: &mut [u16; 25],
) -> (usize, usize) {
    // The network learns White's perspective. Solver and probe labels are relative.
    if i & 4096 != 0 && label != 0 {
        label = 3 - label;
    }
    (features(mat, i, squares, f).len(), label)
}

fn full<const N: usize>(config: &Config, mat: Material<N>, labels: Vec<u8>) -> Result<Vec<u8>>
where
    Material<N>: Indexed<N>,
{
    let layout = mat.layout();
    let weights = net::fit(config, |rng, f| {
        loop {
            let i = rng.usize(..labels.len());
            let v = labels[i];
            if v != ILLEGAL {
                let squares = layout.planes[i / PLANE].extra.map(|s| s.to_usize());
                return example(
                    mat,
                    i,
                    squares,
                    if v == 0 { 0 } else { 1 + usize::from(v % 2) },
                    f,
                );
            }
        }
    })?;
    if config.weights_only {
        return Ok(weights);
    }
    Ok(tablebase_probe::compression::train::finish(
        mat, labels, weights,
    )?)
}

fn sampled<const N: usize>(config: &Config, mat: Material<N>, tb: &Tablebase) -> Result<Vec<u8>> {
    let mut rng = Rng::with_seed(config.seed);
    let pieces = mat.with_kings();
    let mut pool = Vec::new();
    for _ in 0..1_000_000 {
        let pos = positions::sample(&mut rng, &pieces);
        let Ok(result) = tb.probe_wdl(&pos) else {
            continue;
        };
        let label = match result {
            Wdl::Draw => 0,
            Wdl::Win => 1,
            Wdl::Loss => 2,
        };
        let board = pos.board();
        let i = usize::from(pos.turn() == Black) * 4096
            + board.king_of(White).unwrap().to_usize() * 64
            + board.king_of(Black).unwrap().to_usize();
        let mut left = board.occupied();
        let squares = mat.pieces().map(|p| {
            let s = (board.by_piece(p) & left).first().unwrap();
            left.discard(s);
            s.to_usize()
        });
        pool.push((i, squares, label));
        if pool.len() == 65536 {
            break;
        }
    }
    if pool.is_empty() {
        return Err("no known WDL samples in installed tables".into());
    }
    eprintln!("{} known examples, exporting weights only", pool.len());
    net::fit(config, |rng, f| {
        let &(i, squares, label) = rng.choice(&pool).unwrap();
        example(mat, i, squares, label, f)
    })
}

pub(super) fn run(args: &[String], default: &Path) -> Result<()> {
    const HELP: &str =
        "usage: train-nnue --table NAME [--tables FILE] [--out FILE] [--weights-only]
                  [--steps 145000] [--batch-size 1024] [--seed 712]
Train on the GPU with Burn. Defaults to scratch/nnue/NAME.model.
Four- and five-piece classes use full solves. --weights-only skips calibration.
Three- and partial six-piece classes sample known WDL and always export .weights.";
    let mut name = None;
    let mut tables = default;
    let mut out = None;
    let mut steps = 145000;
    let mut batch = 1024;
    let mut seed = 712;
    let mut weights_only = false;
    let mut args = args.iter();
    while let Some(key) = args.next() {
        match key.as_str() {
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            "--weights-only" => weights_only = true,
            "--table" => name = Some(args.next().ok_or(HELP)?),
            "--tables" => tables = Path::new(args.next().ok_or(HELP)?),
            "--out" => out = Some(std::path::PathBuf::from(args.next().ok_or(HELP)?)),
            "--steps" => steps = args.next().ok_or(HELP)?.parse()?,
            "--batch-size" => batch = args.next().ok_or(HELP)?.parse()?,
            "--seed" => seed = args.next().ok_or(HELP)?.parse()?,
            _ => return Err(HELP.into()),
        }
    }
    if steps == 0 || batch == 0 {
        return Err(HELP.into());
    }
    let name = name.ok_or(HELP)?;
    let pieces = positions::material(name)?;
    let device = Device::wgpu(Default::default()).autodiff();
    eprintln!(
        "Training {name} on Burn WGPU {} with seed {seed}",
        device
            .identity()
            .map(|id| id.name)
            .unwrap_or_else(|| "unknown adapter".into())
    );
    let weights_only = weights_only || matches!(pieces.len(), 3 | 6);
    let config = Config {
        device,
        seed,
        steps,
        batch,
        weights_only,
    };
    let tb = Tablebase::load(tables)?;
    let data = if pieces.len() == 3 {
        let p = pieces.iter().find(|p| p.role != King).unwrap();
        sampled(&config, Material::new([*p]), &tb)?
    } else {
        let target = Target::from_pieces(&pieces)?;
        match target {
            Target::Pair(m) => full(&config, m, target.training_labels(&tb)?)?,
            Target::Triple(m) => full(&config, m, target.training_labels(&tb)?)?,
            Target::Quad(m) if tb.has_dtz(m.key()).is_some() => sampled(&config, m, &tb)?,
            _ => return Err("no installed samples for this class".into()),
        }
    };
    let suffix = if weights_only { "weights" } else { "model" };
    let path = out
        .unwrap_or_else(|| crate::workspace_root().join(format!("scratch/nnue/{name}.{suffix}")));
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    crate::publish(&path, |temp| fs::write(temp, data))
}
