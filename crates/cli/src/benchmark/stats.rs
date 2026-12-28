//! Score both colors together and bootstrap paired differences by opening.
use super::Game;
use fastrand::Rng;
pub(super) fn elo(score: f64) -> f64 {
    400.0 * (score / (1.0 - score)).log10()
}

fn report(results: [usize; 3], pairs: &[usize], verbose: bool, conditional: bool) {
    let score = pairs.iter().sum::<usize>() as f64 / (4 * pairs.len()) as f64;
    let [losses, draws, wins] = results;
    if verbose {
        let mut histogram = [0usize; 5];
        for &p in pairs {
            histogram[p] += 1;
        }
        println!("Pair counts for 0, 0.5, 1, 1.5, 2 points {histogram:?}");
    }
    println!(
        "Candidate W/D/L {wins}/{draws}/{losses} | score {:.2}%",
        score * 100.0
    );
    let ci = match bootstrap(pairs, None) {
        Some([lo, hi]) => format!("95% paired bootstrap CI [{:+.1}, {:+.1}]", lo, hi),
        None => "CI unavailable (no variation between pairs)".to_owned(),
    };
    let label = if conditional {
        "Conditional replay"
    } else {
        "Endgame"
    };
    println!("{label} Elo {:+.1} | {ci}", elo(score));
}

// Resample complete opening pairs with the same draw for both versions.
// The delta is a difference of Elo transforms, not Elo of a score difference.
fn bootstrap(scores: &[usize], old: Option<&[usize]>) -> Option<[f64; 2]> {
    if old == Some(scores)
        || (scores.iter().all(|p| *p == scores[0])
            && old.is_none_or(|x| x.iter().all(|p| *p == x[0])))
    {
        return None;
    }
    let mut rng = Rng::with_seed(123);
    let mut draws = Vec::with_capacity(10000);
    let scale = (4 * scores.len()) as f64;
    for _ in 0..10000 {
        let (mut a, mut b) = (0, 0);
        for _ in scores {
            let i = rng.usize(..scores.len());
            a += scores[i];
            if let Some(x) = old {
                b += x[i];
            }
        }
        let mut value = elo(a as f64 / scale);
        if old.is_some() {
            value -= elo(b as f64 / scale);
        }
        if value.is_nan() {
            return None;
        }
        draws.push(value);
    }
    draws.sort_unstable_by(f64::total_cmp);
    Some([draws[250], draws[9749]])
}

fn delta(scores: &[usize], old: &[usize]) {
    let rating = |x: &[usize]| elo(x.iter().sum::<usize>() as f64 / (4 * x.len()) as f64);
    let diff = rating(scores) - rating(old);
    if !diff.is_finite() {
        println!("Delta unavailable at an extreme score");
        return;
    }
    let ci = match bootstrap(scores, Some(old)) {
        Some([lo, hi]) => format!("95% paired bootstrap CI [{lo:+.3}, {hi:+.3}]"),
        None => "CI unavailable (degenerate sample)".to_string(),
    };
    println!(
        "Incumbent {:+.3} Elo | delta {diff:+.3} Elo | {ci}",
        rating(old)
    );
}
fn pair_scores(games: &[&Game]) -> Vec<usize> {
    games
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| pair[0].points + pair[1].points)
        .collect()
}

pub(super) fn summary(
    games: &[&Game],
    reference: &[&Game],
    verbose: bool,
    cardinality: usize,
    conditional: bool,
) {
    let mut results = [0; 3];
    let mut flags = [0; 2];
    for g in games {
        results[g.points] += 1;
        if let Some(side) = g.flagged {
            flags[side] += 1;
        }
    }
    if verbose {
        let hits: u64 = games.iter().map(|g| g.hits).sum();
        let control_hits: u64 = games.iter().map(|g| g.control_hits).sum();
        let interior: u64 = games.iter().map(|g| g.interior).sum();
        let games_hit = games.iter().filter(|g| g.hits != 0).count();
        println!(
            "UCI tbhits {hits} candidate, {control_hits} control | {interior} hits above {cardinality} pieces | {games_hit}/{} games with hits",
            games.len()
        );
        for (j, label) in ["control", "candidate"].iter().enumerate() {
            let plies = games.iter().map(|g| g.plies[j]).sum::<u64>().max(1) as f64;
            let us = games.iter().map(|g| g.micros[j]).sum::<u128>() as f64 / plies;
            let nodes = games.iter().map(|g| g.nodes[j]).sum::<u64>() as f64 / plies;
            println!("{label} | {us:.1} us/move | {nodes:.1} nodes/move");
        }
    }
    if flags != [0, 0] {
        println!("Timeouts: {} control, {} candidate", flags[0], flags[1]);
    }
    let scores = pair_scores(games);
    report(results, &scores, verbose, conditional);
    if !reference.is_empty() {
        let incumbent_flags = reference.iter().filter(|g| g.flagged == Some(1)).count();
        if incumbent_flags > 0 {
            println!("Incumbent timeouts: {incumbent_flags}");
        }
        let changed = games
            .iter()
            .zip(reference)
            .filter(|(a, b)| a.points != b.points)
            .count();
        println!("{changed}/{} game outcomes changed", games.len());
        delta(&scores, &pair_scores(reference));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matched_bootstrap_reuses_opening_indices() {
        let a = [1, 3, 1, 2, 3, 1, 2, 2];
        assert!(bootstrap(&a, Some(&a)).is_none());
        let b = [1, 2, 1, 1, 2, 1, 1, 1];
        let [lo, hi] = bootstrap(&a, Some(&b)).unwrap();
        assert!(lo >= 0.0 && hi > lo);
    }

    #[test]
    fn elo_scale() {
        assert_eq!(elo(0.5), 0.0);
        assert!((elo(0.75) - 190.849).abs() < 0.001);
        assert!((elo(0.25) + elo(0.75)).abs() < 1e-10);
    }
}
