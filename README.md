## Tablebase 3

A family of nested chess endgame tablebases. The goal is to maximize Stockfish's average Elo gain across storage budgets from zero to 1 GB.

### Strength per storage budget

![Endgame Elo gain over raw Stockfish by cumulative storage, with paired 95% confidence intervals](docs/frontier.svg)

Small and medium tied on score in 3,024 opening pairs per tier. Large measured 3.96 Elo below medium, with a paired 95% interval from −10.29 to +2.24 Elo. The results leave the ranking uncertain.

We score the family by the **area under the curve divided by 1 GB**. Both axes are linear. The curve starts at raw Stockfish (zero bytes, zero gain), connects the measured points in storage order and stays flat from the largest tier to 1,000,000,000 bytes. We keep dips in the measurements. The tier sizes are free to change.

Each tier plays the same UHO_endgames_4555_v2 positions with both colors against the same Stockfish binary with probing disabled. Each engine gets one thread, a 4 MiB hash and 1 second plus 10 ms per move. We rotate through all six tier orders across blocks of eight openings. The 95% intervals come from 10,000 bootstrap samples of whole openings, keeping all six games together. These estimates apply to this endgame book and time control.

### Win, draw and loss coverage

<p>
  <img src="docs/coverage-absolute.svg" width="49%" alt="Estimated number of positions with known WDL by piece count and tier, on a logarithmic scale">
  <img src="docs/coverage-relative.svg" width="49%" alt="Estimated percentage of positions with known WDL by piece count and tier">
</p>

Each color adds positions first covered by that tier. Read the top of each segment for cumulative coverage, especially on the logarithmic chart. The narrow yellow strip on the right represents about 63.9 billion positions, or 0.274% of six-piece positions.

Each board and side to move counts separately. We estimate legal positions from theoretical placement counts and fixed-seed samples, including rule-based answers and partial six-piece coverage. We assume a reset halfmove clock, no castling rights and no en passant rights.

### Using the tiers

Keep the following files together in `data/tablebase/`. Each file adds material classes and their available distances. The probe library checks the chain of parent digests and memory-maps the required files read-only.

| Tier | Files needed | Total storage |
| --- | --- | ---: |
| small | `small.wdl` | 102.5 MB |
| medium | `small.wdl`, `medium.wdl` | 522.8 MB |
| large | `small.wdl`, `medium.wdl`, `large.wdl` | 992.6 MB |

Build with `cargo build --release -p tablebase-3`. Run `target/release/tablebase-3 generate --six` to solve the family from scratch, which can take hours. To redistribute existing tables, edit [tiers.json](tiers.json) and run `target/release/tablebase-3 generate --tiers`. By default, three- and four-piece classes start in small, five-piece classes in medium and six-piece classes in large. Listed classes override those defaults and bring their dependencies forward.

### Benchmarking

Read commands use the largest installed tier unless you specify `--tier`. Each match worker runs two processes. Reduce `--jobs` on smaller machines. These commands reproduce the setup and book selection used above.

```sh
mise run benchmark-setup
tb=target/release/tablebase-3
$tb benchmark --tier small
$tb coverage-charts
$tb benchmark-frontier --seed 272612 --skip 1000 --pairs 3024 --jobs 11 --save frontier --chart docs/frontier.svg
```

Timed games vary between runs. Redraw a saved run from `data/elo/cache/` with `$tb benchmark-frontier --report frontier --chart docs/frontier.svg`. Repeat `--report` for consecutive ranges of the same shuffled book.

To test a new allocation, save a modified copy of `tiers.json` in `scratch/trial/` and reuse the same engine and opening range. The paired comparison recomputes the area at each family's own sizes.

```sh
$tb generate --tiers --plan scratch/trial/tiers.json --out scratch/trial
$tb benchmark-frontier --dir scratch/trial --seed 272612 --skip 1000 --pairs 3024 --jobs 11 --save trial
$tb benchmark-frontier --report trial --against frontier
```
