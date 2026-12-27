## Tablebase 3

This is a highly optimized chess end-game tablebase that seeks to gain as much elo as possible in Stockfish while using less than 1Gb of storage.

![Endgame Elo gain over raw Stockfish by cumulative storage, with paired 95% confidence intervals](docs/frontier.svg)

### Win, draw and loss coverage

<p>
  <img src="docs/coverage-absolute.svg" width="49%" alt="Estimated number of positions with known WDL by piece count, on a logarithmic scale">
  <img src="docs/coverage-relative.svg" width="49%" alt="Estimated percentage of positions with known WDL by piece count">
</p>

Each board and side to move counts separately. The estimates start from theoretical placement counts for each material class. A fixed-seed sample estimates the legal fraction and, for partial six-piece tables, how often a probe returns a known result. Counts include rule-based answers and assume a reset halfmove clock, no castling rights and no en passant rights.

Regenerate both charts from the active archive in `data/tablebase/` with

```sh
cargo run --release -p tablebase-3 -- coverage-charts
```
