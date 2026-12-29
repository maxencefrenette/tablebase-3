## Tablebase 3

This is a highly optimized chess end-game tablebase that seeks to gain as much elo as possible in Stockfish while using less than 2GB of storage.

### Elo gains

Benchmark with Stockfish 12 NNUE on both sides, probing enabled versus disabled, at 1s + 10ms per move. Each tier played both colors from the same 480 10-piece positions drawn from 10 million Fishtest endgames.

![Endgame Elo gain over raw Stockfish by cumulative storage, with paired 95% confidence intervals](docs/frontier.svg)

### Win, draw and loss coverage

![Estimated number of positions with known WDL by piece count, on a logarithmic scale](docs/coverage-absolute.svg)

![Estimated percentage of positions with known WDL by piece count](docs/coverage-relative.svg)
