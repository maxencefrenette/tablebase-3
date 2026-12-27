## Tablebase 3

This is a highly optimized chess end-game tablebase that seeks to gain as much elo as possible in Stockfish while using less than 1Gb of storage.

### Elo gains

This is measures on Stockfish 17.1 at 1s+10ms using a 12-piece endgame opening book of 10 million positions.

![Endgame Elo gain over raw Stockfish by cumulative storage, with paired 95% confidence intervals](docs/frontier.svg)

### Win, draw and loss coverage

<p>
  <img src="docs/coverage-absolute.svg" width="49%" alt="Estimated number of positions with known WDL by piece count, on a logarithmic scale">
  <img src="docs/coverage-relative.svg" width="49%" alt="Estimated percentage of positions with known WDL by piece count">
</p>
