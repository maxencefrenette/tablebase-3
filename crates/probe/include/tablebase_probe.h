#ifndef TABLEBASE_PROBE_H
#define TABLEBASE_PROBE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Call between searches with a NUL-terminated UTF-8 path and a writable limit.
// Pass the top layer path. medium.wdl also loads its sibling small.wdl;
// large.wdl loads both. A missing or mismatched parent fails the load.
// Replaces the process-wide table. Returns its highest piece count (including
// kings) and writes the maximum piece count to request. Coverage can be
// partial even within a supported material class. Failure unloads the table
// and sets both values to zero. Keep mapped files immutable while loaded.
// TB3_BENCHMARK=trace requests at least seven pieces to record misses. The
// value "plain" requests the same range without recording.
int32_t tb3_load(const char* path, int32_t* limit);

// Call once per search after ranking root moves. Pass the root piece count
// and the remaining request limit. Returns a limit for interior WDL probes
// that never exceeds the input. Zero keeps probing disabled.
int32_t tb3_probe_limit(int32_t root_pieces, int32_t limit);

// Concurrent probes take legal positions without castling rights. White and
// black are disjoint occupancy masks. Each piece mask includes both colors.
// Bits run from a1 (0) through h8 (63). Turn is 0 for White or 1 for Black.
// Use the en passant target square for ep, or 64 if absent. The caller
// handles repetition and the live halfmove clock. Both probes return
// INT32_MAX for an unavailable answer. Zero always means a known draw.
typedef int32_t Tb3Probe(uint64_t white, uint64_t black, uint64_t pawn,
                         uint64_t knight, uint64_t bishop, uint64_t rook,
                         uint64_t queen, uint64_t king, int32_t turn, int32_t ep);

// Side-to-move outcome at a reset halfmove clock, +2 win, 0 draw, -2 loss.
// Continue normal search on INT32_MAX. Missing pawn formations and
// unresolved promotion lines return that sentinel, never a guessed score.
Tb3Probe tb3_probe_wdl;

// Signed plies to a capture, pawn move or mate. Positive favors the mover.
// Checkmate returns -1. A known WDL does not guarantee a distance.
Tb3Probe tb3_probe_dtz;

// TB3_BENCHMARK=queries retains the native ceiling and buffers the first
// 65536 probe inputs per search for benchmark-speed. In this mode the next
// call prints "tb3coverage queries" and the buffered inputs, then drains them.
// Otherwise, after the workers stop, print "tb3coverage" and clear recorded material
// keys. The line contains space-separated w: (WDL), d: (DTZ) and i:
// (internal WDL) keys, including attempted lookups that missed.
void tb3_coverage(void);

#ifdef __cplusplus
}
#endif
#endif
