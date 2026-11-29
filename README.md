# Duckfish

Duckfish is a free UCI engine for [Duck Chess](https://duckchess.com/), derived
from [Stockfish](https://github.com/official-stockfish/Stockfish). It keeps the
Stockfish framework (UCI handling, threading, transposition table, search
structure, time management) and adapts move generation, search and evaluation
to duck chess. It plays duck chess only; regular chess is not supported.

Like Stockfish, Duckfish does not include a graphical user interface. Use it
with a UCI-compatible GUI or tool that supports duck chess, or on the command
line.

## Duck chess rules

Duck chess is chess with one extra, neutral piece: the duck.

* Every move consists of a normal piece move followed by placing the duck on
  any empty square. The duck has to move; it may not stay on its square. In the
  start position there is no duck on the board, and White places it with the
  first move.
* The duck blocks all pieces: it can be neither captured nor jumped over by
  sliders (knights jump over it as over any piece), and pawns cannot push to or
  through it.
* There is no check. Kings may move to attacked squares, castling is allowed
  out of, through and into attacked squares, and pinned pieces may move freely.
  Castling requires the squares between king and rook (and their destination
  squares) to be free of pieces and the duck.
* En passant is allowed as in chess, unless the duck occupies the en passant
  square.
* The game is won by **capturing the enemy king**.
* A player who has no legal move (stalemate) **wins**.
* The 50-move rule and threefold repetition are draws.

## Compiling

A C++17 compiler (GCC, Clang or MinGW) and GNU make are required.

```
cd src
make -j profile-build
```

This builds the executable `src/duckfish` (`duckfish.exe` on Windows) for the
native architecture. To build for a specific CPU, pass `ARCH`, for example
`make -j profile-build ARCH=x86-64-avx2`; `make help` lists all architectures
and compilers. `make -j build` skips the profile-guided optimization step.

The default evaluation network (`src/nn-*.nnue`) is embedded in the binary, so
no network file has to be downloaded.

## Usage

Duckfish speaks the [UCI protocol](https://backscattering.de/chess/uci/).
Duck chess GUIs and tools that were written for other duck chess engines
usually select the variant with `setoption name UCI_Variant value duck`;
Duckfish accepts this, but always plays duck chess.

```
uci
setoption name Threads value 4
setoption name Hash value 256
position startpos moves e2e4,e4d5
go movetime 1000
```

### Move notation

A move is the piece move in UCI coordinate notation, followed by a comma, the
destination square of the piece move and the square on which the duck is
placed. This is the notation used by Fairy-Stockfish and other duck chess
tools:

```
e2e4,e4d5      pawn e2-e4, then the duck goes to d5
e7e8q,e8a3     promotion to a queen, duck to a3
e1g1,g1e3      castling (e1h1,h1e3 with UCI_Chess960)
```

As input, the shorter form `e2e4@d5` is accepted as well.

In FENs the duck is written as `*`, for example
`rnbqkbnr/pppppppp/8/8/4*3/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1`.

Since there is no check in duck chess, a mate score means that a king capture
(or a winning stalemate) can be forced in the given number of moves.

### UCI options

* `Threads` (default 1): the number of search threads.
* `Hash` (default 16): the size of the transposition table in MB.
* `Clear Hash`: clears the transposition table and the search histories.
* `Ponder` (default false): lets the GUI use pondering.
* `MultiPV` (default 1): the number of principal variations to search and
  output.
* `Skill Level` (0-20, default 20), `UCI_LimitStrength`, `UCI_Elo`: weaken the
  engine. The Elo scale is inherited from Stockfish and has not been
  calibrated for duck chess.
* `Move Overhead` (default 10): time in milliseconds reserved per move for
  network and GUI delays.
* `nodestime` (default 0): use searched nodes instead of wall time for time
  management (as in Stockfish).
* `UCI_Chess960` (default false): (double) Fischer Random duck chess.
* `UCI_Variant` (only value: `duck`): for compatibility with tools that select
  the variant with this option.
* `UCI_ShowWDL` (default false): adds win/draw/loss estimates to the search
  output. They are based on a simple model that has not been fitted to duck
  chess games.
* `EvalFile` (default: the embedded network): path to a network file. With an
  empty value, Duckfish uses its small hand-crafted evaluation instead.
* `NumaPolicy`, `Debug Log File`: as in Stockfish.

### Other commands

As in Stockfish, Duckfish understands a few non-UCI commands:

* `bench`: searches a fixed set of duck chess positions and prints the
  number of searched nodes (the bench signature). Every commit that changes
  the search or the evaluation states the new signature in its message
  (`Bench: <n>`).
* `go perft <depth>`: counts the leaf nodes of the move generation tree.
* `d`: shows the current position.
* `eval`: shows the evaluation of the current position.
* `flip`, `compiler`, `speedtest`, `help`.

## Implementation notes

[docs/techniques.md](docs/techniques.md) describes the duck chess specific
search, move ordering and evaluation techniques in more detail.

* Moves are 32 bits wide; bits 16-21 hold the duck square, the lower 16 bits
  are the usual Stockfish move.
* The duck square is part of the position state and of the hash key, and is
  included in the occupancy, so attack generation treats it as a blocker.
* Piece moves are generated first and then combined with all squares available
  for the duck, which gives roughly 1000-2000 moves per position. The move
  picker orders the duck squares of a piece move with a dedicated duck history
  and a cheap static prior instead of sorting all moves.
* The search adds duck specific pruning on top of the Stockfish techniques,
  such as a limit on the number of duck squares tried per piece move and
  pruning of duck squares that do not block a known refutation.
* The default evaluation is an NNUE network whose output is used directly.
  When no network is loaded, a small hand-crafted evaluation is used. There
  are no endgame tablebases.

## Testing

The `tests` directory contains the generic test scripts, run from `src`
after building:

```
../tests/signature.sh        # bench signature
../tests/perft.sh            # move generation
../tests/reprosearch.sh      # search reproducibility
python3 ../tests/instrumented.py --none ./duckfish
```

`perft.sh` and `reprosearch.sh` need `expect`.

## Strength

Matches against [WakWak](https://github.com/Silverrzz/wakwak), the other strong duck chess engine
(commit `a5b3ee8`, built from source with its default network, used only as a black-box opponent).
Duckfish is this version (bench 841320, embedded network `nn-5b4b09aaf432`,
`make -j build ARCH=x86-64-avx2`, no PGO).

Setup: the duck chess fork of [fastchess](https://github.com/Silverrzz/fastchess) (commit `cfa3671`), 1 thread and 16 MB hash per engine,
[`Duck-Balanced-Openings.epd`](https://github.com/Silverrzz/wakwak-books) with each opening played with both colours, four games at a time on a
4-core cloud VM. Elo is Duckfish's, with a 95% interval from the pentanomial of game pairs. W/D/L is
from Duckfish's point of view. No crashes, illegal moves, disconnects or time losses.

| Match | Time control | Games | Elo | W / D / L | Pentanomial |
|---|---|---|---|---|---|
| Duckfish vs WakWak | 10+0.1 | 800 | **+79.1 ± 20.4** | 367 / 245 / 188 | [24, 51, 133, 106, 86] |
| Duckfish vs WakWak | 20+0.2 | 400 | **+41.9 ± 27.7** | 156 / 136 / 108 | [18, 30, 64, 62, 26] |
| Duckfish search with WakWak's evaluation network vs WakWak | 10+0.1 | 800 | **+192.6 ± 22.5** | 475 / 253 / 72 | [5, 29, 75, 140, 151] |
| Duckfish search with WakWak's evaluation network vs WakWak | 20+0.2 | 400 | **+209.9 ± 29.4** | 240 / 136 / 24 | [0, 8, 43, 74, 75] |

The pentanomial lists the game pairs scoring 0, 0.5, 1, 1.5 and 2 points.

The last two rows isolate the search: both sides use the same evaluation network, so the difference
comes from the search, time management and speed. For this, Duckfish was built with an experimental
loader for WakWak's network (local build, not part of this repository, scale not tuned). Its raw
evaluation was checked against WakWak's own output. That variant is about 40% slower than the
release (about 0.76 M nodes/s in `bench` against 1.2 to 1.3 M); WakWak's own `bench` runs at about
0.43 M nodes/s, but the two engines count nodes differently, so this is not a like-for-like speed
comparison. All numbers are from a cloud VM and will differ on other hardware.

## Terms of use

Duckfish, like Stockfish, is free software distributed under the
**GNU General Public License version 3** (GPL v3). Essentially, you may
distribute, modify and use it, also commercially, but if you distribute a
binary, you must also make the complete source code (including your changes)
available under the same license. See [Copying.txt](Copying.txt) for the full
license text.

## Credits

Duckfish is built on the work of the Stockfish developers, who are listed in
[AUTHORS](AUTHORS). Stockfish itself was derived from Glaurung 2.1 by Tord
Romstad.
