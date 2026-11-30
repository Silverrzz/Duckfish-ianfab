# Duck chess techniques in Duckfish

Duckfish keeps the search of Stockfish (alpha-beta with iterative deepening,
aspiration windows, transposition table, histories, late move reductions,
singular extensions, null move pruning, ProbCut, Lazy SMP) and changes what
duck chess requires. This page describes these changes on a high level. The
code is the reference for the details.

Duck chess changes the shape of the search tree in three ways:

* **Branching factor.** Every move is a piece move plus a duck square, so a
  position has about 1000 to 2000 moves instead of about 35. Most duck squares
  of a piece move are nearly equivalent, and a few matter a lot.
* **No check.** A king can be left en prise. The game ends when a king is
  captured, and a player without a legal move wins.
* **The duck can block.** One duck square can stop a threat, so a slider attack
  on the king is often harmless while a knight or pawn attack is not.

Most of the techniques below deal with one of these three points.

## Overview

The first group is, as far as we know, new in Duckfish: these ideas are not
used in [WakWak](https://github.com/Silverrzz/wakwak) (commit `a5b3ee8`), the
other strong duck chess engine. The second group shares its idea with WakWak
or with general engine practice, and Duckfish implements it in its own code.
Some of these follow WakWak closely, see [Credits](#credits).

| Technique | Area |
|---|---|
| Lazy duck expansion | move ordering |
| Duck square dominance | move ordering / pruning |
| Learned static duck prior | move ordering |
| Duck killer and previous duck square | move ordering |
| Hard and soft king threats | search |
| Quiescence search under king threats | search |
| Winning stalemates in pruning | search |

| Shared idea, own implementation | Area |
|---|---|
| King-safe duck squares only | move generation |
| Duck-free table (duckless hashing) | transposition |
| Refutation pruning | pruning |
| Duck histories | move ordering |
| History updates per piece move | move ordering |
| Limit of duck squares per piece move | pruning |
| Neutral duck squares | move ordering / pruning |
| Duck-aware time management | time management |
| Network architecture (duck and 50-move rows added at evaluation time) | evaluation |
| Lone king endgames | evaluation |

## Move generation and representation

A move is 32 bits wide: the lower 16 bits are the Stockfish move (the *piece
move*), and six more bits hold the duck square. Histories and other tables
that are indexed by moves use the piece move, so they stay small.

The duck is part of the occupancy. All attack and move generation treats it as
a blocker that cannot be captured, without special cases. The duck square is
part of the hash key and of repetition detection.

**King-safe duck squares only.** After a piece move, Duckfish computes the duck
squares after which the opponent cannot capture our king. If no attacker is
left, any square will do. If exactly one slider attacks, only the squares
between it and the king qualify. If a pawn, knight or king attacks, or two
sliders do, no square qualifies. Below the root, only these squares are ever
generated, so moves that hang the king never enter the search. A position in
which every piece move hangs the king is scored as lost at once. A cheap test
skips the full computation for piece moves that cannot expose the king. At the
root all moves are kept, but the unsafe ones come last.

## Move ordering

**Lazy duck expansion.** The search never builds and sorts the full list of
(piece move, duck square) pairs. Each piece move is scored once and kept in a
binary heap, together with the value of its best duck square that has not been
tried yet. When a move is taken from the heap, the picker emits this piece move
with its best duck square and puts the piece move back with its next best
square and a penalty. As a result, the first duck square of every reasonable
piece move comes early, and the second and later squares of the same piece
move come later. Finding the best of the 64 duck values is a vectorized argmax.
In quiescence search and ProbCut only the best duck square of each piece move
is used.

The value of a duck square for a piece move is the sum of several terms:

* **Duck histories.** One history is indexed by side, destination square of
  the piece move and duck square. It learns which duck squares go well with
  which piece moves. A second history is indexed by side and duck square
  alone.
* **Learned static duck prior.** This is a linear model over cheap features of
  the duck square, such as attacks by enemy pieces of each type, enemy pawn
  pushes, distance to both kings, nearness to the old duck square, and distance
  to the edge. Its weights were fitted offline to the values that the search
  found for the duck squares of real positions. It gives a sensible order even
  where the histories are still empty.
* **Duck killer.** The duck square of the best move found by the sibling node
  at the same ply gets a bonus.
* **Previous duck square.** Our own duck square from two plies ago gets a
  bonus. The opponent had to move the duck away from it, and returning it there
  often restores a useful block.
* **Neutral squares.** Squares that do not interfere with any enemy piece,
  pawn push or castling path get a penalty.

**Duck square dominance.** After a piece move, a duck on square A *dominates*
a duck on square B if every opponent move that B prevents is also prevented by
A: moves to B and moves through B by sliders, pawns or castling. The opponent's
replies after A are then a subset of the replies after B. Since the opponent
moves the duck anyway, the positions after the reply do not depend on where our
duck was. Dominated squares are dropped after the first duck square of a piece
move has been searched. All squares that prevent nothing are equivalent, and
only one of them is kept. Squares next to our own king are never dominated,
because there a duck also keeps the opponent's duck off the king's escape
squares. This is done at shallow non-PV nodes. It generalizes the pruning of
neutral duck squares, which only covers the squares that prevent nothing.

**History updates per piece move.** When a move causes a cutoff, the other
duck squares of the same piece move are not penalized in the piece move
histories. Only other piece moves get a malus, and each one only once, however
many of its duck squares were searched. Without this rule, a good piece move
would be punished for its own weak duck squares.

## Transposition and the duck-free table

Two positions that differ only in the duck square often have the same best
move: the duck has to move anyway, and if the full move (piece move and new
duck square) is legal in both positions, it leads to the same position.

**Duck-free table.** Next to the normal transposition table, each search
thread has a small table keyed by the position without the duck. It stores the
best move, a lower bound of its value and the depth. When a node is entered:

* If the stored move is legal, it becomes a hint move. It is tried right after
  the TT move, or in place of a missing TT move.
* If the stored move is not legal because of the duck, the hint is the same
  piece move with its best legal duck square according to the history.
* At non-PV nodes, a deep enough lower bound at or above beta gives a cutoff.
  The 50-move counter is taken into account, so a bound is only reused when
  the counter is in a compatible state.

## Search

**Hard and soft king threats.** Without check, Duckfish replaces the in-check
flag with a threat level for the king of the side to move. The duck is ignored
as a blocker here.

* A threat is **soft** if one slider attacks the king along a line that can
  still be blocked by a new duck square.
* It is **hard** if it cannot be parried by the duck: two attackers, a pawn,
  knight or king attack, or a line whose only blocking square is the current
  duck square (which the duck must leave).

Under a hard threat, the pruning that relies on the static evaluation
(razoring, reverse futility pruning, null move pruning, ProbCut) is skipped,
just as Stockfish skips it when in check. A soft threat does not count as a
check, because the duck parries it.

**Quiescence search under king threats.** Under a hard threat the side to move
does not stand pat. Quiescence search then generates quiet piece moves too,
with all their safe duck squares, so it finds parries such as moving the king
or capturing the attacker. Once one parry avoids the loss, the remaining quiet
moves are skipped. Under a soft threat stand pat works as usual. This lets
quiescence search resolve the king attacks that decide many duck chess games.

**Refutation pruning.** Assume that a piece move was searched with some duck
squares and failed low each time. For each of these searches we know the
opponent's refuting reply (from the child's best move, or else from the
duck-free table). A new duck square can only help if it blocks that reply,
that is, if it lies on the path of the reply's piece move or on the reply's
own duck square. Duckfish keeps, per piece move, the intersection of these
blocking sets over all failed duck squares, and skips a new duck square that
lies outside the intersection, so a square has to block every refutation seen
so far. Castling replies and unknown replies reset the set.

The rule applies at non-PV nodes, at PV nodes after two duck squares of a
piece move have been searched, and at the root. With about 1500 root moves,
most of which are duck "twins" of a few piece moves, pruning there saves a
large part of each iteration. A root move pruned this way is moved to the end
of the list, so a stale score from the previous iteration does not influence
the move order.

**Limit of duck squares per piece move.** After a number of duck squares of
the same piece move, the rest of that piece move is skipped. The limit grows
with depth, for captures, when the evaluation is improving, and with the duck
history of the move.

**Winning stalemates.** A side without a legal move wins in duck chess, so a
material deficit can be a winning plan. SEE pruning of captures is skipped
when the side to move is behind and the moving piece is its last piece besides
the king and pawns, because giving it up may lead to a stalemate win. In the
other direction, the usual restriction of shallow-depth pruning to positions
with non-pawn material is dropped: zugzwang is rare in duck chess (the duck
move almost always gives a free tempo), and pawn endgames have a large
branching factor too.

**Static exchange evaluation** places the duck on the move's duck square
before the exchange is evaluated, so a duck square that blocks a recapture is
taken into account.

**Root.** The root move list holds every (piece move, safe duck square) pair.
Root moves are found by a two-level index (piece move, then duck square), and
sorting uses an insertion sort with a fallback, because the list is long and
mostly sorted. The best move counts as stable as long as its piece move stays
the same, even if its duck square changes.

## Time management

Duck chess games are longer than chess games, so the optimum time per move is
half of Stockfish's. In the best move instability term, a change of only the
duck square counts half as much as a change of the piece move.

## Evaluation

**Network.** The evaluation is an NNUE network whose output is used directly,
without hand-crafted terms. The accumulator has the usual 768 piece-square
inputs per perspective, with horizontal mirroring. The duck square and the
50-move counter are **not** accumulator inputs. Instead, each adds one row of
weights (for the duck square, oriented to each perspective, and for a bucket
of the 50-move counter) to the accumulator when a position is evaluated. A
duck move therefore costs no accumulator update, although the network still
sees the duck. This matters because every move in duck chess moves the duck. A
small head (16 and 32 neurons) produces the output. WakWak's network uses the
same input scheme: duck and 50-move rows added at evaluation time, horizontal
mirroring and pairwise multiplication.

**Hand-crafted evaluation.** Without a network, a small hand-crafted
evaluation is used. It counts the attacks of the side to move with the duck as
a blocker and the attacks of the opponent without it, because the side to move
will move the duck. King threats are scored by the same soft and hard levels
as in the search.

**Lone king endgames.** On top of either evaluation, positions where one side
has only its king get a bonus for driving that king into a corner, bringing the
other king close and taking away its safe squares. Since one pawn can be
blockaded by the duck forever, the bonus is reduced when the strong side has
only pawns. This idea is adapted from Fairy-Stockfish.

## Credits

Duckfish is built on Stockfish. Several of the shared ideas above were first
described by the WakWak developers in their
[documentation](https://github.com/Silverrzz/wakwak/tree/master/docs).
Duckfish arrived at the core of some of them independently and refined them
after reading that documentation; others it took from there. Duckfish
implements all of them in its own code and tunes them on its own evaluation.

Found independently, refined after reading WakWak's documentation:

* **Duckless hashing.** The duck-free table with its move hint was Duckfish's
  own. The cutoff with a stored lower bound was added after reading WakWak's
  description and uses the same conditions (a lower bound only, non-PV nodes,
  sufficient depth, the stored full move is legal).
* **Refutation pruning.** Skipping a further duck square of a piece move that
  does not block the reply which refuted an earlier one was Duckfish's own,
  with the same blocking squares as in WakWak (the path of the reply's piece
  move and its duck square). Collecting the refutations of all searched duck
  squares of a piece move was added after reading WakWak's description. The
  rule that a new duck square has to block all known refutations, which is
  also WakWak's rule, came from Duckfish's own search statistics.
* **Neutral duck squares.** Keeping only one of the squares that take away no
  move of the opponent (the one with the best history) was part of the duck
  square dominance from the start. After reading WakWak's description, this
  was restricted to the same conditions as in WakWak (non-PV nodes, depth 8
  or less, no decisive bounds), and neutral squares, with the same definition
  as in WakWak, got an ordering penalty.
* **Duck-aware time management.** Counting only changes of the piece move as
  best move changes was Duckfish's own. Counting changes of only the duck
  square with half weight came after WakWak's duck stability was known.

Taken from WakWak's documentation:

* **The limit of duck squares per piece move.**
* **The duck square history** indexed by side and duck square alone (the duck
  history indexed by destination and duck square is Duckfish's own).
* **The input scheme of the network:** horizontal mirroring, duck and 50-move
  rows added at evaluation time, pairwise multiplication and a small dense
  head. Duckfish's first networks had the duck square as an accumulator input.

Duck square dominance, the hint with a replaced duck square, the reply
fallback from the duck-free table and the 50-move handling of the duck-free
table are Duckfish's own.
