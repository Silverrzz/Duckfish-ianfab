/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/


#include "movepick.h"

#include <algorithm>
#include <cassert>
#include <limits>

#include "bitboard.h"
#include "duckorder.h"
#include "misc.h"
#include "position.h"
#include "searchparams.h"

namespace Stockfish {

enum Stages : i8 {
    TT,
    INIT_FIRST_STAGE,
    SECOND_MOVE,

    GOOD_CAPTURE,
    INIT_QUIETS,
    GOOD_QUIET,
    BAD_CAPTURE,
    BAD_QUIET,

    QSEARCH,

    PROBCUT,
};

namespace {

// Returns the duck square with the highest history (plus the per-square bias of
// the node) among the given (non-empty) set of duck squares, the lowest such
// square in case of ties.
inline Square best_duck(const i16* hist, const i16* bias, Bitboard ducks, int& best) {

    assert(ducks);

#if defined(USE_AVX512)
    const __m512i minv = _mm512_set1_epi16(std::numeric_limits<i16>::min());
    const __m512i v0   = _mm512_mask_adds_epi16(minv, __mmask32(ducks), _mm512_loadu_si512(hist),
                                                _mm512_loadu_si512(bias));
    const __m512i v1   = _mm512_mask_adds_epi16(
      minv, __mmask32(ducks >> 32), _mm512_loadu_si512(hist + 32), _mm512_loadu_si512(bias + 32));

    const __m512i mx = _mm512_max_epi16(v0, v1);
    const __m256i mx16 =
      _mm256_max_epi16(_mm512_castsi512_si256(mx), _mm512_extracti64x4_epi64(mx, 1));
    __m128i mx8 = _mm_max_epi16(_mm256_castsi256_si128(mx16), _mm256_extracti128_si256(mx16, 1));
    // Signed maximum via the unsigned minimum of 0x7FFF - x
    mx8  = _mm_sub_epi16(_mm_set1_epi16(0x7FFF), mx8);
    best = 0x7FFF - (_mm_cvtsi128_si32(_mm_minpos_epu16(mx8)) & 0xFFFF);

    const __m512i bestv = _mm512_set1_epi16(i16(best));
    const u64     eq =
      u64(_mm512_cmpeq_epi16_mask(v0, bestv)) | (u64(_mm512_cmpeq_epi16_mask(v1, bestv)) << 32);
    assert(eq);
    return lsb(eq);
#elif defined(USE_AVX2)
    const __m256i bits =
      _mm256_setr_epi16(1 << 0, 1 << 1, 1 << 2, 1 << 3, 1 << 4, 1 << 5, 1 << 6, 1 << 7, 1 << 8,
                        1 << 9, 1 << 10, 1 << 11, 1 << 12, 1 << 13, 1 << 14, i16(1 << 15));
    const __m256i minv = _mm256_set1_epi16(std::numeric_limits<i16>::min());
    __m256i       v[4];

    for (int i = 0; i < 4; ++i)
    {
        const __m256i b = _mm256_set1_epi16(i16(ducks >> (16 * i)));
        const __m256i m = _mm256_cmpeq_epi16(_mm256_and_si256(b, bits), bits);
        const __m256i h =
          _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hist + 16 * i)),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias + 16 * i)));
        v[i] = _mm256_blendv_epi8(minv, h, m);
    }

    __m256i mx  = _mm256_max_epi16(_mm256_max_epi16(v[0], v[1]), _mm256_max_epi16(v[2], v[3]));
    __m128i mx8 = _mm_max_epi16(_mm256_castsi256_si128(mx), _mm256_extracti128_si256(mx, 1));
    // Signed maximum via the unsigned minimum of 0x7FFF - x
    mx8  = _mm_sub_epi16(_mm_set1_epi16(0x7FFF), mx8);
    best = 0x7FFF - (_mm_cvtsi128_si32(_mm_minpos_epu16(mx8)) & 0xFFFF);

    // The squares with the best value as one bitboard (branch free: the vector which
    // holds the first one is not predictable). packs narrows the 16 bit masks to
    // bytes, the permutation restores the order of the squares.
    const __m256i bestv = _mm256_set1_epi16(i16(best));
    const __m256i c0    = _mm256_cmpeq_epi16(v[0], bestv);
    const __m256i c1    = _mm256_cmpeq_epi16(v[1], bestv);
    const __m256i c2    = _mm256_cmpeq_epi16(v[2], bestv);
    const __m256i c3    = _mm256_cmpeq_epi16(v[3], bestv);
    const __m256i p01   = _mm256_permute4x64_epi64(_mm256_packs_epi16(c0, c1), 0xD8);
    const __m256i p23   = _mm256_permute4x64_epi64(_mm256_packs_epi16(c2, c3), 0xD8);
    const u64     eq =
      u64(u32(_mm256_movemask_epi8(p01))) | (u64(u32(_mm256_movemask_epi8(p23))) << 32);
    assert(eq);
    return lsb(eq);
#else
    auto   value  = [&](Square s) { return std::clamp(hist[s] + bias[s], -32768, 32767); };
    Square bestSq = pop_lsb(ducks);
    best          = value(bestSq);

    while (ducks)
    {
        const Square s = pop_lsb(ducks);
        if (value(s) > best)
        {
            best   = value(s);
            bestSq = s;
        }
    }

    return bestSq;
#endif
}

}  // namespace


void LazyMoveList::sift_down(usize hole, u64 k) {

    usize child;

    // heap[size] is a zero sentinel, so the larger child is found without
    // checking whether the right child exists
    while ((child = 2 * hole + 1) < size)
    {
        child += heap[child + 1] > heap[child];

        if (heap[child] <= k)
            break;

        heap[hole] = heap[child];
        hole       = child;
    }

    heap[hole] = k;
}

void LazyMoveList::make_heap() {

    for (usize i = 0; i < count; ++i)
    {
        PieceMoveEntry& e  = entries[i];
        const Square    to = e.move.to_sq();
        int             best;
        const Square    duck = best_duck(duckHist + 64 * to, duckBias, e.ducks, best);

        e.move  = e.move.with_duck(duck);
        heap[i] = key(i, e.value + best);
    }

    size       = count;
    heap[size] = 0;
    heapify();
}

Move LazyMoveList::pop() {

    assert(size);

    const usize     idx  = index(heap[0]);
    PieceMoveEntry& e    = entries[idx];
    const Move      move = e.move;

    e.ducks ^= move.duck_sq();

    // Before the further duck squares of a piece move are tried, the ones
    // dominated by another duck square (see undominated_ducks()) are removed.
    if (e.ducks && domPos && !(domDone[idx / 64] & (u64(1) << (idx % 64))))
    {
        domDone[idx / 64] |= u64(1) << (idx % 64);
        Bitboard       neutral;
        const Bitboard all  = e.ducks | move.duck_sq();
        Bitboard       kept = undominated_ducks(*domPos, move, all, neutral);
        if (neutral && !(neutral & move.duck_sq()))
        {
            int best;
            kept |= best_duck(duckHist + 64 * move.to_sq(), duckBias, neutral, best);
        }
        e.ducks &= kept;
    }

    if (e.ducks && !singleDuck)
    {
        // Replace the top of the heap with the next duck square of the same piece move
        int          best;
        const Square duck = best_duck(duckHist + 64 * move.to_sq(), duckBias, e.ducks, best);

        e.move = move.with_duck(duck);
        sift_down(0, key(idx, e.value + best - restPenalty));
    }
    else
    {
        const u64 last = heap[--size];
        heap[size]     = 0;
        if (size)
            sift_down(0, last);
    }

    return move;
}


MoveArena& MoveArena::get() {
    static thread_local MoveArena arena;
    return arena;
}

ExtMove* MoveArena::acquire() {

    if (chunkIdx < chunks.size() && top + BlockSize <= ChunkSize)
        return chunks[chunkIdx].get() + top;

    // Move on to the next chunk, allocating it if needed
    if (chunkIdx < chunks.size())
        ++chunkIdx;

    if (chunkIdx == chunks.size())
        chunks.emplace_back(new ExtMove[ChunkSize]);

    top = 0;
    return chunks[chunkIdx].get();
}


// Constructors of the MovePicker class. As arguments, we pass information
// to decide which class of moves to emit, to help sorting the (presumably)
// good moves first, and how important move ordering is at the current node.

// MovePicker constructor for the main search and for the quiescence search
MovePicker::MovePicker(const Position&              p,
                       Move                         ttm,
                       Depth                        d,
                       const ButterflyHistory*      mh,
                       const LowPlyHistory*         lph,
                       const CapturePieceToHistory* cph,
                       const PieceToHistory**       ch,
                       const SharedHistories*       sh,
                       const DuckHistory*           dh,
                       int                          pl) :
    pos(p),
    mainHistory(mh),
    lowPlyHistory(lph),
    captureHistory(cph),
    continuationHistory(ch),
    sharedHistory(sh),
    duckHistory(dh),
    ttMove(ttm),
    depth(d),
    ply(pl),
    arena(MoveArena::get()),
    arenaMarker(arena.marker()) {

    first_stage = depth > 0 ? GOOD_CAPTURE : QSEARCH;

    // At the root all legal moves are searched
    filterUnsafe = ply > 0;

    stage = ttm && pos.legal(ttm) && (depth > 0 || pos.capture_stage(ttm)) && king_safe(ttm)
            ? TT
            : INIT_FIRST_STAGE;

    init_neutral();
}

// Neutral duck squares (see neutral_ducks()) are tried late
void MovePicker::init_neutral() {
    for (Bitboard b = neutral_ducks(pos); b;)
        duckBias[pop_lsb(b)] -= SearchParams::MpNeutralPenalty;
}

// MovePicker constructor for ProbCut: we generate captures with Static Exchange
// Evaluation (SEE) greater than or equal to the given threshold.
MovePicker::MovePicker(
  const Position& p, Move ttm, int th, const CapturePieceToHistory* cph, const DuckHistory* dh) :
    pos(p),
    captureHistory(cph),
    duckHistory(dh),
    ttMove(ttm),
    threshold(th),
    arena(MoveArena::get()),
    arenaMarker(arena.marker()) {

    first_stage  = PROBCUT;
    filterUnsafe = true;
    stage =
      ttm && pos.capture_stage(ttm) && pos.legal(ttm) && king_safe(ttm) ? TT : INIT_FIRST_STAGE;

    init_neutral();
}

MovePicker::~MovePicker() { arena.release(arenaMarker); }

bool MovePicker::king_safe(Move m) const {
    return !filterUnsafe || (king_safe_ducks(pos, m) & m.duck_sq());
}

// Assigns a numerical value to each move in a list, used for sorting.
// Captures are ordered by Most Valuable Victim (MVV), preferring captures
// with a good history. Quiet moves are ordered using the history tables.
// The piece part of a move is scored once, the duck placement is then
// scored with the duck history.
template<GenType Type>
void MovePicker::generate_and_score(LazyMoveList& list) {

    static_assert(Type == CAPTURES || Type == QUIETS, "Wrong type");

    const Color us = pos.side_to_move();

    [[maybe_unused]] Bitboard threatByLesser[KING + 1];
    if constexpr (Type == QUIETS)
    {
        threatByLesser[PAWN]   = 0;
        threatByLesser[KNIGHT] = threatByLesser[BISHOP] = pos.threats_by(PAWN);
        threatByLesser[ROOK] =
          pos.threats_by(KNIGHT) | pos.threats_by(BISHOP) | threatByLesser[KNIGHT];
        threatByLesser[QUEEN] = pos.threats_by(ROOK) | threatByLesser[ROOK];
        threatByLesser[KING]  = 0;
    }

    Move  pieceMoves[MAX_PIECE_MOVES];
    Move* last = generate_piece_moves<Type>(pos, pieceMoves);

    const auto* mainHist = Type == QUIETS ? &(*mainHistory)[us] : nullptr;
    const auto* ch0      = Type == QUIETS ? continuationHistory[0] : nullptr;
    const auto* ch1      = Type == QUIETS ? continuationHistory[1] : nullptr;
    const auto* ch2      = Type == QUIETS ? continuationHistory[2] : nullptr;
    const auto* ch3      = Type == QUIETS ? continuationHistory[3] : nullptr;
    const auto* ch5      = Type == QUIETS ? continuationHistory[5] : nullptr;
    const auto* lph =
      Type == QUIETS && ply < LOW_PLY_HISTORY_SIZE ? &(*lowPlyHistory)[ply] : nullptr;
    // Moves are generated into the arena: the piece moves first, followed by
    // the heap and then the space for the bad captures.
    PieceMoveEntry* entries = reinterpret_cast<PieceMoveEntry*>(arena.acquire());

    // In the main search the duck squares are ordered by the duck history plus a
    // cheap learned prior (see DuckOrder::cheap_table())
    if (first_stage == GOOD_CAPTURE && !priorReady)
    {
        alignas(64) i16 tbl[SQUARE_NB];
        DuckOrder::cheap_table(pos, tbl);
        for (int s = 0; s < SQUARE_NB; ++s)
            duckBias[s] = i16(std::clamp(duckBias[s] + tbl[s], -32768, 32767));
        priorReady = true;
    }
    list.init(entries, reinterpret_cast<const i16*>(&(*duckHistory)[us][0][0]), duckBias);

    // Most duck placements of a piece move lead to similar positions. So after
    // the best duck square of a piece move, its other duck squares are tried
    // only after the best duck squares of the other piece moves (unless their
    // piece move is much better). Quiescence search and ProbCut only use the
    // best duck square of every capture.
    list.restPenalty = SearchParams::MpDuckRestPenalty;
    list.singleDuck  = first_stage != GOOD_CAPTURE;
    // Dominated duck squares are skipped only where set_duck_reduction() allows
    // it (and never at the root)
    list.domPos = filterUnsafe && !list.singleDuck && reduceDucks ? &pos : nullptr;
    [[maybe_unused]] usize numMoves = 0;
    const Bitboard         slowFrom = king_safe_slow_from(pos);

    for (Move* pm = pieceMoves; pm != last; ++pm)
    {
        const Move      m             = *pm;
        const Square    from          = m.from_sq();
        const Square    to            = m.to_sq();
        const Piece     pc            = pos.moved_piece(m);
        const PieceType pt            = type_of(pc);
        const Piece     capturedPiece = pos.piece_on(to);
        int             value;

        if constexpr (Type == CAPTURES)
            value = type_of(capturedPiece) == KING && m.type_of() != CASTLING
                    ? (1 << 28)  // Capturing the king wins the game
                    : (*captureHistory)[pc][to][type_of(capturedPiece)]
                        + SearchParams::MpCapturePieceValue * PieceValue[capturedPiece];

        else  // Type == QUIETS
        {
            // histories
            value = 2 * (*mainHist)[m.piece_move()];
            value += (*ch0)[pc][to];
            value += (*ch1)[pc][to];
            value += (*ch2)[pc][to];
            value += (*ch3)[pc][to];
            value += (*ch5)[pc][to];

            // penalty for moving to a square threatened by a lesser piece
            // or bonus for escaping an attack by a lesser piece.
            int v = SearchParams::MpThreat
                  * (bool(threatByLesser[pt] & from) - bool(threatByLesser[pt] & to));
            value += PieceValue[pt] * v;

            if (lph)
                value += 8 * (*lph)[m.piece_move()] / (1 + ply);

            // Bonus for pseudo-checks (moves after which the enemy king is attacked,
            // see Position::gives_check()), like the bonus for checks in chess
            if (pos.gives_check(m, SQ_NONE) && pos.see_ge(m, -SearchParams::MpCheckSee))
                value += SearchParams::MpCheckBonus;
        }

        // The duck squares are scored lazily. Without check, a duck square
        // which does not block an attack on our king loses at once. Such
        // moves are skipped, except at the root, where they are tried last.
        const Bitboard ducks = duck_squares(pos, m);
        const bool     fast =
          !(slowFrom & from) && m.type_of() != CASTLING && m.type_of() != EN_PASSANT;
        assert(!fast || king_safe_ducks(pos, m) == ~Bitboard(0));
        const Bitboard safe = ducks & (fast ? ~Bitboard(0) : king_safe_ducks(pos, m));
        const Bitboard bad  = filterUnsafe ? Bitboard(0) : ducks & ~safe;

        if constexpr (Type == CAPTURES)
            numMoves += popcount(safe | bad);

        if (safe)
            list.add(m, value, safe);
        if (bad)
            list.add(m, value - 200000, bad);
    }

    const usize n    = list.num_entries();
    u64*        heap = reinterpret_cast<u64*>(entries + n);
    list.set_heap(heap);
    list.make_heap();

    ExtMove* end = reinterpret_cast<ExtMove*>(heap + n + 1);  // with the sentinel
    if constexpr (Type == CAPTURES)
    {
        cur = endBadCaptures = end;
        end += numMoves;
    }
    arena.commit(end);
}

// Returns the next move of the list satisfying a predicate function.
// This never returns the TT move, as it was emitted before.
template<typename Pred>
Move MovePicker::select(LazyMoveList& list, Pred filter) {

    while (!list.empty())
    {
        const int  value = list.top_value();
        const Move move  = list.pop();

        if (move != ttMove && move != secondMove && filter(move, value))
            return move;
    }

    return Move::none();
}

// This is the most important method of the MovePicker class. We emit one
// new legal move on every call until there are no more moves left,
// picking the move with the highest score from a list of generated moves.
Move MovePicker::next_move() {

    const int goodQuietThreshold = SearchParams::MpGoodQuiet;
dispatch:
    switch (stage)
    {

    case TT :
        stage = secondMove ? SECOND_MOVE : INIT_FIRST_STAGE;
        return ttMove;

    case SECOND_MOVE :
        stage = INIT_FIRST_STAGE;
        if (secondMove != ttMove && pos.legal(secondMove))
            return secondMove;
        secondMove = Move::none();
        goto dispatch;

    case INIT_FIRST_STAGE :
        generate_and_score<CAPTURES>(captures);
        stage = first_stage;
        goto dispatch;

    case GOOD_CAPTURE :
        if (Move move = select(captures, [&](Move m, int value) {
                if (pos.see_ge(m, -value / SearchParams::MpCaptureSeeDiv))
                    return true;
                *endBadCaptures++ = m;
                return false;
            }))
            return move;

        stage = INIT_QUIETS;
        [[fallthrough]];

    case INIT_QUIETS :
        if (!skipQuiets)
        {
            generate_and_score<QUIETS>(quiets);
            stage = GOOD_QUIET;
            [[fallthrough]];

        case GOOD_QUIET :
            // Moves with a low score are tried after the bad captures
            while (!skipQuiets && !quiets.empty() && quiets.top_value() > goodQuietThreshold)
                if (Move move = quiets.pop(); move != ttMove && move != secondMove)
                    return move;
        }

        stage = BAD_CAPTURE;
        [[fallthrough]];

    case BAD_CAPTURE :
        // The TT move was already skipped when the bad captures were collected
        if (cur < endBadCaptures)
            return *cur++;

        stage = BAD_QUIET;
        [[fallthrough]];

    case BAD_QUIET :
        if (skipQuiets)
            return Move::none();
        return select(quiets, [](Move, int) { return true; });

    case QSEARCH :
        return select(captures, [](Move, int) { return true; });

    case PROBCUT :
        return select(captures, [&](Move m, int) { return pos.see_ge(m, threshold); });

    default :
        assert(false);
        sf_unreachable();
    }
}

void MovePicker::skip_quiet_moves() { skipQuiets = true; }

// Discards the remaining duck squares of the piece move of m
void MovePicker::skip_piece_move(Move m) {
    const u16 pm   = m.piece_move();
    auto      pred = [pm](Move x) { return x.piece_move() != pm; };
    if (stage == GOOD_CAPTURE)
        captures.filter(pred);
    else if (stage == GOOD_QUIET || stage == BAD_QUIET)
        quiets.filter(pred);
}

// Discards the remaining captures except recaptures on prevSq and promotions.
// Used by qsearch() once it would prune all other moves anyway, which avoids
// emitting all these captures with every duck square one by one.
void MovePicker::skip_non_recaptures(Square prevSq) {
    assert(stage == QSEARCH);
    captures.filter([prevSq](Move m) { return m.to_sq() == prevSq || m.type_of() == PROMOTION; });
}

// Adds the duck square history of the side to move to the duck ordering
void MovePicker::set_duck_square_history(const DuckSquareHistory* dsh) {
    const Color us = pos.side_to_move();
    for (Square s = SQ_A1; s <= SQ_H8; ++s)
        duckBias[s] += i16((*dsh)[us][s] * SearchParams::MpDuckSqHist / 1024);
}

// Sets a move which is tried right after the TT move in the main search
void MovePicker::set_second_move(Move m) {
    if (m && depth > 0)
    {
        secondMove = m;
        if (stage == INIT_FIRST_STAGE)
            stage = SECOND_MOVE;
    }
}

}  // namespace Stockfish
