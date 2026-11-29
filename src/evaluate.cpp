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


#include "evaluate.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <cassert>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <tuple>
#include <utility>

#include "attacks.h"
#include "bitboard.h"
#include "nnue.h"
#include "position.h"
#include "types.h"
#include "uci.h"

using namespace Stockfish::Attacks;

namespace Stockfish {

namespace {

// A simple tapered evaluation. All terms are (midgame, endgame) pairs in
// internal units (PawnValue == 208).
struct Score2 {
    // Packed as mg * 2^32 + eg, so that one 64-bit operation handles both
    // halves. Exact as long as the endgame part fits into 32 bits.
    i64 v = 0;

    constexpr Score2() = default;
    constexpr Score2(int m, int e) :
        v(i64(u64(i64(m)) << 32) + e) {}

    constexpr int eg() const { return int(i32(u32(u64(v)))); }
    constexpr int mg() const { return int((v - eg()) >> 32); }

    constexpr Score2& operator+=(const Score2& o) {
        v += o.v;
        return *this;
    }
    constexpr Score2& operator-=(const Score2& o) {
        v -= o.v;
        return *this;
    }
    constexpr Score2 operator*(int i) const {
        Score2 r;
        r.v = v * i;
        return r;
    }
};

// Base shapes of the piece-square tables from white's point of view, indexed
// by square (A1 = 0). The tunable rank and file components below are added on
// top of them.
// clang-format off
constexpr int PawnPST[SQUARE_NB] = {
     0,   0,   0,   0,   0,   0,   0,   0,
     0,   0,   0, -10, -10,   0,   0,   0,
     2,   4,   8,  10,  10,   8,   4,   2,
     4,   8,  14,  24,  24,  14,   8,   4,
    10,  14,  20,  30,  30,  20,  14,  10,
    24,  30,  36,  44,  44,  36,  30,  24,
    50,  60,  70,  80,  80,  70,  60,  50,
     0,   0,   0,   0,   0,   0,   0,   0,
};

constexpr int CenterPST[SQUARE_NB] = {
   -40, -28, -20, -16, -16, -20, -28, -40,
   -28, -12,  -4,   0,   0,  -4, -12, -28,
   -20,  -4,   8,  12,  12,   8,  -4, -20,
   -16,   0,  12,  20,  20,  12,   0, -16,
   -16,   0,  12,  20,  20,  12,   0, -16,
   -20,  -4,   8,  12,  12,   8,  -4, -20,
   -28, -12,  -4,   0,   0,  -4, -12, -28,
   -40, -28, -20, -16, -16, -20, -28, -40,
};

constexpr int KingMgPST[SQUARE_NB] = {
    20,  30,  10,   0,   0,  10,  30,  20,
     0,   0, -10, -20, -20, -10,   0,   0,
   -20, -30, -40, -50, -50, -40, -30, -20,
   -40, -50, -60, -70, -70, -60, -50, -40,
   -60, -70, -80, -90, -90, -80, -70, -60,
   -70, -80, -90,-100,-100, -90, -80, -70,
   -80, -90,-100,-110,-110,-100, -90, -80,
   -90,-100,-110,-120,-120,-110,-100, -90,
};
// clang-format on

// Parameters of the hand-crafted evaluation (used when no network is loaded).
// The piece-square tables are derived from them in init_tables().

// Material, indexed by piece type - PAWN (pawn, knight, bishop, rook, queen)
int MaterialMg[5] = {229, 726, 757, 805, 2943};
int MaterialEg[5] = {269, 1138, 829, 1308, 2096};

// Additive rank (relative to the side) and file (mirrored, A/H = 0 .. D/E = 3)
// components of the piece-square tables, indexed by piece type - PAWN.
int RankMg[6][RANK_NB];
int RankEg[6][RANK_NB];
int FileMg[6][4];
int FileEg[6][4];

// Mobility bonus per reachable square, indexed by piece type - KNIGHT
int MobilityMg[4] = {21, 10, 8, 0};
int MobilityEg[4] = {13, 9, 3, 7};

// Bonus for the side to move: in duck chess having the move is worth a lot,
// as the duck can be used to block the opponent's threats.
int Tempo = 44;

// Penalty for the side to move if its king is attacked (ignoring the duck,
// which has to move). A single slider can be blocked by the duck (soft
// threat), several attackers or a contact/knight attack cannot (hard threat).
int ThreatSoft = 114, ThreatHard = 47;

// Penalty for each enemy slider line or attacker hitting the king or its
// surroundings. The duck can block at most one line per move.
int KingAttackersMg = 26, KingAttackersEg = 12;
int KingZoneMg = 12, KingZoneEg = 2;

// Bonus if a piece of the given type can attack the enemy king with its next
// move from a square that is not attacked by an enemy pawn. A knight attack
// cannot be blocked by the duck, a slider attack can. Indexed by type - KNIGHT.
int CheckMg[4] = {56, 24, 32, 73};
int CheckEg[4] = {15, 4, 34, 11};

// Pawn structure. Passed pawns are hard to stop in duck chess: the defender
// has to spend the duck elsewhere most of the time. Indexed by relative rank.
int PassedMg[RANK_NB] = {0, 2, 13, 16, 37, 13, 94, 0};
int PassedEg[RANK_NB] = {0, 22, 21, 20, 103, 201, 310, 0};
int PassedFreePathMg = 7, PassedFreePathEg = 36;  // per rank, if no enemy piece in front
int IsolatedMg = 16, IsolatedEg = 12;
int DoubledMg = 8, DoubledEg = 29;

// Threats. The side to move can save at most one attacked piece with its move
// and block one more slider attack with the duck.
int ThreatByPawnMg = 71, ThreatByPawnEg = 48;
int ThreatByMinorMg = 25, ThreatByMinorEg = 45;
int ThreatByRookMg = 107, ThreatByRookEg = 19;
int HangingMg = 78, HangingEg = 45;

// Game phase weights, indexed by piece type - KNIGHT. The maximum phase is the
// phase of the start position.
int PhaseWeight[4] = {6, 5, 3, 2};
int MaxPhase       = 50;

// Optimism is scaled by (OptimismBase + phase) / OptimismDiv
int OptimismBase = 2, OptimismDiv = 477;

// The evaluation is damped by rule50_count / Rule50Div
int Rule50Div = 224;

// Combined material + piece-square tables, from white's point of view
Score2 PieceSquare[PIECE_TYPE_NB][SQUARE_NB];

// Incremented whenever the parameters change (tuning), see PawnCache
std::atomic<u32> ParamsGeneration{0};

int file_index(Square s) { return std::min(int(file_of(s)), int(FILE_H - file_of(s))); }

void init_tables() {

    for (PieceType pt = PAWN; pt <= KING; ++pt)
        for (Square s = SQ_A1; s <= SQ_H8; ++s)
        {
            Score2 base;
            switch (pt)
            {
            case PAWN :
                base = Score2(PawnPST[s], PawnPST[s] * 2);
                break;
            case KNIGHT :
            case BISHOP :
                base = Score2(CenterPST[s], CenterPST[s] / 2);
                break;
            case QUEEN :
                base = Score2(CenterPST[s] / 4, CenterPST[s] / 2);
                break;
            case KING :
                base = Score2(KingMgPST[s], CenterPST[s]);
                break;
            default :
                break;
            }

            const int r = rank_of(s), f = file_index(s);
            const int i        = pt - PAWN;
            const int m        = pt == KING ? 0 : MaterialMg[i];
            const int e        = pt == KING ? 0 : MaterialEg[i];
            PieceSquare[pt][s] = Score2(m + base.mg() + RankMg[i][r] + FileMg[i][f],
                                        e + base.eg() + RankEg[i][r] + FileEg[i][f]);
        }

    MaxPhase =
      std::max(1, 4 * (PhaseWeight[0] + PhaseWeight[1] + PhaseWeight[2]) + 2 * PhaseWeight[3]);
    ++ParamsGeneration;  // Invalidates the pawn caches
    OptimismDiv = std::max(1, OptimismDiv);
    Rule50Div   = std::max(1, Rule50Div);
}

[[maybe_unused]] const bool TablesInitialized = (init_tables(), true);

struct AttackInfo {
    Bitboard all[COLOR_NB]   = {};
    Bitboard twice[COLOR_NB] = {};
    Bitboard minor[COLOR_NB] = {};
    Bitboard rook[COLOR_NB]  = {};
    Bitboard pawn[COLOR_NB]  = {};

    void add(Color c, Bitboard b) {
        twice[c] |= all[c] & b;
        all[c] |= b;
    }
};

constexpr Bitboard forward_ranks_bb(Color c, Square s) {
    return c == WHITE ? ~Rank1BB << 8 * rank_of(s) : (Bitboard(1) << 8 * rank_of(s)) - 1;
}

constexpr Bitboard adjacent_files_bb(Square s) {
    return shift(file_bb(s), EAST) | shift(file_bb(s), WEST);
}

// Per-thread cache of the pawn structure terms, keyed by the pawn key: the
// piece-square, passed (without the free path bonus, which depends on the
// enemy pieces), doubled and isolated pawn terms, and the passed pawns.
struct PawnEntry {
    Key      key;
    u32      generation;
    Score2   score[COLOR_NB];
    Bitboard passed[COLOR_NB];
};

struct PawnCache {
    static constexpr usize Size = usize(1) << 13;

    PawnCache() :
        entries(new PawnEntry[Size]()) {}

    PawnEntry& operator[](Key k) { return entries[k & (Size - 1)]; }

    std::unique_ptr<PawnEntry[]> entries;
};

template<Color Us>
void evaluate_pawns(const Position& pos, PawnEntry& e) {

    constexpr Color Them = ~Us;

    Score2   score;
    Bitboard passed = 0;

    for (Bitboard b = pos.pieces(Us, PAWN); b;)
    {
        Square s = pop_lsb(b);
        score += PieceSquare[PAWN][relative_square(Us, s)];

        const Bitboard fwd = forward_ranks_bb(Us, s);
        if (!(pos.pieces(PAWN) & fwd & file_bb(s))
            && !(pos.pieces(Them, PAWN) & fwd & adjacent_files_bb(s)))
        {
            const int r = relative_rank(Us, s);
            score += Score2(PassedMg[r], PassedEg[r]);
            passed |= s;
        }
        else if (pos.pieces(Us, PAWN) & fwd & file_bb(s))
            score -= Score2(DoubledMg, DoubledEg);

        if (!(pos.pieces(Us, PAWN) & adjacent_files_bb(s)))
            score -= Score2(IsolatedMg, IsolatedEg);
    }

    e.score[Us]  = score;
    e.passed[Us] = passed;
}

PawnEntry& probe_pawns(const Position& pos) {

    static thread_local PawnCache cache;

    const Key  key        = pos.pawn_key();
    const u32  generation = ParamsGeneration.load(std::memory_order_relaxed);
    PawnEntry& e          = cache[key];

    if (e.key != key || e.generation != generation)
    {
        evaluate_pawns<WHITE>(pos, e);
        evaluate_pawns<BLACK>(pos, e);
        e.key        = key;
        e.generation = generation;
    }

#ifndef NDEBUG
    PawnEntry check;
    evaluate_pawns<WHITE>(pos, check);
    evaluate_pawns<BLACK>(pos, check);
    for (Color c : {WHITE, BLACK})
        assert(check.score[c].v == e.score[c].v && check.passed[c] == e.passed[c]);
#endif

    return e;
}

template<Color Us>
Score2 evaluate_side(const Position& pos, AttackInfo& ai, const PawnEntry& pe) {

    constexpr Color Them = ~Us;

    Score2 score;
    // The side to move still has the duck in its way for its next piece move,
    // while for the opponent the duck will have moved away by then.
    const bool     stm              = pos.side_to_move() == Us;
    const Bitboard occupied         = stm ? pos.pieces() : pos.pieces() ^ pos.duck();
    const Bitboard ownOrDuck        = stm ? pos.pieces(Us) | pos.duck() : pos.pieces(Us);
    const Bitboard enemyPawnAttacks = ai.pawn[Them];
    const Square   theirKsq         = pos.square<KING>(Them);
    const Bitboard theirKingZone    = attacks_bb(KING, theirKsq) | theirKsq;

    int kingAttackers = 0, kingZoneAttacks = 0, checks = 0;

    ai.add(Us, ai.pawn[Us]);
    ai.add(Us, attacks_bb(KING, pos.square<KING>(Us)));

    // Pawns: the structure terms come from the pawn cache
    score += pe.score[Us];

    kingAttackers += popcount(attacks_bb(PAWN, theirKsq, Them) & pos.pieces(Us, PAWN));

    for (Bitboard b = pe.passed[Us]; b;)
    {
        Square         s   = pop_lsb(b);
        const Bitboard fwd = forward_ranks_bb(Us, s);
        if (!(pos.pieces(Them) & fwd & file_bb(s)))
            score += Score2(PassedFreePathMg, PassedFreePathEg) * (relative_rank(Us, s) - 1);
    }

    // Pieces
    // Squares from which a piece can attack the enemy king, by piece type
    const Bitboard bishopChecks    = attacks_bb(BISHOP, theirKsq, occupied);
    const Bitboard rookChecks      = attacks_bb(ROOK, theirKsq, occupied);
    const Bitboard checkSquares[4] = {attacks_bb(KNIGHT, theirKsq), bishopChecks, rookChecks,
                                      bishopChecks | rookChecks};
    const Bitboard safe            = ~ownOrDuck & ~enemyPawnAttacks;

    for (PieceType pt : {KNIGHT, BISHOP, ROOK, QUEEN})
        for (Bitboard b = pos.pieces(Us, pt); b;)
        {
            Square   s       = pop_lsb(b);
            Bitboard attacks = attacks_bb(pt, s, occupied);

            score += PieceSquare[pt][relative_square(Us, s)];

            int mob = popcount(attacks & safe);
            score += Score2(MobilityMg[pt - KNIGHT], MobilityEg[pt - KNIGHT]) * mob;

            if (attacks & theirKsq)
                ++kingAttackers;

            kingZoneAttacks += popcount(attacks & theirKingZone);

            if (attacks & safe & checkSquares[pt - KNIGHT])
                checks |= 1 << (pt - KNIGHT);

            ai.add(Us, attacks);
            if (pt == KNIGHT || pt == BISHOP)
                ai.minor[Us] |= attacks;
            else if (pt == ROOK)
                ai.rook[Us] |= attacks;
        }

    // King
    score += PieceSquare[KING][relative_square(Us, pos.square<KING>(Us))];

    // Attacks on the enemy king (as penalties for the enemy, positive for us)
    score += Score2(KingAttackersMg, KingAttackersEg) * kingAttackers;
    score += Score2(KingZoneMg, KingZoneEg) * kingZoneAttacks;
    for (int i = 0; i < 4; ++i)
        if (checks & (1 << i))
            score += Score2(CheckMg[i], CheckEg[i]);

    return score;
}

template<Color Us>
Score2 evaluate_threats(const Position& pos, const AttackInfo& ai) {

    constexpr Color Them = ~Us;

    Score2         score;
    const Bitboard nonPawn = pos.pieces(Them) & ~pos.pieces(PAWN, KING);

    score += Score2(ThreatByPawnMg, ThreatByPawnEg) * popcount(nonPawn & ai.pawn[Us]);
    score += Score2(ThreatByMinorMg, ThreatByMinorEg)
           * popcount(pos.pieces(Them, ROOK, QUEEN) & ai.minor[Us]);
    score +=
      Score2(ThreatByRookMg, ThreatByRookEg) * popcount(pos.pieces(Them, QUEEN) & ai.rook[Us]);

    // Pieces attacked and not defended, or attacked twice and defended once
    const Bitboard weak = pos.pieces(Them) & ~pos.pieces(KING) & ai.all[Us]
                        & (~ai.all[Them] | (ai.twice[Us] & ~ai.twice[Them] & ~ai.pawn[Them]));
    score += Score2(HangingMg, HangingEg) * popcount(weak);

    return score;
}

}  // namespace


// The game phase: the sum of the phase weights of the pieces, at most MaxPhase
static int game_phase(const Position& pos) {
    return std::min(MaxPhase,
                    PhaseWeight[0] * pos.count<KNIGHT>() + PhaseWeight[1] * pos.count<BISHOP>()
                      + PhaseWeight[2] * pos.count<ROOK>() + PhaseWeight[3] * pos.count<QUEEN>());
}

// The hand-crafted evaluation, from the point of view of the side to move.
// Returns the evaluation and the game phase.
static std::pair<int, int> hce(const Position& pos) {

    AttackInfo ai;
    ai.pawn[WHITE] = pawn_attacks_bb<WHITE>(pos.pieces(WHITE, PAWN));
    ai.pawn[BLACK] = pawn_attacks_bb<BLACK>(pos.pieces(BLACK, PAWN));

    const PawnEntry& pe    = probe_pawns(pos);
    Score2           score = evaluate_side<WHITE>(pos, ai, pe);
    score -= evaluate_side<BLACK>(pos, ai, pe);
    score += evaluate_threats<WHITE>(pos, ai);
    score -= evaluate_threats<BLACK>(pos, ai);

    const int phase = game_phase(pos);

    int v = (score.mg() * phase + score.eg() * (MaxPhase - phase)) / MaxPhase;

    if (pos.side_to_move() == BLACK)
        v = -v;

    return {v + Tempo, phase};
}

namespace {

// Penalty for the side to move when its king is attacked
int king_threat_penalty(const Position& pos) {
    const Bitboard threats = pos.king_attackers();
    if (!threats)
        return 0;
    return more_than_one(threats) || (threats & pos.pieces(PAWN, KNIGHT, KING)) ? ThreatHard
                                                                                : ThreatSoft;
}

}  // namespace

Value Eval::evaluate_hce(const Position& pos) { return Value(hce(pos).first); }

// Evaluate is the evaluator for the outer world. It returns a static evaluation
// of the position from the point of view of the side to move.
Value Eval::evaluate(const Position& pos, int optimism) {

    assert(pos.has_king(WHITE) && pos.has_king(BLACK));

    // The network is the evaluation: no terms are added to its output
    if (NNUE::is_loaded())
        return std::clamp(Value(NNUE::evaluate(pos)), VALUE_TB_LOSS_IN_MAX_PLY + 1,
                          VALUE_TB_WIN_IN_MAX_PLY - 1);

    // Without a network: the hand-crafted evaluation
    auto [v, phase] = hce(pos);

    v -= king_threat_penalty(pos);

    // Optimism (in the range of about +-450) is applied proportionally to the
    // remaining material, at most about a quarter of a pawn.
    v += optimism * (OptimismBase + phase) / OptimismDiv;

    // Damp down the evaluation linearly when shuffling
    v -= v * pos.rule50_count() / Rule50Div;

    // Guarantee that the evaluation does not hit the tablebase range
    return std::clamp(v, VALUE_TB_LOSS_IN_MAX_PLY + 1, VALUE_TB_WIN_IN_MAX_PLY - 1);
}


// Like evaluate(), but instead of returning a value, it returns
// a string (suitable for outputting to stdout) that contains the
// evaluation. Trace scores are from white's point of view.
std::string Eval::trace(const Position& pos) {

    std::stringstream ss;

    if (!pos.has_king(WHITE) || !pos.has_king(BLACK))
    {
        ss << "Final evaluation: none (a king has been captured)";
        return ss.str();
    }

    const int sign = pos.side_to_move() == WHITE ? 1 : -1;

    ss << std::showpoint << std::noshowpos << std::fixed << std::setprecision(2);
    ss << "Hand-crafted evaluation " << 0.01 * UCIEngine::to_cp(sign * evaluate_hce(pos), pos)
       << " (white side)\n";
    if (NNUE::is_loaded())
    {
        StateInfo* st            = pos.state();
        st->accumulator.computed = false;  // force a refresh
        ss << "NNUE evaluation         " << 0.01 * UCIEngine::to_cp(sign * NNUE::evaluate(pos), pos)
           << " (white side, " << NNUE::info() << ")\n";
    }
    Value v = sign * evaluate(pos, VALUE_ZERO);
    ss << "Final evaluation        " << 0.01 * UCIEngine::to_cp(v, pos) << " (white side, "
       << (NNUE::is_loaded() ? "NNUE" : "hand-crafted") << ")\n";

    return ss.str();
}

}  // namespace Stockfish
