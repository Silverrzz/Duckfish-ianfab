/*
  Duckfish, a duck chess engine derived from Stockfish
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Duckfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Duckfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "duckorder.h"

#include <algorithm>
#include <array>
#include <cstdlib>

#if defined(USE_AVX2)
    #include <immintrin.h>
#endif

#include "attacks.h"
#include "misc.h"
#include "bitboard.h"
#include "position.h"

namespace Stockfish::DuckOrder {

namespace {

// DistRing[s][k]: squares at Chebyshev distance k from s
const auto DistRing = []() {
    std::array<std::array<Bitboard, 8>, SQUARE_NB> r{};
    for (int s1 = 0; s1 < 64; ++s1)
        for (int s2 = 0; s2 < 64; ++s2)
        {
            int d = std::max(std::abs((s1 & 7) - (s2 & 7)), std::abs((s1 >> 3) - (s2 >> 3)));
            r[s1][d] |= Bitboard(1) << s2;
        }
    return r;
}();

constexpr Bitboard Edge0 = FileABB | FileHBB | Rank1BB | Rank8BB;
constexpr Bitboard Edge1 = ((FileBBB | FileGBB | Rank2BB | Rank7BB) & ~Edge0);
constexpr Bitboard Edge2 = ((FileCBB | FileFBB | Rank3BB | Rank6BB) & ~(Edge0 | Edge1));

// Weights of the features (logits * 1000), fitted to the
// values of the duck squares in searched positions (listwise softmax loss)
constexpr int RawWeights[FEATURE_NB] = {224, 10,  18,   -339, 4,    378, 661,  382,
                                        412, 873, 1527, 57,   1333, 180, -168, -53,
                                        -1,  100, 104,  319,  252,  235, 235,  -110};

// Weights of the features in duck history units
i16 Weights[FEATURE_NB] = {};

// Adds w to the entries of tbl on the squares of b
inline void add_bb(i16* tbl, Bitboard b, int w) {
    while (b)
        tbl[pop_lsb(b)] += i16(w);
}

// Sum of weighted bitboards and tables, kept in registers if possible
struct Accumulator {
#if defined(USE_AVX2)
    __m256i       v[4];
    const __m256i bits = _mm256_setr_epi16(1 << 0,
                                           1 << 1,
                                           1 << 2,
                                           1 << 3,
                                           1 << 4,
                                           1 << 5,
                                           1 << 6,
                                           1 << 7,
                                           1 << 8,
                                           1 << 9,
                                           1 << 10,
                                           1 << 11,
                                           1 << 12,
                                           1 << 13,
                                           1 << 14,
                                           i16(1 << 15));

    explicit Accumulator(const i16* t) {
        for (int i = 0; i < 4; ++i)
            v[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + 16 * i));
    }
    void add(const i16* t) {
        for (int i = 0; i < 4; ++i)
            v[i] = _mm256_add_epi16(
              v[i], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + 16 * i)));
    }
    void add(Bitboard b, int w) {
        const __m256i wv = _mm256_set1_epi16(i16(w));
        for (int i = 0; i < 4; ++i)
        {
            const __m256i x = _mm256_set1_epi16(i16(b >> (16 * i)));
            const __m256i m = _mm256_cmpeq_epi16(_mm256_and_si256(x, bits), bits);
            v[i]            = _mm256_add_epi16(v[i], _mm256_and_si256(m, wv));
        }
    }
    void store(i16* t) const {
        for (int i = 0; i < 4; ++i)
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(t + 16 * i), v[i]);
    }
#else
    i16 v[SQUARE_NB];

    explicit Accumulator(const i16* t) {
        for (int i = 0; i < SQUARE_NB; ++i)
            v[i] = t[i];
    }
    void add(const i16* t) {
        for (int i = 0; i < SQUARE_NB; ++i)
            v[i] += t[i];
    }
    void add(Bitboard b, int w) { add_bb(v, b, w); }
    void store(i16* t) const {
        for (int i = 0; i < SQUARE_NB; ++i)
            t[i] = v[i];
    }
#endif
};

// Precomputed sums of the weights of the static features
alignas(64) i16 SquareTbl[COLOR_NB][SQUARE_NB];
alignas(64) i16 ThemKingTbl[SQUARE_NB][SQUARE_NB];
alignas(64) i16 UsKingTbl[SQUARE_NB][SQUARE_NB];
alignas(64) i16 DuckTbl[SQUARE_NB + 1][SQUARE_NB];

}  // namespace

void init() {

    for (int i = 0; i < FEATURE_NB; ++i)
        Weights[i] = i16(RawWeights[i] * 2);

    for (Color c : {WHITE, BLACK})
        for (Square s = SQ_A1; s <= SQ_H8; ++s)
        {
            int v = 0;
            v += (Edge0 & s) ? Weights[EDGE0] : 0;
            v += (Edge1 & s) ? Weights[EDGE1] : 0;
            v += (Edge2 & s) ? Weights[EDGE2] : 0;
            Rank r = relative_rank(c, s);
            v += r > RANK_1 ? Weights[REL_RANK2 + r - 1] : 0;
            SquareTbl[c][s] = i16(v);
        }

    for (Square k = SQ_A1; k <= SQ_H8; ++k)
        for (Square s = SQ_A1; s <= SQ_H8; ++s)
        {
            ThemKingTbl[k][s] = i16((DistRing[k][1] & s   ? Weights[THEM_K_D1]
                                     : DistRing[k][2] & s ? Weights[THEM_K_D2]
                                     : DistRing[k][3] & s ? Weights[THEM_K_D3]
                                                          : 0));
            UsKingTbl[k][s]   = i16((DistRing[k][1] & s   ? Weights[US_K_D1]
                                     : DistRing[k][2] & s ? Weights[US_K_D2]
                                                          : 0));
            DuckTbl[k][s]     = i16(DistRing[k][1] & s ? Weights[OLD_DUCK_D1] : 0);
        }
}

void cheap_table(const Position& pos, i16* tbl) {

    const Color    us = pos.side_to_move(), them = ~us;
    const Bitboard kThem = pos.pieces(them, KING);
    const Square   duck  = pos.duck_square();

    Accumulator acc(SquareTbl[us]);
    acc.add(UsKingTbl[pos.square<KING>(us)]);
    if (kThem)
        acc.add(ThemKingTbl[lsb(kThem)]);
    acc.add(DuckTbl[duck == SQ_NONE ? SQUARE_NB : duck]);

    acc.add(pos.threats_by(ALL_PIECES), Weights[THEM_ATT]);
    acc.add(pos.threats_by(PAWN), Weights[ENEMY_P_ATT]);
    acc.add(pos.threats_by(KNIGHT), Weights[ENEMY_N_ATT]);
    acc.add(pos.threats_by(BISHOP), Weights[ENEMY_B_ATT]);
    acc.add(pos.threats_by(ROOK), Weights[ENEMY_R_ATT]);
    acc.add(pos.threats_by(QUEEN), Weights[ENEMY_Q_ATT]);

    const Bitboard occ        = pos.pieces() ^ pos.duck();
    const Bitboard theirPawns = pos.pieces(them, PAWN);
    acc.add(pawn_single_push_bb(them, theirPawns) & ~occ, Weights[ENEMY_P_PUSH]);
    acc.add(pawn_single_push_bb(them, theirPawns
                                        & (them == WHITE ? Rank5BB | Rank6BB | Rank7BB
                                                         : Rank4BB | Rank3BB | Rank2BB)),
            Weights[ENEMY_P_ADV]);

    acc.store(tbl);
}

}  // namespace Stockfish::DuckOrder
