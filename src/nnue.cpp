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

#include "nnue.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <vector>

#if defined(USE_AVX2)
    #include <immintrin.h>
#endif

#define INCBIN_SILENCE_BITCODE_WARNING
#include "incbin/incbin.h"

#include "bitboard.h"
#include "memory.h"
#include "misc.h"
#include "position.h"

// Macro to embed the default network file in the engine binary (using
// incbin.h, by Dale Weiler). This defines the symbols
//     const unsigned char        gEmbeddedNNUEData[];  // pointer to the embedded data
//     const unsigned int         gEmbeddedNNUESize;    // the size of the embedded file
// Note that this does not work in Microsoft Visual Studio.
#if !defined(_MSC_VER) && !defined(NNUE_EMBEDDING_OFF)
INCBIN(EmbeddedNNUE, EvalFileDefaultName);
#else
const unsigned char gEmbeddedNNUEData[1] = {0x0};
const unsigned int  gEmbeddedNNUESize    = 1;
#endif

namespace Stockfish::Eval::NNUE {

namespace {

constexpr std::uint32_t Magic = 0x334E4B44;  // "DKN3"
constexpr std::uint32_t Magic4 =
  0x344E4B44;  // "DKN4": format 3 + bucket mode, activation, duck rows
constexpr std::uint32_t Magic5 = 0x354E4B44;  // "DKN5": format 4 + dual activation, skip neuron

// Header flags
constexpr std::uint32_t FlagMirror = 2, FlagDuck = 4, FlagR50 = 8, FlagPsqt = 16,
                        FlagQuantized = 32, FlagFine = 64;

constexpr int NumPsqtInputs  = 768 + 64;
constexpr int MaxKingBuckets = 4;        // piece features per king rank bucket (format 4)
constexpr int RelRows        = 15 * 15;  // duck - king offsets (file, rank)

// Activation (format 4): pairwise product of the clipped halves (format 3),
// or CReLU / SCReLU of all L1 values without pairwise product
enum Activation {
    Pairwise,
    CReLU,
    SCReLU
};

struct Network {
    alignas(64) std::int16_t ftW[MaxKingBuckets * 768 * L1];
    alignas(64) std::int16_t ftB[L1];
    alignas(64) std::int16_t duckW[64 * L1];            // zero without duck inputs
    alignas(64) std::int16_t r50W[MaxR50Buckets * L1];  // zero without rule-50 inputs
    alignas(64) std::int16_t zeroRow[L1];               // no duck on the board
    alignas(64) std::int16_t relW[2 * RelRows * L1];    // duck relative to own / enemy king
    // PSQT weights of the piece features (and of the duck squares at 768),
    // zero without PSQT term; sized for the feature indices with king buckets
    std::int32_t psqt[MaxKingBuckets * 768 + 64][MaxOutputBuckets];

    struct Head {
        // First layer (from the L1 activations): int16 weights at scale QB
        alignas(64) std::int16_t w2[MaxL2][2 * L1];
        float b2[MaxL2];
        // The same first layer weights as pairs of consecutive inputs for the
        // sparse evaluation: [pair of inputs][output][2], pairs * l2 * 2 values
        alignas(64) std::int16_t w2s[MaxL2 * L1];
        // Second and third layer in floating point, transposed and zero
        // padded so that the loops over MaxL3 values can be vectorized
        // (2 * MaxL2 rows: with the dual activation each hidden neuron has two inputs)
        alignas(32) float w3[2 * MaxL2][MaxL3];
        alignas(32) float b3[MaxL3];
        alignas(32) float w4[MaxL3];
        float b4;
    } head[MaxOutputBuckets];

    bool sparseHead = false;  // first layer evaluated on the non-zero input pairs only
    bool mirror = false, duck = false, r50 = false, duckRel = false;
    bool kingBuckets = false, fine = false;
    // Format 5: the second layer activation is the clipped value and the clipped
    // square (both inputs of the third layer); the last first layer neuron is
    // not activated but added to the output (skip connection)
    bool  dual = false, skip = false;
    int   l2 = 0, l3 = 0, buckets = 1, r50Buckets = 1, bucketMode = 0;
    int   act         = Pairwise;
    int   headInputs  = L1;  // L1 with the pairwise product, else 2 * L1
    float outputScale = 0;   // internal units per unit of network output

    int hidden2() const { return l2 - skip; }                // activated first layer neurons
    int l3in() const { return hidden2() * (dual ? 2 : 1); }  // inputs of the third layer
};

// The loaded network, shared (read only) by all threads
std::unique_ptr<Network> net;
std::string              netName;

constexpr int MaxRefreshDistance = 4;  // walk back at most this many states

int count_bucket(int pieces, int buckets) {
    if (buckets == 1)
        return 0;
    const int divisor = (32 + buckets - 1) / buckets;
    return std::min((pieces - 2) / divisor, buckets - 1);
}

int bucket_of(const Position& pos) {
    const int pieces = popcount(pos.pieces(WHITE) | pos.pieces(BLACK));
    switch (net->bucketMode)
    {
    case 1 :  // number of knights, bishops, rooks and queens
        return std::min(
          popcount(pos.pieces(KNIGHT) | pos.pieces(BISHOP) | pos.pieces(ROOK) | pos.pieces(QUEEN))
            * net->buckets / 15,
          net->buckets - 1);
    case 2 : {  // number of pieces x king of the side to move off its first two ranks
        const Bitboard k        = pos.pieces(pos.side_to_move(), KING);
        const bool     advanced = k && relative_rank(pos.side_to_move(), lsb(k)) >= RANK_3;
        return advanced * (net->buckets / 2) + count_bucket(pieces, net->buckets / 2);
    }
    default :
        return count_bucket(pieces, net->buckets);
    }
}

// Offset of the duck from a king (both squares oriented), 0 .. RelRows - 1
inline int rel_index(int duck, int king) {
    return ((duck >> 3) - (king >> 3) + 7) * 15 + (duck & 7) - (king & 7) + 7;
}

// Orientation of a perspective: the square transformation in the low 6 bits
// (vertical flip for black, horizontal flip when the king of the
// perspective is on files e-h) and the king bucket above (rank 1, 2, 3-4,
// 5-8 of the king of the perspective, with king buckets only)
inline int orient(const Position& pos, Color perspective) {
    int            x = perspective == WHITE ? 0 : 56;
    const Bitboard k = pos.pieces(perspective, KING);
    if (net->mirror && k && file_of(lsb(k)) >= FILE_E)
        x ^= 7;
    if (net->kingBuckets && k)
    {
        const int r = relative_rank(perspective, lsb(k));
        x |= (r < 2 ? r : r < 4 ? 2 : 3) << 6;
    }
    return x;
}

// Key of an orientation (0 .. 2 * MaxKingBuckets - 1): the accumulator has to
// be refreshed when it changes
inline std::uint8_t orientation_key(int orientation) {
    return std::uint8_t(((orientation & 7) ? 1 : 0) | ((orientation >> 6) << 1));
}

inline int feature(Color perspective, int orientation, Piece pc, Square s) {
    return (orientation >> 6) * 768 + ((color_of(pc) != perspective) * 6 + type_of(pc) - 1) * 64
         + (int(s) ^ (orientation & 63));
}

// acc = src + sum of the added rows - sum of the removed rows
void apply(std::int16_t*       acc,
           std::int32_t*       psqt,
           const std::int16_t* src,
           const std::int32_t* srcPsqt,
           const int*          added,
           int                 nAdded,
           const int*          removed,
           int                 nRemoved) {

    std::int32_t p[MaxOutputBuckets];
    for (int b = 0; b < MaxOutputBuckets; ++b)
        p[b] = srcPsqt ? srcPsqt[b] : 0;
    for (int a = 0; a < nAdded; ++a)
        for (int b = 0; b < MaxOutputBuckets; ++b)
            p[b] += net->psqt[added[a]][b];
    for (int a = 0; a < nRemoved; ++a)
        for (int b = 0; b < MaxOutputBuckets; ++b)
            p[b] -= net->psqt[removed[a]][b];
    std::memcpy(psqt, p, sizeof(p));

#if defined(USE_AVX512) && (NNUE_L1 % 128 == 0)
    constexpr int Regs = L1 % 512 == 0 ? 16 : 4;  // 32 int16 per register
    for (int c = 0; c < L1; c += 32 * Regs)
    {
        __m512i r[Regs];
        for (int k = 0; k < Regs; ++k)
            r[k] = _mm512_loadu_si512(src + c + 32 * k);
        for (int a = 0; a < nAdded; ++a)
        {
            const std::int16_t* w = net->ftW + added[a] * L1 + c;
            for (int k = 0; k < Regs; ++k)
                r[k] = _mm512_add_epi16(r[k], _mm512_loadu_si512(w + 32 * k));
        }
        for (int a = 0; a < nRemoved; ++a)
        {
            const std::int16_t* w = net->ftW + removed[a] * L1 + c;
            for (int k = 0; k < Regs; ++k)
                r[k] = _mm512_sub_epi16(r[k], _mm512_loadu_si512(w + 32 * k));
        }
        for (int k = 0; k < Regs; ++k)
            _mm512_storeu_si512(acc + c + 32 * k, r[k]);
    }
#elif defined(USE_AVX2)
    constexpr int Regs = L1 % 256 == 0 ? 16 : 4;  // 16 int16 per register
    for (int c = 0; c < L1; c += 16 * Regs)
    {
        __m256i r[Regs];
        for (int k = 0; k < Regs; ++k)
            r[k] = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + c + 16 * k));
        for (int a = 0; a < nAdded; ++a)
        {
            const std::int16_t* w = net->ftW + added[a] * L1 + c;
            for (int k = 0; k < Regs; ++k)
                r[k] = _mm256_add_epi16(
                  r[k], _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 16 * k)));
        }
        for (int a = 0; a < nRemoved; ++a)
        {
            const std::int16_t* w = net->ftW + removed[a] * L1 + c;
            for (int k = 0; k < Regs; ++k)
                r[k] = _mm256_sub_epi16(
                  r[k], _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 16 * k)));
        }
        for (int k = 0; k < Regs; ++k)
            _mm256_store_si256(reinterpret_cast<__m256i*>(acc + c + 16 * k), r[k]);
    }
#else
    std::int16_t tmp[L1];
    std::memcpy(tmp, src, sizeof(tmp));
    for (int a = 0; a < nAdded; ++a)
    {
        const std::int16_t* w = net->ftW + added[a] * L1;
        for (int i = 0; i < L1; ++i)
            tmp[i] = std::int16_t(tmp[i] + w[i]);
    }
    for (int a = 0; a < nRemoved; ++a)
    {
        const std::int16_t* w = net->ftW + removed[a] * L1;
        for (int i = 0; i < L1; ++i)
            tmp[i] = std::int16_t(tmp[i] - w[i]);
    }
    std::memcpy(acc, tmp, sizeof(tmp));
#endif
}

[[maybe_unused]] void refresh(const Position& pos, Accumulator& acc, Color c) {

    const int orientation = orient(pos, c);
    int       added[32], n = 0;
    for (Bitboard b = pos.pieces(WHITE) | pos.pieces(BLACK); b;)
    {
        Square s   = pop_lsb(b);
        added[n++] = feature(c, orientation, pos.piece_on(s), s);
    }
    apply(acc.values[c], acc.psqt[c], net->ftB, nullptr, added, n, nullptr, 0);
    acc.orientKey[c] = orientation_key(orientation);
}

// Per-thread cache of the accumulator of the last refreshed position for each
// perspective and orientation: a refresh only applies the difference to it
struct alignas(64) CacheEntry {
    std::int16_t values[L1];
    std::int32_t psqt[MaxOutputBuckets];
    Bitboard     byPiece[PIECE_NB];
};

std::atomic<std::uint64_t>                 netId{0};  // changes with every loaded network
thread_local std::uint64_t                 cacheNetId = 0;
thread_local std::unique_ptr<CacheEntry[]> cache;  // [color][orientation key]

void cached_refresh(const Position& pos, Accumulator& acc, Color c) {

    const int orientation = orient(pos, c);
    const int m           = orientation_key(orientation);

    if (!cache || cacheNetId != netId)
    {
        if (!cache)
            cache = std::make_unique<CacheEntry[]>(COLOR_NB * 2 * MaxKingBuckets);
        for (int i = 0; i < COLOR_NB * 2 * MaxKingBuckets; ++i)  // empty boards
        {
            std::memcpy(cache[i].values, net->ftB, sizeof(cache[i].values));
            std::memset(cache[i].psqt, 0, sizeof(cache[i].psqt));
            std::memset(cache[i].byPiece, 0, sizeof(cache[i].byPiece));
        }
        cacheNetId = netId;
    }

    CacheEntry& e = cache[c * 2 * MaxKingBuckets + m];
    int         added[32], removed[32], nAdded = 0, nRemoved = 0;
    for (Color pcColor : {WHITE, BLACK})
        for (PieceType pt = PAWN; pt <= KING; ++pt)
        {
            const Piece    pc  = make_piece(pcColor, pt);
            const Bitboard cur = pos.pieces(pcColor, pt), old = e.byPiece[pc];
            for (Bitboard b = old & ~cur; b;)
                removed[nRemoved++] = feature(c, orientation, pc, pop_lsb(b));
            for (Bitboard b = cur & ~old; b;)
                added[nAdded++] = feature(c, orientation, pc, pop_lsb(b));
            e.byPiece[pc] = cur;
        }
    apply(e.values, e.psqt, e.values, e.psqt, added, nAdded, removed, nRemoved);
    std::memcpy(acc.values[c], e.values, sizeof(e.values));
    std::memcpy(acc.psqt[c], e.psqt, sizeof(e.psqt));
    acc.orientKey[c] = orientation_key(orientation);
}

// Computes the accumulator of the current state. Only the current state is
// written (earlier states may be shared between threads).
void update_accumulator(const Position& pos) {

    StateInfo* st = pos.state();
    if (st->accumulator.computed)
        return;

    // Find the nearest computed ancestor
    StateInfo* s     = st;
    int        steps = 0;
    while (!s->accumulator.computed)
    {
        if (!s->previous || ++steps > MaxRefreshDistance)
        {
            cached_refresh(pos, st->accumulator, WHITE);
            cached_refresh(pos, st->accumulator, BLACK);
            st->accumulator.computed = true;
            return;
        }
        s = s->previous;
    }

    for (Color c : {WHITE, BLACK})
    {
        const int orientation = orient(pos, c);

        // The king crossed the d/e file boundary or changed its king bucket:
        // all features change
        if (orientation_key(orientation) != s->accumulator.orientKey[c])
        {
            cached_refresh(pos, st->accumulator, c);
            continue;
        }

        // Collect the feature changes of the states between s and st
        int added[3 * MaxRefreshDistance], removed[3 * MaxRefreshDistance];
        int nAdded = 0, nRemoved = 0;

        for (StateInfo* t = st; t != s; t = t->previous)
        {
            const DirtyPieces& dp = t->dirty;
            for (int i = 0; i < dp.count; ++i)
            {
                if (dp.from[i] != SQ_NONE)
                    removed[nRemoved++] = feature(c, orientation, dp.piece[i], dp.from[i]);
                if (dp.to[i] != SQ_NONE)
                    added[nAdded++] = feature(c, orientation, dp.piece[i], dp.to[i]);
            }
        }

        apply(st->accumulator.values[c], st->accumulator.psqt[c], s->accumulator.values[c],
              s->accumulator.psqt[c], added, nAdded, removed, nRemoved);
        st->accumulator.orientKey[c] = orientation_key(orientation);
    }
    st->accumulator.computed = true;
}

// Activations of one perspective: acc + the rows added at evaluation time,
// clipped to [0, Q], pairwise product of the two halves. Writes L1 / 2 values.
// Fine quantization: Q = QAFine, products shifted by 10 instead of 8 (c1 * c2
// exceeds 16 bits, mulhi of (c1 << 6) and c2 gives the shifted product).
template<Activation Act, bool Fine, bool Row2>
void activate(const std::int16_t* acc,
              const std::int16_t* row1,
              const std::int16_t* row2,
              std::int16_t*       out) {

    if constexpr (Act != Pairwise)
    {
#if defined(USE_AVX512) && (NNUE_L1 % 128 == 0)
        const __m512i zero = _mm512_setzero_si512();
        const __m512i qa   = _mm512_set1_epi16(Fine ? QAFine : QA);
        for (int i = 0; i < L1; i += 32)
        {
            __m512i v = _mm512_loadu_si512(acc + i);
            v         = _mm512_add_epi16(v, _mm512_loadu_si512(row1 + i));
            if constexpr (Row2)
                v = _mm512_add_epi16(v, _mm512_loadu_si512(row2 + i));
            v = _mm512_min_epi16(_mm512_max_epi16(v, zero), qa);
            if constexpr (Act == SCReLU)
                v = Fine ? _mm512_mulhi_epu16(_mm512_slli_epi16(v, 6), v)
                         : _mm512_srli_epi16(_mm512_mullo_epi16(v, v), 8);
            _mm512_storeu_si512(out + i, v);
        }
#elif defined(USE_AVX2)
        const __m256i zero = _mm256_setzero_si256();
        const __m256i qa   = _mm256_set1_epi16(Fine ? QAFine : QA);
        for (int i = 0; i < L1; i += 16)
        {
            __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
            v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(row1 + i)));
            if constexpr (Row2)
                v = _mm256_add_epi16(v,
                                     _mm256_load_si256(reinterpret_cast<const __m256i*>(row2 + i)));
            v = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);
            if constexpr (Act == SCReLU)
                v = Fine ? _mm256_mulhi_epu16(_mm256_slli_epi16(v, 6), v)
                         : _mm256_srli_epi16(_mm256_mullo_epi16(v, v), 8);
            _mm256_store_si256(reinterpret_cast<__m256i*>(out + i), v);
        }
#else
        for (int i = 0; i < L1; ++i)
        {
            int c  = std::clamp(acc[i] + row1[i] + (Row2 ? row2[i] : 0), 0, Fine ? QAFine : QA);
            out[i] = std::int16_t(Act == SCReLU ? (c * c) >> (Fine ? 10 : 8) : c);
        }
#endif
        return;
    }

    constexpr int Half = L1 / 2;
#if defined(USE_AVX512) && (NNUE_L1 % 128 == 0)
    static_assert(Half % 32 == 0);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i qa   = _mm512_set1_epi16(Fine ? QAFine : QA);
    auto          load = [&](int i) {
        __m512i v = _mm512_add_epi16(_mm512_loadu_si512(acc + i), _mm512_loadu_si512(row1 + i));
        if constexpr (Row2)
            v = _mm512_add_epi16(v, _mm512_loadu_si512(row2 + i));
        return _mm512_min_epi16(_mm512_max_epi16(v, zero), qa);
    };
    for (int i = 0; i < Half; i += 32)
    {
        const __m512i p = Fine ? _mm512_mulhi_epu16(_mm512_slli_epi16(load(i), 6), load(i + Half))
                               : _mm512_srli_epi16(_mm512_mullo_epi16(load(i), load(i + Half)), 8);
        _mm512_storeu_si512(out + i, p);
    }
#elif defined(USE_AVX2)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa   = _mm256_set1_epi16(Fine ? QAFine : QA);
    auto          load = [&](int i) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(row1 + i)));
        if constexpr (Row2)
            v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(row2 + i)));
        return _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);
    };
    for (int i = 0; i < Half; i += 16)
    {
        // c1 * c2 <= 65025 fits into 16 bits unsigned, the logical shift gives
        // the correct product in [0, 254]
        __m256i p = Fine ? _mm256_mulhi_epu16(_mm256_slli_epi16(load(i), 6), load(i + Half))
                         : _mm256_srli_epi16(_mm256_mullo_epi16(load(i), load(i + Half)), 8);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out + i), p);
    }
#else
    for (int i = 0; i < Half; ++i)
    {
        int c1 = std::clamp(acc[i] + row1[i] + (Row2 ? row2[i] : 0), 0, Fine ? QAFine : QA);
        int c2 = std::clamp(acc[i + Half] + row1[i + Half] + (Row2 ? row2[i + Half] : 0), 0,
                            Fine ? QAFine : QA);
        out[i] = std::int16_t((c1 * c2) >> (Fine ? 10 : 8));
    }
#endif
}

// Activations of one perspective with the configured activation; row2 may be
// null (no second row to add)
void activate_any(bool                row2,
                  const std::int16_t* acc,
                  const std::int16_t* row1,
                  const std::int16_t* r2,
                  std::int16_t*       out) {
#define ACT_CASE(A, F) \
    row2 ? activate<A, F, true>(acc, row1, r2, out) : activate<A, F, false>(acc, row1, r2, out)
    if (net->fine)
    {
        if (net->act == Pairwise)
            ACT_CASE(Pairwise, true);
        else if (net->act == CReLU)
            ACT_CASE(CReLU, true);
        else
            ACT_CASE(SCReLU, true);
    }
    else if (net->act == Pairwise)
        ACT_CASE(Pairwise, false);
    else if (net->act == CReLU)
        ACT_CASE(CReLU, false);
    else
        ACT_CASE(SCReLU, false);
#undef ACT_CASE
}

// Sum over i of a[i] * w[i] (N values)
template<int N = L1>
std::int32_t dot(const std::int16_t* a, const std::int16_t* w) {

#if defined(USE_AVX2)
    __m256i sum0 = _mm256_setzero_si256(), sum1 = _mm256_setzero_si256();
    for (int i = 0; i < N; i += 32)
    {
        sum0 = _mm256_add_epi32(
          sum0, _mm256_madd_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(a + i)),
                                  _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i))));
        sum1 = _mm256_add_epi32(
          sum1, _mm256_madd_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(a + i + 16)),
                                  _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 16))));
    }
    __m256i sum = _mm256_add_epi32(sum0, sum1);
    __m128i s   = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    s           = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s           = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
#else
    std::int32_t sum = 0;
    for (int i = 0; i < N; ++i)
        sum += a[i] * w[i];
    return sum;
#endif
}

// Four dot products with the same activations
template<int N = L1>
void dot4(const std::int16_t* a, const std::int16_t (*w)[2 * L1], std::int32_t* out) {

#if defined(USE_AVX2)
    __m256i s[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(),
                    _mm256_setzero_si256()};
    for (int i = 0; i < N; i += 16)
    {
        const __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i));
        for (int k = 0; k < 4; ++k)
            s[k] = _mm256_add_epi32(
              s[k],
              _mm256_madd_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(w[k] + i))));
    }
    const __m256i s01 = _mm256_hadd_epi32(s[0], s[1]);
    const __m256i s23 = _mm256_hadd_epi32(s[2], s[3]);
    const __m256i t   = _mm256_hadd_epi32(s01, s23);
    const __m128i r   = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out), r);
#else
    for (int k = 0; k < 4; ++k)
        out[k] = dot<N>(a, w[k]);
#endif
}

#if defined(USE_AVX2)
// Indices of the 8 pairs (of 8 packed in a mask) with a non-zero value
struct NnzTable {
    alignas(16) std::uint16_t idx[256][8];
    NnzTable() {
        for (int m = 0; m < 256; ++m)
        {
            int n = 0;
            for (int j = 0; j < 8; ++j)
                if (m & (1 << j))
                    idx[m][n++] = std::uint16_t(j);
            while (n < 8)
                idx[m][n++] = 0;
        }
    }
};
const NnzTable nnzTable;

// out[o] = sum over i of a[i] * w[o][i] for NV * 8 outputs o, computed on the
// non-zero pairs (a[2c], a[2c + 1]) only. w holds the weights as pairs per
// output (w2s). The integer sums are exact: the result is identical to the
// dense dot products.
template<int NV>
void sparse_dot(const std::int16_t* a, const std::int16_t* w, std::int32_t* out) {
    #if defined(USE_AVX512) && (NNUE_L1 % 128 == 0)
    if constexpr (NV % 2 == 0)
    {
        // 16 outputs per register; the indices of the non-zero pairs of 16
        // consecutive pairs are compressed to the front
        alignas(64) std::uint32_t nnz[L1 / 2 + 16];
        int                       count = 0;
        const __m512i iota = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        for (int k = 0; k < L1 / 32; ++k)
        {
            const __m512i   v = _mm512_load_si512(a + 32 * k);
            const __mmask16 m = _mm512_test_epi32_mask(v, v);
            const __m512i   ids =
              _mm512_maskz_compress_epi32(m, _mm512_add_epi32(iota, _mm512_set1_epi32(16 * k)));
            _mm512_storeu_si512(nnz + count, ids);
            count += __builtin_popcount(unsigned(m));
        }
        // Four independent accumulators hide the latency of the multiply-add
        __m512i acc[4][NV / 2];
        for (int j = 0; j < 4; ++j)
            for (int q = 0; q < NV / 2; ++q)
                acc[j][q] = _mm512_setzero_si512();
        const std::int32_t* a32  = reinterpret_cast<const std::int32_t*>(a);
        auto                step = [&](int j, int i) {
            const int           c  = int(nnz[i]);
            const __m512i       b  = _mm512_set1_epi32(a32[c]);
            const std::int16_t* wc = w + c * NV * 16;
            for (int q = 0; q < NV / 2; ++q)
            {
        #if defined(USE_VNNI)
                acc[j][q] = _mm512_dpwssd_epi32(acc[j][q], b, _mm512_loadu_si512(wc + 32 * q));
        #else
                acc[j][q] = _mm512_add_epi32(acc[j][q],
                                             _mm512_madd_epi16(b, _mm512_loadu_si512(wc + 32 * q)));
        #endif
            }
        };
        int i = 0;
        for (; i + 4 <= count; i += 4)
            for (int j = 0; j < 4; ++j)
                step(j, i + j);
        for (; i < count; ++i)
            step(0, i);
        for (int q = 0; q < NV / 2; ++q)
            acc[0][q] = _mm512_add_epi32(_mm512_add_epi32(acc[0][q], acc[1][q]),
                                         _mm512_add_epi32(acc[2][q], acc[3][q]));
        for (int q = 0; q < NV / 2; ++q)
            _mm512_storeu_si512(out + 16 * q, acc[0][q]);
        return;
    }
    #endif

    alignas(16) std::uint16_t nnz[L1 / 2 + 8];
    int                       count = 0;
    const __m256i             zero  = _mm256_setzero_si256();
    for (int k = 0; k < L1 / 16; ++k)
    {
        const __m256i  v = _mm256_load_si256(reinterpret_cast<const __m256i*>(a) + k);
        const unsigned m =
          ~unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, zero)))) & 0xFF;
        const __m128i ids =
          _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(nnzTable.idx[m])),
                        _mm_set1_epi16(short(8 * k)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(nnz + count), ids);
        count += __builtin_popcount(m);
    }

    __m256i acc[NV];
    for (int q = 0; q < NV; ++q)
        acc[q] = zero;
    const std::int32_t* a32 = reinterpret_cast<const std::int32_t*>(a);
    for (int i = 0; i < count; ++i)
    {
        const int           c  = nnz[i];
        const __m256i       b  = _mm256_set1_epi32(a32[c]);
        const std::int16_t* wc = w + c * NV * 16;
        for (int q = 0; q < NV; ++q)
            acc[q] = _mm256_add_epi32(
              acc[q],
              _mm256_madd_epi16(b, _mm256_load_si256(reinterpret_cast<const __m256i*>(wc) + q)));
    }
    for (int q = 0; q < NV; ++q)
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out) + q, acc[q]);
}
#endif

template<typename T>
bool read(std::istream& is, T* data, std::size_t count = 1) {
    is.read(reinterpret_cast<char*>(data), std::streamsize(sizeof(T) * count));
    return bool(is);
}

// Reads count floats and stores them quantized at the given scale, or, in a
// quantized file, the stored quantized values
template<typename T>
bool read_quantized(std::istream& is, T* data, std::size_t count, double scale, bool quantized) {
    if (quantized)
        return read(is, data, count);
    std::vector<float> f(count);
    if (!read(is, f.data(), count))
        return false;
    for (std::size_t i = 0; i < count; ++i)
    {
        double v = std::round(double(f[i]) * scale);
        if (std::abs(v) > double(std::numeric_limits<T>::max()))
            return false;
        data[i] = T(v);
    }
    return true;
}

std::string load_from(std::istream& is, Network& n) {

    std::uint32_t hdr[12];
    if (!read(is, hdr, 12))
        return "file too short";
    if (hdr[0] != Magic && hdr[0] != Magic4 && hdr[0] != Magic5)
        return "not a Duckfish network (format 3, 4 or 5)";
    const std::uint32_t flags = hdr[1];
    if (hdr[2] != L1)
        return "unsupported accumulator size " + std::to_string(hdr[2]) + " (expected "
             + std::to_string(L1) + ")";
    if (flags & 1u)
        return "residual networks (header flag 1, output added to the hand-crafted evaluation) "
               "are no longer supported; use a standalone network";
    n.mirror      = flags & FlagMirror;
    n.duck        = flags & FlagDuck;
    n.r50         = flags & FlagR50;
    n.l2          = int(hdr[3]);
    n.l3          = int(hdr[4]);
    n.buckets     = int(hdr[5]);
    n.r50Buckets  = int(hdr[6]);
    n.outputScale = float(hdr[7]);
    const bool q  = flags & FlagQuantized;
    const bool f4 = hdr[0] == Magic4 || hdr[0] == Magic5;
    n.bucketMode  = f4 ? int(hdr[8]) : 0;
    n.act         = f4 ? int(hdr[9]) : Pairwise;
    n.duckRel     = f4 && (hdr[10] & 1);
    n.kingBuckets = f4 && hdr[11] == 1;
    n.fine        = flags & FlagFine;
    const int qa  = n.fine ? QAFine : QA;
    n.dual        = hdr[0] == Magic5 && (hdr[10] & 2);
    n.skip        = hdr[0] == Magic5 && (hdr[10] & 4);
    n.headInputs  = n.act == Pairwise ? L1 : 2 * L1;
    if (n.l2 > MaxL2 || n.l3 > MaxL3 || (n.l2 > 0) != (n.l3 > 0) || n.buckets < 1
        || n.buckets > MaxOutputBuckets || n.r50Buckets < 1 || n.r50Buckets > MaxR50Buckets
        || (flags & ~127u)
        || (f4
            && (hdr[8] > 2 || hdr[9] > 2 || (hdr[10] & ~(hdr[0] == Magic5 ? 7u : 1u))
                || hdr[11] > 1))
        || ((n.dual || n.skip) && n.l2 == 0) || (n.skip && n.l2 < 2)
        || (n.kingBuckets && (flags & FlagPsqt)) || (n.bucketMode == 2 && n.buckets % 2))
        return "unsupported architecture";

    std::memset(n.duckW, 0, sizeof(n.duckW));
    std::memset(n.r50W, 0, sizeof(n.r50W));
    std::memset(n.psqt, 0, sizeof(n.psqt));
    std::memset(n.head, 0, sizeof(n.head));
    std::memset(n.zeroRow, 0, sizeof(n.zeroRow));
    std::memset(n.relW, 0, sizeof(n.relW));

    // Accumulator weights: |w| <= 1.98 in training, so that the int16
    // accumulators cannot overflow (at most 32 pieces + 2 rows)
    const std::size_t numFeatures = (n.kingBuckets ? MaxKingBuckets : 1) * 768;
    if (!read_quantized(is, n.ftW, numFeatures * L1, qa, q)
        || !read_quantized(is, n.ftB, L1, qa, q))
        return "file too short or weights out of range";
    if (n.duck && !read_quantized(is, n.duckW, 64 * L1, qa, q))
        return "file too short or weights out of range";
    if (n.r50 && !read_quantized(is, n.r50W, std::size_t(n.r50Buckets) * L1, qa, q))
        return "file too short or weights out of range";
    if (n.r50)
    {
        // Bucket 0 (most positions) is folded into the bias, the other buckets
        // keep their difference to it. The int16 sums are the same modulo 2^16,
        // so the evaluation does not change, and bucket 0 needs no extra row.
        for (int b = n.r50Buckets - 1; b >= 0; --b)
            for (int i = 0; i < L1; ++i)
            {
                if (b == 0)
                {
                    n.ftB[i]  = std::int16_t(n.ftB[i] + n.r50W[i]);
                    n.r50W[i] = 0;
                }
                else
                    n.r50W[b * L1 + i] = std::int16_t(n.r50W[b * L1 + i] - n.r50W[i]);
            }
    }
    if (n.duckRel && !read_quantized(is, n.relW, std::size_t(2 * RelRows) * L1, qa, q))
        return "file too short or weights out of range";
    if (flags & FlagPsqt)
    {
        std::vector<std::int32_t> w(std::size_t(NumPsqtInputs) * n.buckets);
        if (!read_quantized(is, w.data(), w.size(), QP, q))
            return "file too short or weights out of range";
        for (int i = 0; i < NumPsqtInputs; ++i)
            for (int b = 0; b < n.buckets; ++b)
                n.psqt[i][b] = w[std::size_t(i) * n.buckets + b];
    }
    for (int b = 0; b < n.buckets; ++b)
    {
        Network::Head& h  = n.head[b];
        const int      l2 = std::max(n.l2, 1);  // a direct output is one "first layer" neuron
        for (int j = 0; j < l2; ++j)
            if (!read_quantized(is, h.w2[j], n.headInputs, QB, q))
                return "file too short or weights out of range";
        if (!read(is, h.b2, l2))
            return "file too short";
        if (n.l2 > 0)
        {
            float     w3[2 * MaxL2];
            const int in3 = n.l3in();
            for (int j = 0; j < n.l3; ++j)
            {
                if (!read(is, w3, in3))
                    return "file too short";
                for (int i = 0; i < in3; ++i)
                    h.w3[i][j] = w3[i];
            }
            if (!read(is, h.b3, n.l3) || !read(is, h.w4, n.l3) || !read(is, &h.b4))
                return "file too short";
        }
    }
    if (is.peek() != std::char_traits<char>::eof())
        return "file too long";
    n.sparseHead = n.l2 > 0 && n.l2 % 8 == 0 && n.headInputs == L1;
    if (n.sparseHead)
        for (int b = 0; b < n.buckets; ++b)
            for (int c = 0; c < L1 / 2; ++c)
                for (int o = 0; o < n.l2; ++o)
                    for (int k = 0; k < 2; ++k)
                        n.head[b].w2s[(c * n.l2 + o) * 2 + k] = n.head[b].w2[o][2 * c + k];
    return "";
}

}  // namespace


std::string load(const std::string& evalFile) {

    if (evalFile.empty())  // back to the hand-crafted evaluation
    {
        net.reset();
        netName.clear();
        return "";
    }

    auto        n = std::make_unique<Network>();
    std::string err;
    if (evalFile == EvalFileDefaultName && gEmbeddedNNUESize > 1)
    {
        std::istringstream embedded(
          std::string(reinterpret_cast<const char*>(gEmbeddedNNUEData), gEmbeddedNNUESize));
        err = load_from(embedded, *n);
    }
    else
    {
        std::ifstream file(evalFile, std::ios::binary);
        if (file)
            err = load_from(file, *n);
        else
            err = "cannot open file";
    }

    if (!err.empty())
        return "Failed to load network " + evalFile + ": " + err;

    net     = std::move(n);
    netName = evalFile;
    ++netId;
    return "";
}

bool is_loaded() { return bool(net); }

std::string info() {
    if (!net)
        return "no network loaded";
    std::stringstream ss;
    ss << netName << " ((" << (net->kingBuckets ? "4 x 768" : "768") << " -> " << L1 << ") x 2 -> "
       << (net->act == Pairwise ? "pairwise"
           : net->act == CReLU  ? "CReLU"
                                : "SCReLU")
       << " -> ";
    if (net->l2)
        ss << net->l2 << (net->skip ? " (skip)" : "") << (net->dual ? " (dual)" : "") << " -> "
           << net->l3 << " -> ";
    ss << "1, " << net->buckets << " output buckets" << (net->mirror ? ", mirrored" : "")
       << (net->bucketMode == 1   ? " (non-pawn pieces)"
           : net->bucketMode == 2 ? " (pieces x king rank)"
                                  : "")
       << (net->duck ? ", duck" : "") << (net->duckRel ? ", duck-king offsets" : "")
       << (net->r50 ? ", rule 50" : "") << (net->fine ? ", fine quantization" : "") << ")";
    return ss.str();
}

Value evaluate(const Position& pos) {

    assert(net);

    update_accumulator(pos);

    const Accumulator& acc = pos.state()->accumulator;

#ifndef NDEBUG
    {
        auto check = std::make_unique<Accumulator>();
        refresh(pos, *check, WHITE);
        refresh(pos, *check, BLACK);
        assert(!std::memcmp(check->values, acc.values, sizeof(acc.values)));
        assert(!std::memcmp(check->psqt, acc.psqt, sizeof(acc.psqt)));
        assert(!std::memcmp(check->orientKey, acc.orientKey, sizeof(acc.orientKey)));
    }
#endif

    const Color  us     = pos.side_to_move();
    const int    bucket = bucket_of(pos);
    const Square duck   = pos.duck_square();

    // Activations (side to move first) with the duck and rule-50 rows
    alignas(64) std::int16_t a[2 * L1];
    // Bucket 0 of the rule-50 rows is zero (folded into the bias at loading)
    const int           r50Bucket = std::min(pos.rule50_count() / 9, net->r50Buckets - 1);
    const std::int16_t* r50Row    = r50Bucket > 0 ? net->r50W + r50Bucket * L1 : nullptr;
    std::int64_t        psqt      = 0;
    for (Color c : {us, ~us})
    {
        const int           orientation = (c == WHITE ? 0 : 56) ^ (acc.orientKey[c] & 1 ? 7 : 0);
        const int           duckIdx     = duck != SQ_NONE ? int(duck) ^ orientation : -1;
        const std::int16_t* duckRow     = duckIdx >= 0 ? net->duckW + duckIdx * L1 : net->zeroRow;
        alignas(64) std::int16_t sum[L1];
        if (net->duckRel && duckIdx >= 0 && pos.pieces(c, KING) && pos.pieces(~c, KING))
        {
            // Duck square relative to the own and to the enemy king
            const int r0 = rel_index(duckIdx, int(lsb(pos.pieces(c, KING))) ^ orientation);
            const int r1 = rel_index(duckIdx, int(lsb(pos.pieces(~c, KING))) ^ orientation);
            const std::int16_t* w0 = net->relW + r0 * L1;
            const std::int16_t* w1 = net->relW + (RelRows + r1) * L1;
            for (int i = 0; i < L1; ++i)
                sum[i] = std::int16_t(duckRow[i] + w0[i] + w1[i]);
            duckRow = sum;
        }
        std::int16_t* out = a + (c == us ? 0 : net->headInputs / 2);
        activate_any(r50Row != nullptr, acc.values[c], duckRow, r50Row, out);
        const std::int32_t p =
          acc.psqt[c][bucket] + (duckIdx >= 0 ? net->psqt[768 + duckIdx][bucket] : 0);
        psqt += c == us ? p : -p;
    }

    // Head
    const Network::Head& h  = net->head[bucket];
    const float          qa = float(net->fine ? QAFine : QA);
    float                out;
    const float          inScale =
      net->act == CReLU ? 1.0f / (qa * QB) : 1.0f / (qa * qa / (net->fine ? 1024 : 256) * QB);
    const bool wide = net->headInputs != L1;
    if (net->l2 == 0)
        out = float(wide ? dot<2 * L1>(a, h.w2[0]) : dot(a, h.w2[0])) * inScale + h.b2[0];
    else
    {
        std::int32_t      sums[MaxL2];
        alignas(32) float a3[MaxL3];
        int               j = 0;
#if defined(USE_AVX2)
        if (net->sparseHead)
        {
            switch (net->l2 / 8)
            {
            case 1 :
                sparse_dot<1>(a, h.w2s, sums);
                break;
            case 2 :
                sparse_dot<2>(a, h.w2s, sums);
                break;
            case 3 :
                sparse_dot<3>(a, h.w2s, sums);
                break;
            default :
                sparse_dot<4>(a, h.w2s, sums);
            }
            j = net->l2;
        }
#endif
        for (; j + 4 <= net->l2; j += 4)
            wide ? dot4<2 * L1>(a, h.w2 + j, sums + j) : dot4(a, h.w2 + j, sums + j);
        for (; j < net->l2; ++j)
            sums[j] = wide ? dot<2 * L1>(a, h.w2[j]) : dot(a, h.w2[j]);

        std::memcpy(a3, h.b3, sizeof(a3));
        const int hidden = net->hidden2();
        for (int i = 0; i < hidden; ++i)
        {
            const float z  = float(sums[i]) * inScale + h.b2[i];
            const float a2 = std::clamp(z, 0.0f, 1.0f);
            for (int k = 0; k < MaxL3; ++k)
                a3[k] += a2 * h.w3[i][k];
            if (net->dual)
            {
                const float sq = std::min(z * z, 1.0f);
                for (int k = 0; k < MaxL3; ++k)
                    a3[k] += sq * h.w3[hidden + i][k];
            }
        }
        out = h.b4;
        if (net->skip)  // the last neuron of the first layer goes to the output
            out += float(sums[hidden]) * inScale + h.b2[hidden];
        for (int k = 0; k < net->l3; ++k)
            out += h.w4[k] * std::clamp(a3[k], 0.0f, 1.0f);
    }
    out += float(psqt) / QP;

    return Value(int(out * net->outputScale));
}

}  // namespace Stockfish::Eval::NNUE
