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

#include "position.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <cstddef>
#include <cstring>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string_view>

#include "bitboard.h"
#include "history.h"
#include "misc.h"
#include "movegen.h"
#include "uci.h"

using std::string;

namespace Stockfish {

using namespace Attacks;

namespace Zobrist {

// constexpr-generated Zobrist constants
struct Keys {
    Key psq[PIECE_NB][SQUARE_NB];
    Key enpassant[FILE_NB];
    Key castling[CASTLING_RIGHT_NB];
    Key side, noPawns;
    Key duck[SQUARE_NB];
};

constexpr Keys generate_keys() {
    Keys k{};
    u64  s    = 1070372;
    auto next = [&s] {
        s ^= s >> 12;
        s ^= (s << 25) & 0xFFFFFFFFFFFFFFFFULL;
        s ^= s >> 27;
        return Key((s * 2685821657736338717ULL) & 0xFFFFFFFFFFFFFFFFULL);
    };
    for (Piece pc : {W_PAWN, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING, B_PAWN, B_KNIGHT,
                     B_BISHOP, B_ROOK, B_QUEEN, B_KING})
        for (Square sq = SQ_A1; sq <= SQ_H8; ++sq)
            k.psq[pc][sq] = next();
    // Pawns on these squares will promote: keep the impossible placements zero
    for (Square sq = SQ_A8; sq <= SQ_H8; ++sq)
        k.psq[W_PAWN][sq] = Key(0);
    for (Square sq = SQ_A1; sq <= SQ_H1; ++sq)
        k.psq[B_PAWN][sq] = Key(0);
    for (auto& e : k.enpassant)
        e = next();
    for (auto& c : k.castling)
        c = next();
    k.side    = next();
    k.noPawns = next();
    for (auto& d : k.duck)
        d = next();
    return k;
}

constexpr Keys keys = generate_keys();

constexpr auto& psq       = keys.psq;
constexpr auto& enpassant = keys.enpassant;
constexpr auto& castling  = keys.castling;
constexpr auto& side      = keys.side;
constexpr auto& noPawns   = keys.noPawns;
constexpr auto& duck      = keys.duck;

// No combination of ep, castling and stm key components may cancel, so that a
// matching piecePlacement and Zobrist key guarantee a unique position.
static_assert(
  [] {
      for (int a = 0; a < CASTLING_RIGHT_NB; ++a)
          for (int b = 0; b < CASTLING_RIGHT_NB; ++b)
              for (int f1 = 0; f1 <= FILE_NB; ++f1)      // 0 means no ep component
                  for (int f2 = 0; f2 <= FILE_NB; ++f2)  // 0 means no ep component
                      for (int stm = 0; stm < 2; ++stm)
                      {
                          Key cr   = castling[a] ^ castling[b];
                          Key ep   = (f1 ? enpassant[f1 - 1] : 0) ^ (f2 ? enpassant[f2 - 1] : 0);
                          Key stmd = stm ? side : 0;
                          if (cr == 0 && ep == 0 && stmd == 0)
                              continue;  // identical components
                          if ((cr ^ ep ^ stmd) == 0)
                              return false;  // a cancellation exists
                      }
      return true;
  }(),
  "Zobrist ep/castling/stm keys must not cancel: matching piecePlacement "
  "and key guarantee a unique position");

}

namespace {

constexpr std::string_view PieceToChar(" PNBRQK  pnbrqk");
constexpr char             DuckChar = '*';

static constexpr Piece Pieces[] = {W_PAWN, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING,
                                   B_PAWN, B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING};

// Pack pieces into nibbles: lower half of the board to even nibbles, upper half to odd nibbles
inline std::array<u8, 32> pack_pieces(const std::array<Piece, SQUARE_NB>& arr) {
    std::array<u8, 32> p;
    for (int k = 0; k < 32; k += 8)
    {
        u64 a, b;
        memcpy(&a, &arr[k], 8);
        memcpy(&b, &arr[k + 32], 8);
        a |= b << 4;
        memcpy(&p[k], &a, 8);
    }
    return p;
}

}  // namespace


// Returns an ASCII representation of the position
std::ostream& operator<<(std::ostream& os, const Position& pos) {

    os << "\n +---+---+---+---+---+---+---+---+\n";

    for (Rank r = RANK_8;; --r)
    {
        for (File f = FILE_A; f <= FILE_H; ++f)
        {
            const Square s = make_square(f, r);
            os << " | " << (s == pos.duck_square() ? DuckChar : PieceToChar[pos.piece_on(s)]);
        }

        os << " | " << (1 + r) << "\n +---+---+---+---+---+---+---+---+\n";

        if (r == RANK_1)
            break;
    }

    os << "   a   b   c   d   e   f   g   h\n"
       << "\nFen: " << pos.fen() << "\nKey: " << std::hex << std::uppercase << std::setfill('0')
       << std::setw(16) << pos.key() << std::setfill(' ') << std::dec << "\nDuck: "
       << (pos.duck_square() == SQ_NONE ? std::string("none")
                                        : UCIEngine::square(pos.duck_square()));

    return os;
}


// Initializes the position object with the given FEN string.
// The FEN string is strictly validated; if it is invalid or inconsistent,
// a PositionSetError describing the problem is returned, otherwise std::nullopt.
std::optional<PositionSetError>
Position::set(const string& fenStr, bool isChess960, StateInfo* si) {
    /*
   A FEN string defines a particular position using only the ASCII character set.

   A FEN string contains six fields separated by a space. The fields are:

   1) Piece placement (from white's perspective). Each rank is described, starting
      with rank 8 and ending with rank 1. Within each rank, the contents of each
      square are described from file A through file H. Following the Standard
      Algebraic Notation (SAN), each piece is identified by a single letter taken
      from the standard English names. White pieces are designated using upper-case
      letters ("PNBRQK") whilst Black uses lowercase ("pnbrqk"). The duck is
      designated with "*" (as in Fairy-Stockfish). Blank squares are noted using
      digits 1 through 8 (the number of blank squares), and "/" separates ranks.

   2) Active color. "w" means white moves next, "b" means black.

   3) Castling availability. If neither side can castle, this is "-". Otherwise,
      this has one or more letters: "K" (White can castle kingside), "Q" (White
      can castle queenside), "k" (Black can castle kingside), and/or "q" (Black
      can castle queenside).

   4) En passant target square (in algebraic notation). If there's no en passant
      target square, this is "-". If a pawn has just made a 2-square move, this
      is the position "behind" the pawn. Following X-FEN standard, this is recorded
      only if there is a pawn in position to make an en passant capture, and if
      there really is a pawn that might have advanced two squares.

   5) Halfmove clock. This is the number of halfmoves since the last pawn advance
      or capture. This is used to determine if a draw can be claimed under the
      fifty-move rule.

   6) Fullmove number. The number of the full move. It starts at 1, and is
      incremented after Black's move.
*/

    unsigned char      token;
    std::istringstream ss(fenStr);

    std::memset(reinterpret_cast<char*>(this), 0, sizeof(Position));
    std::memset(si, 0, sizeof(StateInfo));
    st             = si;
    st->duckSquare = SQ_NONE;

    ss >> std::noskipws;

    int numPieces = 0;
    int file      = FILE_A;
    int rank      = RANK_8;

    // 1. Piece placement
    for (;;)
    {
        if (!(ss >> token))
            return PositionSetError("Invalid FEN. Unexpected end of stream.");

        if (isspace(token))
            break;

        if (isdigit(token))
        {
            const int diff = (token - '0');
            if (diff < 1 || diff > 8)
                return PositionSetError("Invalid FEN. Invalid number of squares to skip.");

            file += diff;
            if (file > FILE_NB)
                return PositionSetError("Invalid FEN. Invalid file reached.");
        }
        else if (token == '/')
        {
            if (file != FILE_NB)
                return PositionSetError(
                  "Invalid FEN. Trying to end rank when not at the end of it.");

            --rank;
            file = FILE_A;

            if (rank < RANK_1)
                return PositionSetError("Invalid FEN. Invalid rank reached.");
        }
        else if (token == DuckChar)
        {
            if (file >= FILE_NB)
                return PositionSetError("Invalid FEN. Invalid file reached.");

            if (st->duckSquare != SQ_NONE)
                return PositionSetError("Invalid FEN. More than one duck on the board.");

            place_duck(make_square(File(file), Rank(rank)));

            ++file;
        }
        else
        {
            if (file >= FILE_NB)
                return PositionSetError("Invalid FEN. Invalid file reached.");

            const usize idx = PieceToChar.find(token);
            if (idx == string::npos || token == ' ')
                return PositionSetError(std::string("Invalid FEN. Invalid piece: ")
                                        + std::string(1, token));

            if (++numPieces > 32)
                return PositionSetError("Invalid FEN. More than 32 pieces on the board.");

            const Square sq = make_square(File(file), Rank(rank));
            put_piece(Piece(idx), sq);

            ++file;
        }
    }

    if (rank != RANK_1 || file != FILE_NB)
        return PositionSetError("Invalid FEN. Board state encoding ended but cursor not at end.");

    if (pieces(PAWN) & (Rank1BB | Rank8BB))
        return PositionSetError("Unsupported position. Pawns on the first or eighth rank.");

    // A missing king means that it has been captured and the game is over.
    // Such terminal positions are accepted, no moves are generated for them.
    if (count<KING>(WHITE) > 1 || count<KING>(BLACK) > 1 || !pieces(KING))
        return PositionSetError("Unsupported position. Incorrect number of kings.");

    for (Color c : {WHITE, BLACK})
    {
        if (count<PAWN>(c) > 8)
            return PositionSetError(std::string("Unsupported position. ")
                                    + (c == WHITE ? "WHITE" : "BLACK") + " has more than 8 pawns.");

        int additional = std::max(count<KNIGHT>(c) - 2, 0) + std::max(count<BISHOP>(c) - 2, 0)
                       + std::max(count<ROOK>(c) - 2, 0) + std::max(count<QUEEN>(c) - 1, 0);
        if (additional > 8 - count<PAWN>(c))
            return PositionSetError(std::string("Unsupported position. Too many pieces for ")
                                    + (c == WHITE ? "WHITE." : "BLACK."));
    }

    // 2. Active color
    if (!(ss >> token))
        return PositionSetError("Invalid FEN. Unexpected end of stream.");
    if (token != 'w' && token != 'b')
        return PositionSetError(std::string("Invalid FEN. Invalid side to move: ")
                                + std::string(1, token));
    sideToMove = (token == 'w' ? WHITE : BLACK);
    if (!(ss >> token) || !isspace(token) || ss.eof())
        return PositionSetError("Invalid FEN. Expected whitespace after side to move.");

    // 3. Castling availability. Compatible with 3 standards: Normal FEN standard,
    // Shredder-FEN that uses the letters of the columns on which the rooks began
    // the game instead of KQkq and also X-FEN standard that, in case of Chess960,
    // if an inner rook is associated with the castling right, the castling tag is
    // replaced by the file letter of the involved rook, as for the Shredder-FEN.
    //
    // NOTE: Due to the prevalence of incorrect (or missing) castling rights the
    // validation is less strict. However, incorrect castling rights are still sanitized.
    int num_castling_rights = 0;
    for (;;)
    {
        if (!(ss >> token))
            break;

        if (isspace(token))
            break;

        if (num_castling_rights == 0 && token == '-')
        {
            ss >> std::ws;
            break;
        }

        if (++num_castling_rights > 4)
            return PositionSetError("Invalid FEN. Maximum of 4 castling rights can be specified.");

        Square rsq  = SQ_NONE;
        Square ksq  = SQ_NONE;
        Color  c    = islower(token) ? BLACK : WHITE;
        Piece  rook = make_piece(c, ROOK);
        Piece  king = make_piece(c, KING);

        token = char(toupper(token));

        if (token == 'K' || token == 'Q')
        {
            const int dir = token == 'K' ? -1 : 1;
            Square    sq  = relative_square(c, token == 'K' ? SQ_H1 : SQ_A1);
            // Look for a rook and a king for the castling. King must come later.
            // Only the first rook is noted.
            // If the castling rights are available the king must always be between files 2 and 7 inclusive
            // so there is no need to check the last square.
            for (int i = 0; i < 7; ++i, sq = Square(sq + dir))
            {
                const Piece pc = piece_on(sq);
                if (pc == king)
                {
                    ksq = sq;
                    break;
                }
                else if (pc == rook && rsq == SQ_NONE)
                    rsq = sq;
            }
        }
        else if (token >= 'A' && token <= 'H')
        {
            const Square rsqCandidate = make_square(File(token - 'A'), relative_rank(c, RANK_1));
            if (piece_on(rsqCandidate) == rook)
                rsq = rsqCandidate;

            // If the castling rights are available the king must always be between files 2 and 7 inclusive.
            Square sq = count<KING>(c) ? square<KING>(c) : SQ_NONE;
            if (sq != SQ_NONE && relative_rank(c, sq) == RANK_1 && file_of(sq) >= FILE_B
                && file_of(sq) <= FILE_G)
                ksq = sq;
        }
        else
            return PositionSetError(std::string("Invalid FEN. Expected castling rights. Got: ")
                                    + std::string(1, token));

        // Only apply castling rights if they can be valid.
        if (ksq != SQ_NONE && rsq != SQ_NONE)
            set_castling_right(c, rsq);
    }

    // 4. En passant square.
    // Ignore if square is invalid or not on side to move relative rank 6.
    unsigned char col = '-', row;
    ss >> col;
    st->epSquare = SQ_NONE;
    if (col != '-')
    {
        if (!(ss >> row))
            return PositionSetError("Invalid FEN. Unexpected end of stream.");

        if ((col >= 'a' && col <= 'h') && (row == (sideToMove == WHITE ? '6' : '3')))
        {
            const Square epSq = make_square(File(col - 'a'), Rank(row - '1'));

            Bitboard pawns  = attacks_bb(PAWN, epSq, ~sideToMove) & pieces(sideToMove, PAWN);
            Bitboard target = (pieces(~sideToMove, PAWN) & (epSq + pawn_push(~sideToMove)));

            // En passant square will be considered only if
            // a) side to move have a pawn threatening epSquare
            // b) there is an enemy pawn in front of epSquare
            // c) there is no piece (or the duck) on epSquare and no piece behind
            //    epSquare (the duck may have been placed on the pawn's origin square)
            // In duck chess there are no pins, so the capture is then always legal.
            if (pawns && target && empty(epSq)
                && !((pieces(WHITE) | pieces(BLACK)) & (epSq + pawn_push(sideToMove))))
                st->epSquare = epSq;
        }
        else
            return PositionSetError("Invalid FEN. Invalid en-passant square.");
    }

    // 5-6. Halfmove clock and fullmove number
    ss >> std::skipws >> st->rule50 >> gamePly;

    // Limit at 2**15 as it's used multiplicatively with position evaluation during search.
    if (st->rule50 < 0 || st->rule50 > 32767)
        return PositionSetError("Unsupported position. Rule50 counter out of range.");

    if (gamePly < 0 || gamePly > 100000)
        return PositionSetError("Unsupported position. Game ply out of range.");

    // Convert from fullmove starting from 1 to gamePly starting from 0,
    // handle also common incorrect FEN with fullmove = 0.
    gamePly = std::max(2 * (gamePly - 1), 0) + (sideToMove == BLACK);

    chess960 = isChess960;
    set_state();

    assert(pos_is_ok());

    return std::nullopt;
}


// Helper function used to set castling
// rights given the corresponding color and the rook starting square.
void Position::set_castling_right(Color c, Square rfrom) {

    Square         kfrom = square<KING>(c);
    CastlingRights cr    = c & (kfrom < rfrom ? KING_SIDE : QUEEN_SIDE);

    st->castlingRights |= cr;
    castlingRightsMask[kfrom] |= cr;
    castlingRightsMask[rfrom] |= cr;
    castlingRookSquare[cr] = rfrom;

    Square kto = relative_square(c, cr & KING_SIDE ? SQ_G1 : SQ_C1);
    Square rto = relative_square(c, cr & KING_SIDE ? SQ_F1 : SQ_D1);

    castlingPath[cr] = (between_bb(rfrom, rto) | between_bb(kfrom, kto)) & ~(kfrom | rfrom);
}


// Puts the duck on the given square (removing it from its old square, if any).
// Does not update the hash key.
void Position::place_duck(Square s) {

    if (st->duckSquare != SQ_NONE)
        byTypeBB[ALL_PIECES] ^= st->duckSquare;

    st->duckSquare = s;

    if (s != SQ_NONE)
        byTypeBB[ALL_PIECES] |= s;
}


// Computes the squares attacked by the side not to move, lazily called by
// threats_by(). Slider attacks see through our own king.
void Position::compute_threats() const {

    Bitboard occ            = pieces() ^ pieces(sideToMove, KING);
    st->threats[ALL_PIECES] = st->threats[PAWN]    = xattacks_by(PAWN, ~sideToMove, occ);
    st->threats[ALL_PIECES] |= st->threats[KNIGHT] = xattacks_by(KNIGHT, ~sideToMove, occ);
    st->threats[ALL_PIECES] |= st->threats[BISHOP] = xattacks_by(BISHOP, ~sideToMove, occ);
    st->threats[ALL_PIECES] |= st->threats[ROOK]   = xattacks_by(ROOK, ~sideToMove, occ);
    st->threats[ALL_PIECES] |= st->threats[QUEEN]  = xattacks_by(QUEEN, ~sideToMove, occ);
    st->threats[ALL_PIECES] |= st->threats[KING]   = xattacks_by(KING, ~sideToMove, occ);
}


// Computes the hash keys of the position, and other
// data that once computed is updated incrementally as moves are made.
// The function is only used when a new position is set up
void Position::set_state() const {

    st->key               = 0;
    st->minorPieceKey     = 0;
    st->nonPawnKey[WHITE] = st->nonPawnKey[BLACK] = 0;
    st->pawnKey                                   = Zobrist::noPawns;
    st->nonPawnMaterial[WHITE] = st->nonPawnMaterial[BLACK] = VALUE_ZERO;
    st->threats[ALL_PIECES]                                 = 0;

    for (Bitboard b = pieces(WHITE) | pieces(BLACK); b;)
    {
        Square s  = pop_lsb(b);
        Piece  pc = piece_on(s);
        st->key ^= Zobrist::psq[pc][s];

        if (type_of(pc) == PAWN)
            st->pawnKey ^= Zobrist::psq[pc][s];

        else
        {
            st->nonPawnKey[color_of(pc)] ^= Zobrist::psq[pc][s];

            if (type_of(pc) != KING)
            {
                st->nonPawnMaterial[color_of(pc)] += PieceValue[pc];

                if (type_of(pc) <= BISHOP)
                    st->minorPieceKey ^= Zobrist::psq[pc][s];
            }
        }
    }

    if (st->epSquare != SQ_NONE)
        st->key ^= Zobrist::enpassant[file_of(st->epSquare)];

    if (st->duckSquare != SQ_NONE)
        st->key ^= Zobrist::duck[st->duckSquare];

    if (sideToMove == BLACK)
        st->key ^= Zobrist::side;

    st->key ^= Zobrist::castling[st->castlingRights];
    st->materialKey = compute_material_key();

    st->piecePlacement = pack_pieces(board);
}

Key Position::compute_material_key() const {
    Key k = 0;
    for (Piece pc : Pieces)
        for (int cnt = 0; cnt < pieceCount[pc]; ++cnt)
            k ^= Zobrist::psq[pc][8 + cnt];
    return k;
}


// Returns a FEN representation of the position. In case of
// Chess960 the Shredder-FEN notation is used. The duck is written as "*".
string Position::fen() const {

    int                emptyCnt;
    std::ostringstream ss;

    for (Rank r = RANK_8;; --r)
    {
        for (File f = FILE_A; f <= FILE_H; ++f)
        {
            for (emptyCnt = 0; f <= FILE_H && empty(make_square(f, r)); ++f)
                ++emptyCnt;

            if (emptyCnt)
                ss << emptyCnt;

            if (f <= FILE_H)
            {
                const Square s = make_square(f, r);
                ss << (s == duck_square() ? DuckChar : PieceToChar[piece_on(s)]);
            }
        }

        if (r == RANK_1)
            break;
        ss << '/';
    }

    ss << (sideToMove == WHITE ? " w " : " b ");

    if (can_castle(WHITE_OO))
        ss << (chess960 ? char('A' + file_of(castling_rook_square(WHITE_OO))) : 'K');

    if (can_castle(WHITE_OOO))
        ss << (chess960 ? char('A' + file_of(castling_rook_square(WHITE_OOO))) : 'Q');

    if (can_castle(BLACK_OO))
        ss << (chess960 ? char('a' + file_of(castling_rook_square(BLACK_OO))) : 'k');

    if (can_castle(BLACK_OOO))
        ss << (chess960 ? char('a' + file_of(castling_rook_square(BLACK_OOO))) : 'q');

    if (!can_castle(ANY_CASTLING))
        ss << '-';

    ss << (ep_square() == SQ_NONE ? " - " : " " + UCIEngine::square(ep_square()) + " ")
       << st->rule50 << " " << 1 + (gamePly - (sideToMove == BLACK)) / 2;

    return ss.str();
}


// Computes a bitboard of all pieces which attack a given square.
// Slider attacks use the occupied bitboard to indicate occupancy
// (which normally includes the duck).
Bitboard Position::attackers_to(Square s, Bitboard occupied) const {

    const auto [bishopAttacks, rookAttacks] = both_attacks_bb(s, occupied);

    return (rookAttacks & pieces(ROOK, QUEEN)) | (bishopAttacks & pieces(BISHOP, QUEEN))
         | (attacks_bb(PAWN, s, BLACK) & pieces(WHITE, PAWN))
         | (attacks_bb(PAWN, s, WHITE) & pieces(BLACK, PAWN))
         | (attacks_bb(KNIGHT, s) & pieces(KNIGHT)) | (attacks_bb(KING, s) & pieces(KING));
}


namespace {

// Level of an attack by `attackers` (non-empty) on the king on ksq, where
// `nonSliders` are the pawns, knights and king among the attackers and `duck`
// is the square the duck has to leave.
CheckLevel
attack_level(Square ksq, Bitboard attackers, Bitboard nonSliders, Bitboard occupied, Square duck) {

    if (more_than_one(attackers) || nonSliders)
        return HARD_CHECK;

    const Square   s           = lsb(attackers);
    const Bitboard rookAttacks = attacks_bb(ROOK, ksq, occupied);
    Bitboard       blocks      = (rookAttacks & s)
                                 ? rookAttacks & attacks_bb(ROOK, s, occupied)
                                 : attacks_bb(BISHOP, ksq, occupied) & attacks_bb(BISHOP, s, occupied);

    if (duck != SQ_NONE)
        blocks &= ~square_bb(duck);

    return blocks ? SOFT_CHECK : HARD_CHECK;
}

}  // namespace

// Returns the pseudo-check level of the side to move.
CheckLevel Position::check_level() const {

    const Bitboard attackers = king_attackers();
    if (!attackers)
        return NO_CHECK;

    return attack_level(square<KING>(sideToMove), attackers, attackers & pieces(PAWN, KNIGHT, KING),
                        pieces() ^ duck(), duck_square());
}

// Returns the pseudo-check level of the opponent after the (pseudo-legal) move m
// with the duck on `duck` (SQ_NONE: duck square unknown), i.e. the check level
// of the next position, without doing the move.
CheckLevel Position::gives_check(Move m, Square duckSq) const {

    const Color us = sideToMove;

    if (!pieces(~us, KING))
        return NO_CHECK;

    const Square ksq  = square<KING>(~us);
    const Square from = m.from_sq();
    Square       to   = m.to_sq();
    PieceType    pt   = type_of(piece_on(from));

    Bitboard occupied = (pieces() ^ duck() ^ from) | to;
    Bitboard pawns    = pieces(us, PAWN);
    Bitboard knights  = pieces(us, KNIGHT);
    Bitboard bishops  = pieces(us, BISHOP, QUEEN);
    Bitboard rooks    = pieces(us, ROOK, QUEEN);
    Bitboard kings    = pieces(us, KING);

    if (m.type_of() == CASTLING)
    {
        const Square kto = relative_square(us, to > from ? SQ_G1 : SQ_C1);
        const Square rto = relative_square(us, to > from ? SQ_F1 : SQ_D1);
        occupied         = (occupied ^ to) | kto | rto;
        rooks            = (rooks ^ to) | rto;
        kings            = (kings ^ from) | kto;
    }
    else
    {
        if (m.type_of() == EN_PASSANT)
            occupied ^= to - pawn_push(us);

        if (m.type_of() == PROMOTION)
        {
            pawns ^= from;
            pt = m.promotion_type();
        }
        else
            (pt == PAWN     ? pawns
             : pt == KNIGHT ? knights
             : pt == BISHOP ? bishops
             : pt == ROOK   ? rooks
             : pt == QUEEN  ? rooks
                            : kings) ^= from;

        Bitboard& dest = pt == PAWN   ? pawns
                       : pt == KNIGHT ? knights
                       : pt == BISHOP ? bishops
                       : pt == ROOK   ? rooks
                       : pt == QUEEN  ? rooks
                                      : kings;
        dest |= to;
        if (pt == QUEEN)
        {
            if (m.type_of() != PROMOTION)
                bishops ^= from;
            bishops |= to;
        }
        // A capture removes an enemy piece, our sets are not affected
    }

    const Bitboard nonSliders = (attacks_bb(PAWN, ksq, ~us) & pawns)
                              | (attacks_bb(KNIGHT, ksq) & knights)
                              | (attacks_bb(KING, ksq) & kings);
    const Bitboard attackers = nonSliders | (attacks_bb(ROOK, ksq, occupied) & rooks)
                             | (attacks_bb(BISHOP, ksq, occupied) & bishops);

    if (!attackers)
        return NO_CHECK;

    return attack_level(ksq, attackers, nonSliders, occupied, duckSq);
}


// Tests whether a random move is legal. It is used to validate moves from the
// TT that can be corrupted due to SMP concurrent access or hash position key
// aliasing. As there is no check in duck chess, every pseudo-legal move is
// legal, provided the duck is placed on a square that is empty after the piece
// move (the duck must move, so it cannot stay on its current square).
bool Position::legal(Move m) const {

    if (!m.is_ok())
        return false;

    const Color  us   = sideToMove;
    const Square from = m.from_sq();
    const Square to   = m.to_sq();
    const Square duck = m.duck_sq();
    const Piece  pc   = moved_piece(m);

    // The game is over if one of the kings has been captured
    if (!has_king(us) || !has_king(~us))
        return false;

    // If the 'from' square is not occupied by a piece belonging to the side to
    // move, the move is obviously not legal.
    if (pc == NO_PIECE || color_of(pc) != us)
        return false;

    // Occupancy after the piece move (but before the duck is moved)
    Bitboard occAfter;

    switch (m.type_of())
    {
    case CASTLING : {
        if (type_of(pc) != KING || piece_on(to) != make_piece(us, ROOK))
            return false;

        const CastlingRights cr = us & (to > from ? KING_SIDE : QUEEN_SIDE);
        if (!can_castle(cr) || castling_rook_square(cr) != to || castling_impeded(cr))
            return false;

        const Square kto = relative_square(us, cr & KING_SIDE ? SQ_G1 : SQ_C1);
        const Square rto = relative_square(us, cr & KING_SIDE ? SQ_F1 : SQ_D1);
        occAfter         = (pieces() ^ from ^ to) | kto | rto;
        break;
    }

    case EN_PASSANT : {
        if (type_of(pc) != PAWN || to != ep_square() || !(attacks_bb(PAWN, from, us) & to))
            return false;

        occAfter = (pieces() ^ from ^ (to - pawn_push(us))) | to;
        break;
    }

    case PROMOTION : {
        if (type_of(pc) != PAWN || relative_rank(us, to) != RANK_8)
            return false;

        const bool isCapture = bool(attacks_bb(PAWN, from, us) & pieces(~us) & to);
        const bool isPush    = from + pawn_push(us) == to && empty(to);

        if (!isCapture && !isPush)
            return false;

        occAfter = (pieces() ^ from) | to;
        break;
    }

    default : {  // NORMAL
        // Is not a promotion, so the promotion piece must be empty
        if (m.promotion_type() != KNIGHT)
            return false;

        // The destination square must be empty or occupied by an enemy piece
        if (!((pieces(~us) | ~pieces()) & to))
            return false;

        if (type_of(pc) == PAWN)
        {
            // Promotion moves are handled above, so destination cannot be on the 8th/1st rank
            if ((Rank8BB | Rank1BB) & to)
                return false;

            // Check if it's a valid capture, single push, or double push
            const bool isCapture    = bool(attacks_bb(PAWN, from, us) & pieces(~us) & to);
            const bool isSinglePush = (from + pawn_push(us) == to) && empty(to);
            const bool isDoublePush = (from + 2 * pawn_push(us) == to)
                                   && (relative_rank(us, from) == RANK_2) && empty(to)
                                   && empty(to - pawn_push(us));

            if (!(isCapture || isSinglePush || isDoublePush))
                return false;
        }
        else if (!(attacks_bb(type_of(pc), from, pieces()) & to))
            return false;

        occAfter = (pieces() ^ from) | to;
        break;
    }
    }

    // The duck must be placed on a square that is empty after the piece move.
    // Note that occAfter still contains the current duck square.
    return !(occAfter & duck);
}


// Makes a move, and saves all information necessary
// to a StateInfo object. The move is assumed to be legal.
// If a pointer to the shared histories is passed, their entries for the
// new position will be prefetched.
void Position::do_move(Move m, StateInfo& newSt, const SharedHistories* history) {

    assert(m.is_ok());
    assert(&newSt != st);

    Key k = st->key ^ Zobrist::side;

    // Copy some fields of the old state to our new StateInfo object except the
    // ones which are going to be recalculated from scratch anyway and then switch
    // our state pointer to point to the new (ready to be updated) state.
    std::memcpy(&newSt, st, offsetof(StateInfo, key));
    newSt.previous = st;
    st             = &newSt;

    Eval::NNUE::DirtyPieces& dp = st->dirty;
    st->accumulator.computed    = false;
    dp.count                    = 1;

    // Increment ply counters. In particular, rule50 will be reset to zero later on
    // in case of a capture or a pawn move.
    ++gamePly;
    ++st->rule50;
    ++st->pliesFromNull;

    Color  us       = sideToMove;
    Color  them     = ~us;
    Square from     = m.from_sq();
    Square to       = m.to_sq();
    Piece  pc       = piece_on(from);
    Piece  captured = m.type_of() == EN_PASSANT ? make_piece(them, PAWN) : piece_on(to);

    assert(color_of(pc) == us);
    assert(captured == NO_PIECE || color_of(captured) == (m.type_of() != CASTLING ? them : us));

    if (m.type_of() == CASTLING)
    {
        assert(pc == make_piece(us, KING));
        assert(captured == make_piece(us, ROOK));

        Square rfrom, rto;
        do_castling<true>(us, from, to, rfrom, rto);

        dp.count    = 2;
        dp.piece[0] = pc;
        dp.from[0]  = from;
        dp.to[0]    = to;
        dp.piece[1] = captured;
        dp.from[1]  = rfrom;
        dp.to[1]    = rto;

        k ^= Zobrist::psq[captured][rfrom] ^ Zobrist::psq[captured][rto];
        st->nonPawnKey[us] ^= Zobrist::psq[captured][rfrom] ^ Zobrist::psq[captured][rto];
        captured = NO_PIECE;
    }
    else if (captured)
    {
        Square capsq = to;

        // If the captured piece is a pawn, update pawn hash key, otherwise
        // update non-pawn material.
        if (type_of(captured) == PAWN)
        {
            if (m.type_of() == EN_PASSANT)
            {
                capsq -= pawn_push(us);

                assert(pc == make_piece(us, PAWN));
                assert(to == st->epSquare);
                assert(relative_rank(us, to) == RANK_6);
                assert(piece_on(to) == NO_PIECE);
                assert(piece_on(capsq) == make_piece(them, PAWN));

                // Update board and piece lists in ep case, normal captures are updated later
                remove_piece(capsq);
            }

            st->pawnKey ^= Zobrist::psq[captured][capsq];
        }
        else
        {
            st->nonPawnMaterial[them] -= PieceValue[captured];
            st->nonPawnKey[them] ^= Zobrist::psq[captured][capsq];

            if (type_of(captured) <= BISHOP)
                st->minorPieceKey ^= Zobrist::psq[captured][capsq];
        }

        dp.piece[1] = captured;
        dp.from[1]  = capsq;
        dp.to[1]    = SQ_NONE;
        dp.count    = 2;

        k ^= Zobrist::psq[captured][capsq];
        st->materialKey ^=
          Zobrist::psq[captured][8 + pieceCount[captured] - (m.type_of() != EN_PASSANT)];

        // Reset rule 50 counter
        st->rule50 = 0;
    }

    // Update hash key
    k ^= Zobrist::psq[pc][from] ^ Zobrist::psq[pc][to];

    if (m.type_of() != CASTLING)
    {
        dp.piece[0] = pc;
        dp.from[0]  = from;
        dp.to[0]    = to;
    }

    // Reset en passant square
    if (st->epSquare != SQ_NONE)
    {
        k ^= Zobrist::enpassant[file_of(st->epSquare)];
        st->epSquare = SQ_NONE;
    }

    // Update castling rights.
    k ^= Zobrist::castling[st->castlingRights];
    st->castlingRights &= ~(castlingRightsMask[from] | castlingRightsMask[to]);
    k ^= Zobrist::castling[st->castlingRights];

    // If the moving piece is a pawn do some special extra work
    if (type_of(pc) == PAWN)
    {
        if (m.type_of() == PROMOTION)
        {
            PieceType pt        = m.promotion_type();
            Piece     promotion = make_piece(us, pt);

            assert(relative_rank(us, to) == RANK_8);
            assert(pt >= KNIGHT && pt <= QUEEN);

            // Update hash keys
            // Zobrist::psq[pc][to] is zero, so we don't need to clear it
            k ^= Zobrist::psq[promotion][to];
            st->materialKey ^= Zobrist::psq[promotion][8 + pieceCount[promotion]]
                             ^ Zobrist::psq[pc][8 + pieceCount[pc] - 1];
            st->nonPawnKey[us] ^= Zobrist::psq[promotion][to];

            if (pt <= BISHOP)
                st->minorPieceKey ^= Zobrist::psq[promotion][to];

            // Update material
            st->nonPawnMaterial[us] += PieceValue[promotion];

            // The pawn is removed, the promoted piece is added
            dp.to[0]           = SQ_NONE;
            dp.piece[dp.count] = promotion;
            dp.from[dp.count]  = SQ_NONE;
            dp.to[dp.count]    = to;
            dp.count++;
        }

        // Update pawn hash key
        st->pawnKey ^= Zobrist::psq[pc][from] ^ Zobrist::psq[pc][to];

        // Reset rule 50 draw counter
        st->rule50 = 0;
    }

    else
    {
        st->nonPawnKey[us] ^= Zobrist::psq[pc][from] ^ Zobrist::psq[pc][to];

        if (type_of(pc) <= BISHOP)
            st->minorPieceKey ^= Zobrist::psq[pc][from] ^ Zobrist::psq[pc][to];
    }

    // Move the piece. The tricky Chess960 castling is handled earlier
    if (m.type_of() != CASTLING)
    {
        const Piece toPc = m.type_of() == PROMOTION ? make_piece(us, m.promotion_type()) : pc;

        if (captured && m.type_of() != EN_PASSANT)
        {
            remove_piece(from);
            swap_piece(to, toPc);
        }
        else if (pc == toPc)
            move_piece(from, to);
        else
        {
            remove_piece(from);
            put_piece(toPc, to);
        }
    }

    // Finally, move the duck
    assert(m.duck_sq() != st->duckSquare);
    assert(!((pieces(WHITE) | pieces(BLACK)) & m.duck_sq()));

    if (st->duckSquare != SQ_NONE)
        k ^= Zobrist::duck[st->duckSquare];
    place_duck(m.duck_sq());
    k ^= Zobrist::duck[m.duck_sq()];

    // Set the en passant square if the moving pawn made a double step, an enemy
    // pawn can capture en passant and the duck does not block the capture. As
    // there are no pins in duck chess, the capture is then always legal.
    if (type_of(pc) == PAWN && (int(to) ^ int(from)) == 16)
    {
        Square epSquare = to - pawn_push(us);

        if ((attacks_bb(PAWN, epSquare, us) & pieces(them, PAWN)) && empty(epSquare))
        {
            st->epSquare = epSquare;
            k ^= Zobrist::enpassant[file_of(epSquare)];
        }
    }

    // Update the key with the final value
    st->key = k;

    if (history)
    {
        prefetch(&history->pawn_correction_entry(*this));
        prefetch(&history->minor_piece_correction_entry(*this));
        prefetch(&history->nonpawn_correction_entry<WHITE>(*this));
        prefetch(&history->nonpawn_correction_entry<BLACK>(*this));
    }

    // Set capture piece
    st->capturedPiece = captured;

    sideToMove = ~sideToMove;

    // Threats are computed lazily
    st->threats[ALL_PIECES] = 0;

    st->piecePlacement = pack_pieces(board);

    // Calculate the repetition info. It is the ply distance from the previous
    // occurrence of the same position, negative in the 3-fold case, or zero
    // if the position was not repeated.
    st->repetition = 0;
    int end        = std::min(st->rule50, st->pliesFromNull);
    if (end >= 4)
    {
        StateInfo* stp = st->previous->previous;
        for (int i = 4; i <= end; i += 2)
        {
            stp = stp->previous->previous;
            // The piecePlacement and duck square, in addition to the Zobrist key,
            // provide accurate repetition detection.
            if (stp->key == st->key && stp->duckSquare == st->duckSquare
                && stp->piecePlacement == st->piecePlacement)
            {
                st->repetition = stp->repetition ? -i : i;
                break;
            }
        }
    }

    assert(pos_is_ok());
}


// Unmakes a move. When it returns, the position should
// be restored to exactly the same state as before the move was made.
void Position::undo_move(Move m) {

    assert(m.is_ok());

    sideToMove = ~sideToMove;

    Color  us   = sideToMove;
    Square from = m.from_sq();
    Square to   = m.to_sq();
    Piece  pc   = piece_on(to);

    // Put the duck back first, as it might occupy a square involved in the move
    place_duck(st->previous->duckSquare);

    assert(empty(from) || m.type_of() == CASTLING);

    if (m.type_of() == PROMOTION)
    {
        assert(relative_rank(us, to) == RANK_8);
        assert(type_of(pc) == m.promotion_type());
        assert(type_of(pc) >= KNIGHT && type_of(pc) <= QUEEN);

        pc = make_piece(us, PAWN);
        swap_piece(to, pc);
    }

    if (m.type_of() == CASTLING)
    {
        Square rfrom, rto;
        do_castling<false>(us, from, to, rfrom, rto);
    }
    else
    {
        move_piece(to, from);  // Put the piece back at the source square

        if (st->capturedPiece)
        {
            Square capsq = to;

            if (m.type_of() == EN_PASSANT)
            {
                capsq -= pawn_push(us);

                assert(type_of(pc) == PAWN);
                assert(to == st->previous->epSquare);
                assert(relative_rank(us, to) == RANK_6);
                assert(piece_on(capsq) == NO_PIECE);
                assert(st->capturedPiece == make_piece(~us, PAWN));
            }

            put_piece(st->capturedPiece, capsq);  // Restore the captured piece
        }
    }

    // Finally point our state pointer back to the previous state
    st = st->previous;
    --gamePly;

    assert(pos_is_ok());
}


// Key of the position without the duck. Positions differing only by the
// duck square (e.g. siblings with the same piece move) share this key.
Key Position::duck_free_key() const {
    return st->duckSquare == SQ_NONE ? st->key : st->key ^ Zobrist::duck[st->duckSquare];
}

// Duck-free key of the position after the given move
Key Position::duck_free_key_after(Move m) const {
    return prefetch_key(m) ^ Zobrist::duck[m.duck_sq()];
}

Key Position::duck_free_key_of(Key prefetchKey, Move m) {
    return prefetchKey ^ Zobrist::duck[m.duck_sq()];
}

Key Position::prefetch_key(Move m) const {
    Square from     = m.from_sq();
    Square to       = m.to_sq();
    Piece  pc       = piece_on(from);
    Piece  captured = piece_on(to);
    Key    k        = st->key ^ Zobrist::side ^ Zobrist::duck[m.duck_sq()];

    if (st->duckSquare != SQ_NONE)
        k ^= Zobrist::duck[st->duckSquare];

    if (m.type_of() == CASTLING)
    {
        // The rook on 'to' is ours. King and rook move to their castling squares.
        const bool   kingSide = to > from;
        const Square kto      = relative_square(sideToMove, kingSide ? SQ_G1 : SQ_C1);
        const Square rto      = relative_square(sideToMove, kingSide ? SQ_F1 : SQ_D1);
        k ^= Zobrist::psq[pc][from] ^ Zobrist::psq[pc][kto] ^ Zobrist::psq[captured][to]
           ^ Zobrist::psq[captured][rto];
        captured = NO_PIECE;
    }
    else
        k ^= Zobrist::psq[captured][to] ^ Zobrist::psq[pc][to] ^ Zobrist::psq[pc][from];

    if (st->epSquare != SQ_NONE)
        k ^= Zobrist::enpassant[file_of(st->epSquare)];

    if (st->castlingRights && (castlingRightsMask[from] | castlingRightsMask[to]))
        k ^= Zobrist::castling[st->castlingRights]
           ^ Zobrist::castling[st->castlingRights
                               & ~(castlingRightsMask[from] | castlingRightsMask[to])];

    if (type_of(pc) == PAWN && (int(to) ^ int(from)) == 16)
    {
        const Square epSquare = to - pawn_push(sideToMove);
        if ((attacks_bb(PAWN, epSquare, sideToMove) & pieces(~sideToMove, PAWN))
            && m.duck_sq() != epSquare)
            k ^= Zobrist::enpassant[file_of(epSquare)];
    }

    if (captured || type_of(pc) == PAWN)
        return k;

    return adjust_key50<true>(k);
}

// Helper used to do/undo a castling move. This is a bit
// tricky in Chess960 where from/to squares can overlap.
template<bool Do>
void Position::do_castling(Color us, Square from, Square& to, Square& rfrom, Square& rto) {

    bool kingSide = to > from;
    rfrom         = to;  // Castling is encoded as "king captures friendly rook"
    rto           = relative_square(us, kingSide ? SQ_F1 : SQ_D1);
    to            = relative_square(us, kingSide ? SQ_G1 : SQ_C1);

    // Remove both pieces first since squares could overlap in Chess960
    remove_piece(Do ? from : to);
    remove_piece(Do ? rfrom : rto);
    put_piece(make_piece(us, KING), Do ? to : from);
    put_piece(make_piece(us, ROOK), Do ? rto : rfrom);
}


// Used to do a "null move": it flips the side to move without executing any
// move on the board. The duck stays where it is.
void Position::do_null_move(StateInfo& newSt) {

    assert(&newSt != st);

    // Remaining fields are recomputed, invalidated or overwritten below.
    std::memcpy(&newSt, st, sizeof(StateInfo));

    newSt.previous = st;
    st             = &newSt;

    // The accumulator (copied above) stays valid, nothing changes
    st->dirty.count = 0;

    if (st->epSquare != SQ_NONE)
    {
        st->key ^= Zobrist::enpassant[file_of(st->epSquare)];
        st->epSquare = SQ_NONE;
    }

    st->key ^= Zobrist::side;

    st->pliesFromNull = 0;

    st->capturedPiece = NO_PIECE;

    sideToMove = ~sideToMove;

    st->threats[ALL_PIECES] = 0;

    st->repetition = 0;

    assert(pos_is_ok());
}


// Must be used to undo a "null move"
void Position::undo_null_move() {

    st         = st->previous;
    sideToMove = ~sideToMove;
}


// Tests if the SEE (Static Exchange Evaluation)
// value of the move is greater or equal to the given threshold. We'll use an
// algorithm similar to alpha-beta pruning with a null window. The duck is
// assumed to stay on the square it is placed on by the move.
bool Position::see_ge(Move m, int threshold) const {

    assert(m.is_ok());

    // Only deal with normal moves, assume others pass a simple SEE
    if (m.type_of() != NORMAL)
        return VALUE_ZERO >= threshold;

    Square from = m.from_sq(), to = m.to_sq();

    assert(piece_on(from) != NO_PIECE);

    int swap = PieceValue[piece_on(to)] - threshold;
    if (swap < 0)
        return false;

    swap = PieceValue[piece_on(from)] - swap;
    if (swap <= 0)
        return true;

    assert(color_of(piece_on(from)) == sideToMove);
    // xoring to is important for the x-ray logic of the capture square
    Bitboard occupied  = ((pieces() ^ duck()) ^ from ^ to) | m.duck_sq();
    Color    stm       = sideToMove;
    Bitboard attackers = attackers_to(to, occupied);
    Bitboard stmAttackers, bb;
    int      res = 1;

    while (true)
    {
        stm = ~stm;
        attackers &= occupied;

        // If stm has no more attackers then give up: stm loses
        if (!(stmAttackers = attackers & pieces(stm)))
            break;

        res ^= 1;

        // Locate and remove the next least valuable attacker, and add to
        // the bitboard 'attackers' any X-ray attackers behind it.
        if ((bb = stmAttackers & pieces(PAWN)))
        {
            if ((swap = PawnValue - swap) < res)
                break;
            occupied ^= least_significant_square_bb(bb);

            attackers |= attacks_bb(BISHOP, to, occupied) & pieces(BISHOP, QUEEN);
        }

        else if ((bb = stmAttackers & pieces(KNIGHT)))
        {
            if ((swap = KnightValue - swap) < res)
                break;
            occupied ^= least_significant_square_bb(bb);
        }

        else if ((bb = stmAttackers & pieces(BISHOP)))
        {
            if ((swap = BishopValue - swap) < res)
                break;
            occupied ^= least_significant_square_bb(bb);

            attackers |= attacks_bb(BISHOP, to, occupied) & pieces(BISHOP, QUEEN);
        }

        else if ((bb = stmAttackers & pieces(ROOK)))
        {
            if ((swap = RookValue - swap) < res)
                break;
            occupied ^= least_significant_square_bb(bb);

            attackers |= attacks_bb(ROOK, to, occupied) & pieces(ROOK, QUEEN);
        }

        else if ((bb = stmAttackers & pieces(QUEEN)))
        {
            swap = QueenValue - swap;
            //  implies that the previous recapture was done by a higher rated piece than a Queen (King is excluded)
            assert(swap >= res);
            occupied ^= least_significant_square_bb(bb);

            const auto [bishopAttacks, rookAttacks] = both_attacks_bb(to, occupied);
            attackers |=
              (bishopAttacks & pieces(BISHOP, QUEEN)) | (rookAttacks & pieces(ROOK, QUEEN));
        }

        else  // KING
              // If we "capture" with the king but the opponent still has attackers,
              // reverse the result.
            return (attackers & ~pieces(stm)) ? res ^ 1 : res;
    }

    return bool(res);
}

// Tests whether the position is drawn by 50-move rule
// or by repetition. It does not detect stalemates.
bool Position::is_draw(int ply) const {

    if (st->rule50 > 99)
        return true;

    return is_repetition(ply);
}

// Return a draw score if a position repeats once earlier but strictly
// after the root, or repeats twice before or at the root.
bool Position::is_repetition(int ply) const { return st->repetition && st->repetition < ply; }

// Tests whether there has been at least one repetition
// of positions since the last capture or pawn move.
bool Position::has_repeated() const {

    StateInfo* stc = st;
    int        end = std::min(st->rule50, st->pliesFromNull);
    while (end-- >= 4)
    {
        if (stc->repetition)
            return true;

        stc = stc->previous;
    }
    return false;
}


// Flips position with the white and black sides reversed. This
// is only useful for debugging e.g. for finding evaluation symmetry bugs.
std::optional<PositionSetError> Position::flip() {

    string            f, token;
    std::stringstream ss(fen());

    for (Rank r = RANK_8;; --r)  // Piece placement
    {
        std::getline(ss, token, r > RANK_1 ? '/' : ' ');
        f.insert(0, token + (f.empty() ? " " : "/"));

        if (r == RANK_1)
            break;
    }

    ss >> token;                        // Active color
    f += (token == "w" ? "B " : "W ");  // Will be lowercased later

    ss >> token;  // Castling availability
    f += token + " ";

    std::transform(f.begin(), f.end(), f.begin(),
                   [](unsigned char c) { return char(islower(c) ? toupper(c) : tolower(c)); });

    ss >> token;  // En passant square
    f += (token == "-" ? token : token.replace(1, 1, token[1] == '3' ? "6" : "3"));

    std::getline(ss, token);  // Half and full moves
    f += token;

    return set(f, is_chess960(), st);
}


bool Position::material_key_is_ok() const { return compute_material_key() == st->materialKey; }


// Performs some consistency checks for the position object
// and raise an assert if something wrong is detected.
// This is meant to be helpful when debugging.
bool Position::pos_is_ok() const {

    if ((sideToMove != WHITE && sideToMove != BLACK)
        || (ep_square() != SQ_NONE && relative_rank(sideToMove, ep_square()) != RANK_6))
        assert(0 && "pos_is_ok: Default");

    // A side may have lost its king (game over)
    if (count<KING>(WHITE) > 1 || count<KING>(BLACK) > 1 || !pieces(KING))
        assert(0 && "pos_is_ok: Kings");

    if ((pieces(PAWN) & (Rank1BB | Rank8BB)) || count<PAWN>(WHITE) > 8 || count<PAWN>(BLACK) > 8)
        assert(0 && "pos_is_ok: Pawns");

    if (duck_square() != SQ_NONE
        && ((pieces(WHITE) | pieces(BLACK)) & duck_square() || !(pieces() & duck_square())))
        assert(0 && "pos_is_ok: Duck");

    if (ep_square() != SQ_NONE)
    {
        Bitboard captured = (ep_square() + pawn_push(~sideToMove)) & pieces(~sideToMove, PAWN);
        Bitboard pawns    = attacks_bb(PAWN, ep_square(), ~sideToMove) & pieces(sideToMove, PAWN);

        if (!captured || !pawns || !empty(ep_square()))
            assert(0 && "pos_is_ok: En passant square");
    }

    if ((pieces(WHITE) & pieces(BLACK)) || (pieces(WHITE) | pieces(BLACK) | duck()) != pieces()
        || popcount(pieces(WHITE)) > 16 || popcount(pieces(BLACK)) > 16)
        assert(0 && "pos_is_ok: Bitboards");

    for (PieceType p1 = PAWN; p1 <= KING; ++p1)
        for (PieceType p2 = PieceType(p1 + 1); p2 <= KING; ++p2)
            if (pieces(p1) & pieces(p2))
                assert(0 && "pos_is_ok: Bitboards");

    for (Piece pc : Pieces)
        if (pieceCount[pc] != popcount(pieces(color_of(pc), type_of(pc)))
            || pieceCount[pc] != std::count(board.begin(), board.end(), pc))
            assert(0 && "pos_is_ok: Pieces");

    for (Color c : {WHITE, BLACK})
        for (CastlingRights cr : {c & KING_SIDE, c & QUEEN_SIDE})
        {
            if (!can_castle(cr))
                continue;

            if (piece_on(castling_rook_square(cr)) != make_piece(c, ROOK)
                || castlingRightsMask[castlingRookSquare[cr]] != cr
                || (castlingRightsMask[square<KING>(c)] & cr) != cr)
                assert(0 && "pos_is_ok: Castling");
        }

    assert(material_key_is_ok() && "pos_is_ok: materialKey");

    return true;
}

}  // namespace Stockfish
