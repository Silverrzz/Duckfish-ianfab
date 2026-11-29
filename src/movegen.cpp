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


#include "movegen.h"

#include <cassert>
#include <initializer_list>

#include "attacks.h"
#include "bitboard.h"
#include "position.h"

namespace Stockfish {

namespace {

template<Direction offset>
inline Move* splat_pawn_moves(Move* moveList, Bitboard to_bb) {
    while (to_bb)
    {
        Square to   = pop_lsb(to_bb);
        *moveList++ = Move(to - offset, to);
    }
    return moveList;
}

inline Move* splat_moves(Move* moveList, Square from, Bitboard to_bb) {
    while (to_bb)
        *moveList++ = Move(from, pop_lsb(to_bb));
    return moveList;
}

template<GenType Type, Direction D, bool Enemy>
Move* make_promotions(Move* moveList, [[maybe_unused]] Square to) {

    constexpr bool          all  = Type == ALL;
    [[maybe_unused]] Square from = to - D;

    if constexpr (Type == CAPTURES || all)
        *moveList++ = Move::make<PROMOTION>(from, to, QUEEN);

    if constexpr ((Type == CAPTURES && Enemy) || (Type == QUIETS && !Enemy) || all)
    {
        *moveList++ = Move::make<PROMOTION>(from, to, ROOK);
        *moveList++ = Move::make<PROMOTION>(from, to, BISHOP);
        *moveList++ = Move::make<PROMOTION>(from, to, KNIGHT);
    }

    return moveList;
}


template<Color Us, GenType Type>
Move* generate_pawn_moves(const Position& pos, Move* moveList) {

    static_assert(Type != ALL, "Unsupported type in generate_pawn_moves()");

    constexpr Bitboard  TRank7BB = (Us == WHITE ? Rank7BB : Rank2BB);
    constexpr Bitboard  TRank3BB = (Us == WHITE ? Rank3BB : Rank6BB);
    constexpr Direction Up       = pawn_push(Us);
    constexpr Direction UpRight  = (Us == WHITE ? NORTH_EAST : SOUTH_WEST);
    constexpr Direction UpLeft   = (Us == WHITE ? NORTH_WEST : SOUTH_EAST);

    // pieces() includes the duck, so pawns can neither push to nor through it
    const Bitboard emptySquares = ~pos.pieces();
    const Bitboard enemies      = pos.pieces(~Us);

    const Bitboard pawnsOn7    = pos.pieces(Us, PAWN) & TRank7BB;
    const Bitboard pawnsNotOn7 = pos.pieces(Us, PAWN) & ~TRank7BB;

    // Single and double pawn pushes, no promotions
    if constexpr (Type == QUIETS)
    {
        Bitboard b1 = shift(pawnsNotOn7, Up) & emptySquares;
        Bitboard b2 = shift(b1 & TRank3BB, Up) & emptySquares;

        moveList = splat_pawn_moves<Up>(moveList, b1);
        moveList = splat_pawn_moves<Up + Up>(moveList, b2);
    }

    // Promotions and underpromotions
    if (pawnsOn7)
    {
        Bitboard b1 = shift(pawnsOn7, UpRight) & enemies;
        Bitboard b2 = shift(pawnsOn7, UpLeft) & enemies;
        Bitboard b3 = shift(pawnsOn7, Up) & emptySquares;

        while (b1)
            moveList = make_promotions<Type, UpRight, true>(moveList, pop_lsb(b1));

        while (b2)
            moveList = make_promotions<Type, UpLeft, true>(moveList, pop_lsb(b2));

        while (b3)
            moveList = make_promotions<Type, Up, false>(moveList, pop_lsb(b3));
    }

    // Standard and en passant captures
    if constexpr (Type == CAPTURES)
    {
        Bitboard b1 = shift(pawnsNotOn7, UpRight) & enemies;
        Bitboard b2 = shift(pawnsNotOn7, UpLeft) & enemies;

        moveList = splat_pawn_moves<UpRight>(moveList, b1);
        moveList = splat_pawn_moves<UpLeft>(moveList, b2);

        const Square epSq = pos.ep_square();

        if (epSq != SQ_NONE)
        {
            assert(rank_of(epSq) == relative_rank(Us, RANK_6));
            assert(pos.empty(epSq));

            b1 = pawnsNotOn7 & Attacks::attacks_bb(PAWN, epSq, ~Us);
            assert(b1);

            while (b1)
                *moveList++ = Move::make<EN_PASSANT>(pop_lsb(b1), epSq);
        }
    }

    return moveList;
}


template<PieceType Pt>
Move* generate_moves(const Position& pos, Move* moveList, Bitboard target, Color us) {

    static_assert(Pt != PAWN, "Unsupported piece type in generate_moves()");

    Bitboard bb = pos.pieces(us, Pt);
    while (bb)
    {
        Square   from = pop_lsb(bb);
        Bitboard b    = Attacks::attacks_bb(Pt, from, pos.pieces()) & target;

        moveList = splat_moves(moveList, from, b);
    }

    return moveList;
}

}  // namespace


// <CAPTURES>     Generates all captures (including king captures) plus queen promotions
// <QUIETS>       Generates all non-captures and underpromotions
// <ALL>          Generates all moves
//
// In duck chess every pseudo-legal move is legal: there is no check, so kings
// may move to attacked squares, castle out of and through attacked squares,
// and pinned pieces may move. The duck blocks all pieces and cannot be captured.
// If one of the kings has been captured the game is over and no moves are generated.
//
// Returns a pointer to the end of the move list.
template<GenType Type>
Move* generate_piece_moves(const Position& pos, Move* moveList) {

    const Color us = pos.side_to_move();

    if (!pos.has_king(us) || !pos.has_king(~us))
        return moveList;

    if constexpr (Type == ALL)
        return generate_piece_moves<QUIETS>(pos, generate_piece_moves<CAPTURES>(pos, moveList));
    else
    {
        // The duck is part of pieces() and thus never a valid target
        const Bitboard target = Type == CAPTURES ? pos.pieces(~us) : ~pos.pieces();

        moveList = us == WHITE ? generate_pawn_moves<WHITE, Type>(pos, moveList)
                               : generate_pawn_moves<BLACK, Type>(pos, moveList);
        moveList = generate_moves<KNIGHT>(pos, moveList, target, us);
        moveList = generate_moves<BISHOP>(pos, moveList, target, us);
        moveList = generate_moves<ROOK>(pos, moveList, target, us);
        moveList = generate_moves<QUEEN>(pos, moveList, target, us);
        moveList = generate_moves<KING>(pos, moveList, target, us);

        if (Type == QUIETS && pos.can_castle(us & ANY_CASTLING))
        {
            const Square ksq = pos.square<KING>(us);

            for (CastlingRights cr : {us & KING_SIDE, us & QUEEN_SIDE})
                if (pos.can_castle(cr) && !pos.castling_impeded(cr))
                    *moveList++ = Move::make<CASTLING>(ksq, pos.castling_rook_square(cr));
        }

        return moveList;
    }
}


Bitboard duck_squares(const Position& pos, Move m) {

    const Color  us   = pos.side_to_move();
    const Square from = m.from_sq();
    const Square to   = m.to_sq();

    // pieces() includes the current duck square, so the duck cannot stay
    Bitboard occupied = pos.pieces() ^ from;

    switch (m.type_of())
    {
    case CASTLING :
        occupied ^= to;  // The rook leaves its square
        occupied |= relative_square(us, to > from ? SQ_G1 : SQ_C1);
        occupied |= relative_square(us, to > from ? SQ_F1 : SQ_D1);
        break;

    case EN_PASSANT :
        occupied ^= to - pawn_push(us);  // The captured pawn leaves the board
        occupied |= to;
        break;

    default :
        occupied |= to;
        break;
    }

    return ~occupied;
}


// Squares from which a normal move or promotion may need the full check of
// king_safe_ducks(): the king square and the squares between the king and an
// aligned enemy slider (on an empty board). For any other such move all duck
// squares are safe if the king is not attacked (with the duck removed) before
// the move: the move cannot uncover an attack, it can only block or capture.
// Returns all squares if the king is attacked or missing.
Bitboard king_safe_slow_from(const Position& pos) {

    const Color us = pos.side_to_move();
    if (!pos.pieces(us, KING) || pos.king_attackers())
        return ~Bitboard(0);

    const Square ksq     = pos.square<KING>(us);
    const Color  them    = ~us;
    Bitboard     sliders = (Attacks::attacks_bb(BISHOP, ksq) & pos.pieces(them, BISHOP, QUEEN))
                     | (Attacks::attacks_bb(ROOK, ksq) & pos.pieces(them, ROOK, QUEEN));
    Bitboard slow = square_bb(ksq);
    while (sliders)
        slow |= Attacks::between_bb(ksq, pop_lsb(sliders));
    return slow;
}

Bitboard king_safe_ducks(const Position& pos, Move m) {

    const Color  us      = pos.side_to_move();
    const Color  them    = ~us;
    const Square from    = m.from_sq();
    const Square to      = m.to_sq();
    Square       ksq     = pos.square<KING>(us);
    Bitboard     enemies = pos.pieces(them);

    // Occupancy after the piece move, without the duck (which has to move)
    Bitboard occupied = pos.pieces() ^ pos.duck() ^ from;

    switch (m.type_of())
    {
    case CASTLING :
        ksq = relative_square(us, to > from ? SQ_G1 : SQ_C1);
        occupied ^= to;
        occupied |= ksq | relative_square(us, to > from ? SQ_F1 : SQ_D1);
        break;

    case EN_PASSANT :
        occupied ^= to - pawn_push(us);
        occupied |= to;
        enemies ^= to - pawn_push(us);
        break;

    default :
        if (pos.piece_on(to) == make_piece(them, KING))
            return ~Bitboard(0);  // The game is won
        occupied |= to;
        enemies &= ~square_bb(to);
        if (from == ksq)
            ksq = to;
        break;
    }

    // The duck cannot block attacks by pawns, knights and the king
    if ((Attacks::attacks_bb(PAWN, ksq, us) & pos.pieces(them, PAWN) & enemies)
        | (Attacks::attacks_bb(KNIGHT, ksq) & pos.pieces(them, KNIGHT) & enemies)
        | (Attacks::attacks_bb(KING, ksq) & pos.pieces(them, KING)))
        return 0;

    const auto [bishopAtt, rookAtt] = Attacks::both_attacks_bb(ksq, occupied);
    const Bitboard sliders =
      ((bishopAtt & pos.pieces(them, BISHOP, QUEEN)) | (rookAtt & pos.pieces(them, ROOK, QUEEN)))
      & enemies;

    if (!sliders)
        return ~Bitboard(0);

    // The duck can block exactly one slider
    if (more_than_one(sliders))
        return 0;

    return Attacks::between_bb(ksq, lsb(sliders)) & ~sliders;
}


namespace {

// Computes for color c: 'reach', the squares where the duck takes away a move
// of c, and 'dominated', the squares B for which another square of 'ducks'
// takes away all moves of c to and through B: B is reached only along one
// slider ray, or only by a double pawn push, and a square of 'ducks' lies in
// between. Conservative: other cases (e.g. B reached by several sliders on the
// same line) are not detected.
void side_dominance(const Position& pos,
                    Color           c,
                    const Bitboard* P,
                    Bitboard        occ,
                    Bitboard        ducks,
                    int             castling,
                    Bitboard&       reach,
                    Bitboard&       dominated) {


    Bitboard hard = 0;
    for (Bitboard b = P[KNIGHT]; b;)
        hard |= Attacks::attacks_bb(KNIGHT, pop_lsb(b));
    if (P[KING])
        hard |= Attacks::attacks_bb(KING, lsb(P[KING]));

    const Bitboard push1 = pawn_single_push_bb(c, P[PAWN]) & ~occ;
    const Bitboard push2 = pawn_single_push_bb(c, push1 & rank_bb(relative_rank(c, RANK_3))) & ~occ;
    hard |= push1;

    Bitboard seen = 0, multi = 0, first = 0;
    for (Bitboard b = P[BISHOP] | P[QUEEN] | P[ROOK]; b;)
    {
        const Square   sq      = pop_lsb(b);
        const bool     diag    = (P[BISHOP] | P[QUEEN]) & sq;
        const bool     ortho   = (P[ROOK] | P[QUEEN]) & sq;
        const Bitboard blocked = occ | ducks;
        Bitboard       att = 0, fst = 0;
        if (diag)
        {
            att |= Attacks::attacks_bb(BISHOP, sq, occ);
            fst |= Attacks::attacks_bb(BISHOP, sq, blocked);
        }
        if (ortho)
        {
            att |= Attacks::attacks_bb(ROOK, sq, occ);
            fst |= Attacks::attacks_bb(ROOK, sq, blocked);
        }
        multi |= seen & att;
        seen |= att;
        first |= fst;
    }

    // Double pushes: dominated by the square in between if nothing else reaches them
    const Bitboard push2Dom = push2 & pawn_single_push_bb(c, ducks);

    Bitboard castle = 0;
    for (CastlingRights cr : {c & KING_SIDE, c & QUEEN_SIDE})
        if ((castling & cr) && !(pos.castling_path(cr) & occ))
            castle |= pos.castling_path(cr);

    hard |= multi | castle | (push2 & seen) | (push2 & ~push2Dom);
    reach     = hard | seen | push2 | castle;
    dominated = ((seen & ~first) | push2Dom) & ~hard & ducks;
}

}  // namespace


Bitboard undominated_ducks(const Position& pos, Move m, Bitboard ducks, Bitboard& neutral) {

    const Color     us   = pos.side_to_move();
    const Color     them = ~us;
    const Square    from = m.from_sq();
    const Square    to   = m.to_sq();
    const PieceType pt   = type_of(pos.moved_piece(m));

    neutral = 0;

    Bitboard P[COLOR_NB][PIECE_TYPE_NB];
    for (Color c : {WHITE, BLACK})
        for (PieceType t = PAWN; t <= KING; ++t)
            P[c][t] = pos.pieces(c, t);

    Bitboard occ   = pos.pieces() ^ pos.duck() ^ from;
    Bitboard epMid = 0;

    switch (m.type_of())
    {
    case CASTLING : {
        const Square kto = relative_square(us, to > from ? SQ_G1 : SQ_C1);
        const Square rto = relative_square(us, to > from ? SQ_F1 : SQ_D1);
        P[us][KING]      = square_bb(kto);
        P[us][ROOK]      = (P[us][ROOK] ^ to) | rto;
        occ              = (occ ^ to) | kto | rto;
        break;
    }
    case EN_PASSANT : {
        const Square cap = to - pawn_push(us);
        P[them][PAWN] ^= cap;
        P[us][PAWN] ^= from | to;
        occ = (occ ^ cap) | to;
        break;
    }
    default : {
        const Piece captured = pos.piece_on(to);
        if (captured != NO_PIECE)
        {
            if (type_of(captured) == KING)
                return ducks;  // The game is won
            P[them][type_of(captured)] ^= to;
        }
        P[us][pt] ^= from;
        P[us][m.type_of() == PROMOTION ? m.promotion_type() : pt] |= to;
        occ |= to;

        if (pt == PAWN && (int(to) ^ int(from)) == 16)
        {
            const Square mid = Square((int(to) + int(from)) / 2);
            if (Attacks::attacks_bb(PAWN, mid, us) & P[them][PAWN])
                epMid = square_bb(mid);
        }
        break;
    }
    }

    const int castling = pos.castling_rights_after(from, to);

    Bitboard reachThem, domThem;
    side_dominance(pos, them, P[them], occ, ducks, castling, reachThem, domThem);

    reachThem |= epMid;
    domThem &= ~epMid;

    // Squares which take away no move of the opponent are dominated by every
    // square which does
    neutral = ducks & ~reachThem;

    // The opponent cannot put their duck where ours is. So squares next to our
    // king, where their duck could take away an escape square of our king, are
    // never treated as dominated.
    const Bitboard kingZone = Attacks::attacks_bb(KING, lsb(P[us][KING]));
    neutral &= ~kingZone;

    const Bitboard result = ducks & ~(domThem & ~kingZone) & ~neutral;
    if (result)
        neutral = 0;
    return result;
}

Bitboard neutral_ducks(const Position& pos) {

    const Color    us    = pos.side_to_move();
    const Color    them  = ~us;
    const Bitboard own   = pos.pieces(them);
    const Bitboard pawns = pos.pieces(them, PAWN);

    Bitboard reach = Attacks::attacks_bb(KING, pos.square<KING>(them));
    for (Bitboard b = pos.pieces(them, KNIGHT); b;)
        reach |= Attacks::attacks_bb(KNIGHT, pop_lsb(b));
    for (Bitboard b = pos.pieces(them, BISHOP, QUEEN); b;)
        reach |= Attacks::attacks_bb(BISHOP, pop_lsb(b), own);
    for (Bitboard b = pos.pieces(them, ROOK, QUEEN); b;)
        reach |= Attacks::attacks_bb(ROOK, pop_lsb(b), own);

    const Bitboard push1 = pawn_single_push_bb(them, pawns) & ~own;
    reach |=
      push1 | (pawn_single_push_bb(them, push1 & rank_bb(relative_rank(them, RANK_3))) & ~own);
    reach |= them == WHITE ? pawn_attacks_bb<WHITE>(pawns) : pawn_attacks_bb<BLACK>(pawns);

    for (CastlingRights cr : {them & KING_SIDE, them & QUEEN_SIDE})
        if (pos.can_castle(cr))
            reach |= pos.castling_path(cr);

    return ~(reach | pos.pieces() | Attacks::attacks_bb(KING, pos.square<KING>(us)));
}

Bitboard king_threats(const Position& pos) {
    const Color us = pos.side_to_move();
    return pos.attackers_to(pos.square<KING>(us), pos.pieces() ^ pos.duck()) & pos.pieces(~us);
}

bool hard_threat(const Position& pos, Bitboard threats) {
    return more_than_one(threats) || (threats & pos.pieces(PAWN, KNIGHT, KING));
}


template<GenType Type>
Move* generate(const Position& pos, Move* moveList) {

    Move  pieceMoves[MAX_PIECE_MOVES];
    Move* last = generate_piece_moves<Type>(pos, pieceMoves);

    for (Move* it = pieceMoves; it != last; ++it)
    {
        Bitboard ducks = duck_squares(pos, *it);
        while (ducks)
            *moveList++ = it->with_duck(pop_lsb(ducks));
    }

    return moveList;
}

// Explicit template instantiations
template Move* generate_piece_moves<CAPTURES>(const Position&, Move*);
template Move* generate_piece_moves<QUIETS>(const Position&, Move*);
template Move* generate_piece_moves<ALL>(const Position&, Move*);
template Move* generate<CAPTURES>(const Position&, Move*);
template Move* generate<QUIETS>(const Position&, Move*);
template Move* generate<ALL>(const Position&, Move*);

}  // namespace Stockfish
