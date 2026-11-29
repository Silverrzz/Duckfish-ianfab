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

#ifndef SEARCHPARAMS_H_INCLUDED
#define SEARCHPARAMS_H_INCLUDED

// Search, move ordering and time management parameters

namespace Stockfish::SearchParams {

// Late move reductions
constexpr int LmrTable           = 2872;
constexpr int LmrNotImproving    = 197;
constexpr int LmrBase            = 948;
constexpr int LmrPvNode          = 512;
constexpr int LmrTtPv            = 929;
constexpr int LmrTtPvDec         = 3023;
constexpr int LmrTtPvDecPv       = 1004;
constexpr int LmrTtPvDecAlpha    = 885;
constexpr int LmrTtPvDecDepth    = 816;
constexpr int LmrTtPvDecCut      = 940;
constexpr int LmrOffset          = 697;
constexpr int LmrCorrDiv         = 26310;
constexpr int LmrCutNode         = 4026;
constexpr int LmrCutNoTtMove     = 933;
constexpr int LmrTtCapture       = 1079;
constexpr int LmrCutoffCnt       = 264;
constexpr int LmrCutoffCnt2      = 1095;
constexpr int LmrCutoffAllNode   = 1138;
constexpr int LmrTtMove          = 2179;
constexpr int LmrStatScoreDiv    = 439;
constexpr int LmrStatMain        = 2252;
constexpr int LmrStatCont0       = 1126;
constexpr int LmrStatCont1       = 1093;
constexpr int LmrStatCapture     = 873;
constexpr int LmrAllNode         = 276;
constexpr int LmrDeeperMargin    = 53;
constexpr int LmrShallowerMargin = 8;
constexpr int LmrNoTtMoveFull    = 1127;
constexpr int LmrFullDepthR1     = 5234;
constexpr int LmrFullDepthR2     = 5487;
constexpr int LmrHistDiv         = 3000;

// Pruning
constexpr int RazorMargin        = 358;
constexpr int RfpMargin          = 110;
constexpr int RfpImproving       = 32;
constexpr int NmpMargin          = 403;
constexpr int NmpDepth           = 12;
constexpr int NmpImproving       = 47;
constexpr int NmpPriorFailHigh   = 50;
constexpr int NmpBaseR           = 7;
constexpr int NmpEvalDiv         = 259;
constexpr int ProbCutMargin      = 222;
constexpr int ProbCutImproving   = 64;
constexpr int SmallProbCutMargin = 425;
constexpr int LmpBase            = 12;
constexpr int LmpDepth           = 4096;
constexpr int DcBase             = 1536;
constexpr int DcDepth            = 512;
constexpr int DcImproving        = 1024;
constexpr int DcCapture          = 4096;
constexpr int DcHist             = 256;

// Refutation pruning also at PV nodes from this duck square of a piece move on (0 = off)
constexpr int RefutPv = 2;

// Futility and SEE pruning of captures and quiet moves
constexpr int CaptFutBase   = 241;
constexpr int CaptFutDepth  = 247;
constexpr int CaptFutHist   = 134;
constexpr int CaptSeeDepth  = 177;
constexpr int CaptSeeHist   = 34;
constexpr int ContHistPrune = 4136;
constexpr int LmrMainHist   = 69;
constexpr int QuietFutBase  = 158;
constexpr int QuietFutDepth = 133;
constexpr int QuietFutAlpha = 93;
constexpr int QuietSee      = 23;
constexpr int HindsightEval = 174;
constexpr int OwMargin      = 17;

// Singular extensions
constexpr int SeBetaMargin      = 59;
constexpr int SeBetaTtPv        = 66;
constexpr int SeDoubleBase      = -2;
constexpr int SeDoublePv        = 204;
constexpr int SeDoubleNoCapture = 152;
constexpr int SeTripleBase      = 70;
constexpr int SeTriplePv        = 279;
constexpr int SeTripleNoCapture = 188;
constexpr int SeTripleTtPv      = 81;

// Aspiration windows and optimism
constexpr int AspDelta          = 15;
constexpr int AspMssDiv         = 10193;
constexpr int AspGrowth         = 47;
constexpr int OptimismScoreMult = 456;
constexpr int OptimismScoreDiv  = 85;

// Correction history
constexpr int CorrPawnWeight    = 13806;
constexpr int CorrMinorWeight   = 9512;
constexpr int CorrNonPawnWeight = 11615;
constexpr int CorrContWeight    = 7885;
constexpr int CorrCont6Weight   = 6307;
constexpr int CorrBonus         = 1061;

// Quiescence search
constexpr int QsFutBase  = 294;
constexpr int QsSee      = 74;
constexpr int QsStandPat = 430;

// Constant added to the output of a standalone network
constexpr int EvalBias = -29;

// History updates
constexpr int HistBonusMult    = 133;
constexpr int HistBonusOffset  = 81;
constexpr int HistBonusMax     = 1487;
constexpr int HistBonusTtMove  = 364;
constexpr int HistMalusMult    = 968;
constexpr int HistMalusOffset  = 235;
constexpr int HistMalusMax     = 2244;
constexpr int HistQuietBonus   = 899;
constexpr int HistQuietMalus   = 1159;
constexpr int HistMalusDecay   = 921;
constexpr int HistCaptureBonus = 1427;
constexpr int HistCaptureMalus = 1489;
constexpr int HistEarlyMalus   = 713;
constexpr int HistDuckBonus    = 1024;
constexpr int HistDuckMalus    = 1024;
constexpr int HistDuckSqBonus  = 512;
constexpr int HistDuckSqMalus  = 512;
constexpr int MpDuckSqHist     = 1024;
constexpr int HistTtCutBonus   = 131;
constexpr int HistTtCutMalus   = 2210;
constexpr int HistEvalDiff     = 11;

// Move picker
constexpr int MpGoodQuiet         = -14000;
constexpr int MpDuckRestPenalty   = 16000;
constexpr int MpNeutralPenalty    = 2000;
constexpr int NeutralMaxDepth     = 8;
constexpr int MpCaptureSeeDiv     = 18;
constexpr int MpCapturePieceValue = 7;
constexpr int MpThreat            = 20;
constexpr int MpCheckBonus        = 16384;
constexpr int MpCheckSee          = 75;
constexpr int DuckKillerBonus     = 4000;
constexpr int DuckPrevBonus       = 2000;

// Time management (see timeman.cpp and iterative_deepening())
constexpr int TmOptScale = 500;
constexpr int TmMaxScale = 1000;
constexpr int TmMaxFrac  = 8097;
constexpr int TmMtg      = 50;
constexpr int TmFeBase   = 1148;
constexpr int TmFeK1     = 230;
constexpr int TmFeK2     = 110;
constexpr int TmFeMin    = 576;
constexpr int TmFeMax    = 1728;
constexpr int TmRedLo    = 496;
constexpr int TmRedHi    = 1879;
constexpr int TmRedNum   = 1468;
constexpr int TmInstBase = 1077;
constexpr int TmInstCoef = 2229;
constexpr int TmIncDepth = 50;

}  // namespace Stockfish::SearchParams

#endif  // #ifndef SEARCHPARAMS_H_INCLUDED
