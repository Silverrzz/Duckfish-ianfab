#!/bin/bash
# verify duck chess perft numbers. All numbers have been cross-checked against
# Fairy-Stockfish (setoption name UCI_Variant value duck).

TESTS_FAILED=0

error()
{
  echo "perft testing failed on line $1"
  exit 1
}
trap 'error ${LINENO}' ERR

echo "perft testing started"

EXPECT_SCRIPT=$(mktemp)

cat << 'EOF' > $EXPECT_SCRIPT
#!/usr/bin/expect -f
set timeout 120
lassign [lrange $argv 0 4] pos depth result chess960 logfile
log_file -noappend $logfile
spawn ./duckfish
if {$chess960 == "true"} {
  send "setoption name UCI_Chess960 value true\n"
}
send "position $pos\ngo perft $depth\n"
expect {
  "Nodes searched: $result" {}
  timeout {puts "TIMEOUT: Expected $result nodes"; exit 1}
  eof {puts "EOF: Duckfish crashed"; exit 2}
}
send "quit\n"
expect eof
EOF

chmod +x $EXPECT_SCRIPT

run_test() {
  local pos="$1"
  local depth="$2"
  local expected="$3"
  local chess960="$4"
  local tmp_file=$(mktemp)

  echo -n "Testing depth $depth: ${pos:0:40}... "

  if $EXPECT_SCRIPT "$pos" "$depth" "$expected" "$chess960" "$tmp_file" > /dev/null 2>&1; then
    echo "OK"
    rm -f "$tmp_file"
  else
    local exit_code=$?
    echo "FAILED (exit code: $exit_code)"
    echo "===== Output for failed test ====="
    cat "$tmp_file"
    echo "=================================="
    rm -f "$tmp_file"
    TESTS_FAILED=1
  fi
}

# duck chess positions (duck = '*' in FEN, moves like e2e4,e4d5)

run_test "startpos" 3 249921262 "false"
run_test "fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1" 3 2888667469 "false"
run_test "fen 8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1" 3 691648936 "false"
run_test "fen r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1" 3 2307111064 "false"
run_test "fen rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8" 3 2960466187 "false"
# duck on the board, en passant square
run_test "fen 4*rk1/Q6p/2P5/3Ppnp1/1q3pP1/2NP1P2/Pb1B3P/4KB1R b K g3 0 26" 3 3719051332 "false"
# duck on the origin square of the double-pushed pawn, en passant still possible
run_test "fen rnbqkbnr/ppppp*pp/8/4Pp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3" 3 501280848 "false"
# duck blocking castling
run_test "fen r3k2r/8/8/8/3*4/8/8/R3K2R w KQkq - 0 1" 3 2703143482 "false"
# king captures
run_test "fen 4k3/8/8/8/8/8/8/4R1K1 w - - 0 1" 3 295802582 "false"
run_test "fen 7k/7P/6P*/8/8/8/8/K7 b - - 0 1" 2 83310 "false"
run_test "fen 4k3/2P5/8/8/8/8/5p2/4K3 w - - 0 1" 3 195341113 "false"
# stalemate (no moves, a win for the stalemated side)
run_test "fen krb5/pp1p4/*p1p4/1P1P4/8/8/8/7K b - - 0 1" 1 0 "false"

# chess960 positions

run_test "fen bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR w HFhf - 0 1" 3 252893256 "true"
run_test "fen 1rqbkrbn/1ppppp1p/1n6/p1N3p1/8/2P4P/PP1PPPP1/1RQBKRBN w FBfb - 0 9" 3 420648305 "true"


rm -f $EXPECT_SCRIPT
echo "perft testing completed"

if [ $TESTS_FAILED -ne 0 ]; then
  echo "Some tests failed"
  exit 1
fi
