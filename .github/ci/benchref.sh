#!/bin/bash
# Print "benchref=N" for the most recent "Bench: N" line in the last 100 commit
# messages (the format is the same as in Stockfish development). The output is
# meant to be appended to $GITHUB_ENV. Prints nothing if no reference is found,
# in which case tests/signature.sh only reports the signature.

for hash in $(git rev-list -100 HEAD); do
  benchref=$(git show -s --format=%B "$hash" | grep -E -x '[[:space:]]*[Bb]ench[ :]+[1-9][0-9]{5,7}[[:space:]]*' | tail -n 1 | sed 's/[^0-9]//g')
  if [ -n "$benchref" ]; then
    echo "Reference bench $benchref from commit $hash" >&2
    echo "benchref=$benchref"
    exit 0
  fi
done

echo "No bench reference found in the commit history" >&2
