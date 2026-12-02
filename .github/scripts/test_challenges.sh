#!/usr/bin/env bash
# Runs every challenge (Fundamentals and Applications) the way a learner would and checks that
#   - solution.py runs and is accepted by the challenge's own checker ("Well done"),
#   - the untouched challenge.py stops with the friendly "Not yet" message, not a traceback.
# Usage (from the repo root, inside the workshop environment):
#   bash .github/scripts/test_challenges.sh
set -uo pipefail
cd "$(dirname "$0")/../.."

failures=0
count=0
while IFS= read -r challenge; do
    dir=$(dirname "$challenge")
    count=$((count + 1))
    echo "=== $dir"

    output=$(cd "$dir" && python solution.py 2>&1)
    status=$?
    if [ $status -ne 0 ] || ! grep -q "Well done" <<<"$output"; then
        echo "FAIL: solution.py was not accepted (exit code $status)"
        echo "$output" | tail -n 30
        failures=$((failures + 1))
    else
        echo "ok: solution.py accepted"
    fi

    output=$(cd "$dir" && python challenge.py 2>&1)
    status=$?
    if [ $status -eq 0 ] || ! grep -q "Not yet" <<<"$output" || grep -q "Traceback" <<<"$output"; then
        echo "FAIL: the untouched challenge.py should stop with the 'Not yet' message"
        echo "$output" | tail -n 30
        failures=$((failures + 1))
    else
        echo "ok: challenge.py stops with the friendly message"
    fi
done < <(find book/content/02_fundamentals book/content/04_applications/challenges -name challenge.py -not -path '*/_build/*' | sort)

echo
echo "$count challenges checked, $failures failures"
[ "$count" -gt 0 ] && [ "$failures" -eq 0 ]
