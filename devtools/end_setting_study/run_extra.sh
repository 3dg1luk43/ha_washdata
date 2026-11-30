#!/usr/bin/env bash
# After run_all.sh: full Apply all (every visible key) from a new entry, replayed.
set -u
cd "$(git rev-parse --show-toplevel)"
D=devtools/end_setting_study
# Row files hold per-cycle results from the private corpus: they stay in the
# gitignored docs/internal/ folder, never in the repository.
O=${O:-docs/internal/assessments/end_setting_suggestions/out}
mkdir -p "$O"
PY=".venv/bin/python -B"
EX="--exclude 01KDMTAA --exclude 01KXGA3C --exclude 718d959b18c3 --exclude 911b985dfce9"
# (waited for run_all.sh here; it has finished)
echo "=== $(date +%T) fp_newentry_all"
[ -s $O/fp_newentry_all.json ] || $PY $D/fixed_points.py --start new_entry --keys all --jobs 4 $EX --json $O/fp_newentry_all.json > $O/fp_newentry_all.log 2>&1
echo "=== $(date +%T) A_all"
[ -s $O/rows_A_all.json ] || $PY $D/replay_arms.py --name A_all --base new_entry --fp $O/fp_newentry_all.json --copy-from $O/rows_A0.json --out $O/rows_A_all.json --jobs 4 > $O/rows_A_all.log 2>&1
echo "=== $(date +%T) done"
