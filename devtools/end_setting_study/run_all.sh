#!/usr/bin/env bash
# Sequential pipeline (one 4-worker job at a time). Run from the repo root.
set -u
cd "$(git rev-parse --show-toplevel)"
D=devtools/end_setting_study
# Row files hold per-cycle results from the private corpus: they stay in the
# gitignored docs/internal/ folder, never in the repository.
O=${O:-docs/internal/assessments/end_setting_suggestions/out}
mkdir -p "$O"
PY=".venv/bin/python -B"
EX="--exclude 01KDMTAA --exclude 01KXGA3C --exclude 718d959b18c3 --exclude 911b985dfce9"
J=4


step() { echo "=== $(date +%T) $*"; }

# The first fixed-point run; the study started it by hand before this script.
[ -s $O/fp_newentry_end.json ] || { step fp_newentry_end; $PY $D/fixed_points.py --start new_entry --keys end --jobs $J $EX --json $O/fp_newentry_end.json > $O/fp_newentry_end.log 2>&1; }

[ -s $O/fp_export_end.json ] || { step fp_export_end; $PY $D/fixed_points.py --start export --keys end --jobs $J $EX --json $O/fp_export_end.json > $O/fp_export_end.log 2>&1; }
[ -s $O/rows_A0.json ] || { step A0; $PY $D/replay_arms.py --name A0 --base new_entry --out $O/rows_A0.json --jobs $J > $O/rows_A0.log 2>&1; }
[ -s $O/rows_B0.json ] || { step B0; $PY $D/replay_arms.py --name B0 --base export --out $O/rows_B0.json --jobs $J > $O/rows_B0.log 2>&1; }
[ -s $O/rows_A1.json ] || { step A1; $PY $D/replay_arms.py --name A1 --base new_entry --fp $O/fp_newentry_end.json --copy-from $O/rows_A0.json --out $O/rows_A1.json --jobs $J > $O/rows_A1.log 2>&1; }
[ -s $O/rows_B1.json ] || { step B1; $PY $D/replay_arms.py --name B1 --base export --fp $O/fp_export_end.json --copy-from $O/rows_B0.json --out $O/rows_B1.json --jobs $J > $O/rows_B1.log 2>&1; }

for k in off_delay min_off_gap stop_threshold_w start_threshold_w stop_threshold_w,start_threshold_w end_energy_threshold anti_wrinkle_max_power; do
  n=$(echo $k | tr ',' '+')
  [ -s $O/rows_A_$n.json ] || { step A_$n; $PY $D/replay_arms.py --name A_$n --base new_entry --fp $O/fp_newentry_end.json --keys $k --copy-from $O/rows_A0.json --out $O/rows_A_$n.json --jobs $J > $O/rows_A_$n.log 2>&1; }
  [ -s $O/rows_B_$n.json ] || { step B_$n; $PY $D/replay_arms.py --name B_$n --base export --fp $O/fp_export_end.json --keys $k --copy-from $O/rows_B0.json --out $O/rows_B_$n.json --jobs $J > $O/rows_B_$n.log 2>&1; }
done

[ -s $O/fp_newentry_end_first.json ] || { step fp_newentry_end_first; $PY $D/fixed_points.py --start new_entry --keys end --half first --jobs $J $EX --json $O/fp_newentry_end_first.json > $O/fp_newentry_end_first.log 2>&1; }
[ -s $O/fp_export_end_first.json ] || { step fp_export_end_first; $PY $D/fixed_points.py --start export --keys end --half first --jobs $J $EX --json $O/fp_export_end_first.json > $O/fp_export_end_first.log 2>&1; }
[ -s $O/rows_Ach.json ] || { step Ach; $PY $D/replay_arms.py --name Ach --base new_entry --fp $O/fp_newentry_end_first.json --second-half --copy-from $O/rows_A0.json --out $O/rows_Ach.json --jobs $J > $O/rows_Ach.log 2>&1; }
[ -s $O/rows_Bch.json ] || { step Bch; $PY $D/replay_arms.py --name Bch --base export --fp $O/fp_export_end_first.json --second-half --copy-from $O/rows_B0.json --out $O/rows_Bch.json --jobs $J > $O/rows_Bch.log 2>&1; }
step done
