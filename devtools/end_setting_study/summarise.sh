#!/usr/bin/env bash
# The committed summary of the end-setting suggestion study (register item 720):
# analyse.py over the row files run_all.sh and run_extra.sh wrote, every arm paired
# against its base (A = a new entry's defaults, B = the export's stored settings),
# over all cycles and over the chronological second half. Run from the repo root.
set -eu
cd "$(git rev-parse --show-toplevel)"
D=devtools/end_setting_study
O=${O:-docs/internal/assessments/end_setting_suggestions/out}
OUT=${OUT:-devtools/end_setting_suggestion_summary.json}
PY=".venv/bin/python -B"
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT

for base in A B; do
  arms=("${base}0=$O/rows_${base}0.json")
  for f in "$O/rows_${base}1.json" "$O"/rows_"${base}"_*.json; do
    [ -s "$f" ] || continue
    n=$(basename "$f" .json); n=${n#rows_}
    arms+=("$n=$f")
  done
  $PY $D/analyse.py --ref "${base}0" "${arms[@]}" --json "$T/${base}.json" > /dev/null
  if [ -s "$O/rows_${base}ch.json" ]; then
    $PY $D/analyse.py --ref "${base}0" --ids "$O/rows_${base}ch.json" \
      "${base}0=$O/rows_${base}0.json" "${base}ch=$O/rows_${base}ch.json" \
      "${base}1=$O/rows_${base}1.json" --json "$T/${base}ch.json" > /dev/null
  fi
done

$PY - "$T" "$OUT" <<'EOF'
import json, sys
from pathlib import Path
t, out = Path(sys.argv[1]), Path(sys.argv[2])
doc = {
    "about": "End-setting suggestion study (register item 720): per arm, paired against its "
             "base, early ends / cuts / merges present in one arm only and lag faster/slower, "
             "per device type and per appliance (anonymised). A = a new entry's defaults, "
             "B = the export's stored settings; A1/B1 = the end-setting fixed point applied; "
             "A_<key>/B_<key> = that key alone; A_all = every suggestion; *ch = values sized on "
             "the first half of each history, scored on the second half.",
    "reproduce": "Check out the commit that adds this file, then from the repo root with the "
                 "private corpus in cycle_data/: devtools/end_setting_study/run_all.sh, "
                 "devtools/end_setting_study/run_extra.sh, devtools/end_setting_study/summarise.sh",
    "all_cycles": {}, "second_half": {},
}
for f in sorted(t.glob("*.json")):
    section = "second_half" if f.stem.endswith("ch") else "all_cycles"
    doc[section].update(json.loads(f.read_text()))
out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
print(f"{out}: {sum(len(v) for k, v in doc.items() if isinstance(v, dict))} arms")
EOF
