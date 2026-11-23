#!/bin/bash
# ========================================================
# Merge per-step screening logs into a single CSV
# Run this after all array tasks complete:
#   bash scripts/merge_results.sh output_sampling
# ========================================================

set -euo pipefail

OUTPUT_DIR="${1:-output_sampling}"

echo "=== Merging screening results from ${OUTPUT_DIR} ==="

MERGED="${OUTPUT_DIR}/screening_log.csv"

# Write header from the first file (array glob; nullglob so no-match is empty)
shopt -s nullglob
PARTS=( "${OUTPUT_DIR}"/screening_log_step*.csv )
shopt -u nullglob
if [ ${#PARTS[@]} -eq 0 ]; then
    echo "ERROR: No per-step CSV files found in ${OUTPUT_DIR}"
    exit 1
fi
# Sort numerically by starting step so merged rows are ordered
IFS=$'\n' PARTS=( $(python3 -c '
import os, re, sys
def key(p):
    m = re.search(r"screening_log_step(\d+)", os.path.basename(p))
    return (int(m.group(1)) if m else 0, p)
for p in sorted(sys.argv[1:], key=key):
    print(p)
' "${PARTS[@]}") )
unset IFS
FIRST="${PARTS[0]}"

head -1 "${FIRST}" > "${MERGED}"

# Append data (skip header) from all step files
for f in "${PARTS[@]}"; do
    tail -n +2 "${f}" >> "${MERGED}"
done

# Count results: locate the 'final_pass' column by header name and count rows
# where it equals PASS (the CSV has several columns that can hold "PASS").
read -r TOTAL PASSED < <(awk -F',' '
    { sub(/\r$/, "") }
    NR==1 { for (i=1;i<=NF;i++) if ($i=="final_pass") col=i; next }
    { total++; if (col && $col=="PASS") passed++ }
    END { printf "%d %d\n", total+0, passed+0 }
' "${MERGED}")

echo "Merged ${TOTAL} seed records into ${MERGED}"
echo "  Passed (final_pass): ${PASSED}"
if [ "${TOTAL}" -gt 0 ]; then
    awk -v p="${PASSED}" -v t="${TOTAL}" 'BEGIN { printf "  Pass rate: %.2f%%\n", 100*p/t }'
else
    echo "  Pass rate: n/a (no records)"
fi

# Merge summaries
python3 - "${OUTPUT_DIR}" <<'PY'
import glob, json, os, sys

output_dir = sys.argv[1]
summaries = sorted(glob.glob(os.path.join(output_dir, "screening_summary_step*.json")))

# These per-worker counts are additive because workers process disjoint step ranges.
sum_fields = [
    "total_seeds_evaluated", "passed_seeds", "passed_unique_variants",
    "decoy_tested", "passed_with_specificity", "specific_unique_variants",
]
totals = {k: 0 for k in sum_fields}
for s in summaries:
    with open(s) as f:
        d = json.load(f)
    for k in sum_fields:
        totals[k] += d.get(k, 0)

if summaries:
    with open(summaries[0]) as f:
        merged = json.load(f)          # template (filter config, references, ...)
    merged.update(totals)
    ts = totals["total_seeds_evaluated"]
    merged["pass_rate"] = f"{100 * totals['passed_seeds'] / max(1, ts):.2f}%"
    merged["num_workers"] = len(summaries)

    out = os.path.join(output_dir, "screening_summary.json")
    with open(out, "w") as f:
        json.dump(merged, f, indent=2)
    print(f"Merged summary saved to {out}")
PY

echo "=== Merge complete ==="
