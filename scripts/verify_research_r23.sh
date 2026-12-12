#!/bin/sh
# Run from the root of the working tree or a freshly unpacked snapshot.
set -eu
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
p=${1:-.venv/bin/python}
out=$(mktemp -d)
echo "Writing comparison copies to $out"
"$p" scripts/verify_research_snapshot.py
"$p" scripts/audit_three_way_reopening.py --output "$out/r17.json"
cmp "$out/r17.json" reports/evidence/three-way-reopening-audit-2026-12-12.json
"$p" scripts/audit_visible_information.py --from-record reports/evidence/visible-information-2026-12-12.json --output "$out/info.json" > "$out/info.log"
cmp "$out/info.json" reports/evidence/visible-information-2026-12-12.json
"$p" scripts/audit_historical_budget.py --output "$out/r18.json"
cmp "$out/r18.json" reports/evidence/historical-budget-2026-12-12.json
"$p" scripts/audit_record_alignment.py --output "$out/alignment.json"
"$p" scripts/audit_record_counterfactual.py --output "$out/contrast.json" > "$out/contrast.log"
"$p" scripts/validate_independent_records.py --output "$out/independent.json"
"$p" scripts/record_alignment_tables.py --output "$out/tables.md"
cmp "$out/alignment.json" reports/evidence/record-alignment-audit-2026-12-12.json
cmp "$out/contrast.json" reports/evidence/record-counterfactual-2026-12-12.json
cmp "$out/independent.json" reports/evidence/independent-records-2026-12-12.json
cmp "$out/tables.md" reports/record-alignment-tables-2026-12-12.md
"$p" scripts/audit_context_residual.py --output "$out/r21.json"
"$p" scripts/validate_sibling_relevance.py --output "$out/r22.json"
"$p" scripts/context_residual_tables.py --output "$out/r21.md"
"$p" scripts/audit_context_sources.py --output "$out/r23.json" --tables "$out/r23.md"
"$p" scripts/audit_context_uncertainty.py --output "$out/intervals.json"
cmp "$out/r21.json" reports/evidence/context-residual-audit-2026-12-12.json
cmp "$out/r22.json" reports/evidence/sibling-relevance-2026-12-12.json
cmp "$out/r21.md" reports/context-residual-tables-2026-12-12.md
cmp "$out/r23.json" reports/evidence/context-sources-audit-2026-12-12.json
cmp "$out/r23.md" reports/context-sources-tables-2026-12-12.md
cmp "$out/intervals.json" reports/evidence/context-uncertainty-2026-12-12.json
for i in 13 14 15 16 17 18 19 20 21 22 23; do
  "$p" scripts/export_research_equations.py --through $i --output "$out/methods-$i.tex"
  cmp "$out/methods-$i.tex" reports/mathematical-methods-r$i.tex
done
echo "Archive replays and all formula editions verified"
