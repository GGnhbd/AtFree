#!/usr/bin/env python3
"""Build a compact Stage1 safety/recall sweep table."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

JsonObj = Dict[str, Any]
ROOT = Path(__file__).resolve().parents[1]
IN_JSON = ROOT / "outputs" / "stage1_recall_sweep" / "test" / "stage1_recall_sweep.summary.json"
OUT_DIR = ROOT / "outputs" / "figures_tables" / "stage1_safety"


def load_rows(path: Path) -> List[JsonObj]:
    return json.loads(path.read_text(encoding="utf-8"))


def pct(x: float) -> str:
    return f"{100.0 * float(x):.1f}%"


def compact_row(r: JsonObj) -> JsonObj:
    keep = float(r["keep_ratio"])
    return {
        "Keep Ratio": f"{keep:.2f}",
        "Kept Tokens": pct(r["actual_kept_token_ratio_est"]),
        "Must-Recall Chunk Recall": pct(r["must_recall_chunk_recall"]),
        "Row Any Must-Recall": pct(r["row_any_must_recall_rate"]),
        "Row All Must-Recall": pct(r["row_all_must_recall_rate"]),
        "Positive Chunk Recall": pct(r["positive_chunk_recall"]),
        "Safe-Drop Removal": pct(r["safe_drop_removal_rate"]),
    }


def write_table(path: Path, rows: List[JsonObj], delimiter: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def tex_escape(s: str) -> str:
    return str(s).replace("_", "\\_").replace("%", "\\%").replace("-", "{-}")


def write_tex(path: Path, rows: List[JsonObj]) -> None:
    cols = list(rows[0].keys())
    line_end = " " + chr(92) + chr(92)
    lines = ["\\begin{tabular}{rrrrrrr}", "\\toprule"]
    lines.append(" & ".join(tex_escape(c) for c in cols) + line_end)
    lines.append("\\midrule")
    for r in rows:
        lines.append(" & ".join(tex_escape(r[c]) for c in cols) + line_end)
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [compact_row(r) for r in load_rows(IN_JSON)]
    write_table(OUT_DIR / "stage1_safety_table.tsv", rows, "\t")
    write_table(OUT_DIR / "stage1_safety_table.csv", rows, ",")
    write_tex(OUT_DIR / "stage1_safety_table.tex", rows)
    print(f"Wrote Stage1 safety tables to {OUT_DIR}")


if __name__ == "__main__":
    main()
