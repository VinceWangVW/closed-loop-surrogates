"""Check the generated paper numbers against excerpts from the paper."""

import csv
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
from pathlib import Path

from .sources import ROOT, source_json


def contract():
    path = ROOT / "paper" / "paper_numbers.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def matches(observed, quote, method):
    if method == "exact":
        return str(observed) == quote
    if method == "external":
        return None
    if method == "figure3_axis_edge":
        # The caption describes placement qualitatively. The audited plot clips
        # just inside both upper axis limits, so keep the numeric pin as evidence.
        pin = source_json("setup_numbers")["fig3_marker_upper_clip"]
        plot = ROOT / "paper" / "figures" / "make_prediction.py"
        return (quote == "Upper axis edge" and observed == pin["value"]
                and sha256(plot.read_bytes()).hexdigest() == pin["source_sha256"])
    percent = quote.endswith("%")
    reference = Decimal(quote.rstrip("%"))
    value = Decimal(str(observed)) * (100 if percent else 1)
    if method == "less":
        return value < reference
    if method == "leq":
        return value <= reference
    if method in {"nearest_ten", "nearest_ten_percent"}:
        return value.quantize(Decimal("1e1"), rounding=ROUND_HALF_UP) == reference
    if method == "round":
        return value.quantize(reference, rounding=ROUND_HALF_UP) == reference
    raise ValueError(f"Unknown comparison {method!r}")


def report(numbers_file, out):
    content = json.loads(numbers_file.read_text(encoding="utf-8"))
    rows = []
    for claim in contract():
        item = content.get(claim["key"])
        observed = item["value"] if item else None
        if claim["comparison"] == "external":
            answer = "external context"
        elif item is None or observed is None or isinstance(observed, (list, dict)):
            answer = "missing source"
        else:
            answer = "match" if matches(observed, claim["paper_value"], claim["comparison"]) else "mismatch"
        rows.append({**claim, "computed": observed, "status": answer, "source": item["source"] if item else ""})
    out.mkdir(parents=True, exist_ok=True)
    with (out / "paper_number_checks.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    exceptions = [r for r in rows if r["status"] in {"missing source", "mismatch"}]
    matched = sum(row["status"] == "match" for row in rows)
    external = sum(row["status"] == "external context" for row in rows)
    summary = f"Checked {len(rows)} excerpts against the paper. {matched} agree at the manuscript’s stated precision."
    if exceptions:
        summary += f" {len(exceptions)} need review."
    if external:
        summary += f" External references: {external}."
    lines = ["# Manuscript consistency", "", summary]
    if exceptions:
        lines.extend((
            "",
            "## Items for review",
            "",
            "| Location | Quantity | Manuscript | Generated | Assessment |",
            "| --- | --- | --- | --- | --- |",
        ))
        for row in exceptions:
            if row["status"] == "missing source":
                default_note = "No machine-readable value was available for this comparison."
            else:
                default_note = "The generated value differs at the manuscript’s stated precision."
            note = row["note"] or default_note
            lines.append(f"| {row['location']} | `{row['key']}` | {row['paper_value']} | {row['computed']} | {note} |")
    lines.extend((
        "",
        "## Scope",
        "",
        "Section 4.3 reports harms among excited clusters. The full C2.3′ bound uses the number of excited "
        "clusters as the denominator and includes routine-log harms in the numerator if present. "
        "The archived gate released no harmful designs on routine logs.",
        "",
        "## Display notes",
        "",
        "- The frozen W2 count behind Figure 8 also uses the sign of total error and compares with the interaction "
        "term. The display clips off-scale markers.",
        "- Table 6 uses half-up rounding. The corrected DPC deployment share of 92.5% is displayed as 93%.",
    ))
    (out / "consistency.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows
