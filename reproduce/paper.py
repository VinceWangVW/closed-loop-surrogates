#!/usr/bin/env python3
"""CPU-only L0 replay. Rebuild and validate all 9 figures and 7 tables."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SCRIPTS = ("make_overview", "make_mechanism", "make_prediction", "make_mitigation", "make_theory", "make_pde")
FIGURES = ("overview", "mechanism", "prediction", "mitigation", "pde_p2",
           "mechanism_ba", "kappa_ba", "theory_a", "theory_b")


def pixels(path):
    import pypdfium2

    with pypdfium2.PdfDocument(path) as pdf:
        image = pdf[0].render(scale=300 / 72).to_pil()
        return image.size, image.mode, image.tobytes()


def verify_figures(out, *, allow_fresh_differences=False):
    hashes = {}
    for name in FIGURES:
        expected = pixels(ROOT / "paper" / "reference" / f"{name}.pdf")
        actual = pixels(out / f"{name}.pdf")
        identical = expected == actual
        if not identical and not allow_fresh_differences:
            raise AssertionError(f"Fig. {FIGURES.index(name) + 1} differs from the original 300-dpi raster ({name})")
        dim, mode, raw = actual
        hashes[name] = {
            "pixel_size": dim, "pixel_mode": mode, "pixel_sha256": hashlib.sha256(raw).hexdigest(),
            "reference_pixel_sha256": hashlib.sha256(expected[2]).hexdigest(), "reference_equal": identical,
        }
    return hashes


def analysis_source_names():
    """Map each L1 table to the presentation input with the same schema."""
    explicit = {
        "e10/claim_status.csv": "paper_sources/e10_claim_status.csv",
        "e10/A/units.csv": "paper_sources/e10_units.csv",
        "e10/A/measures.csv": "paper_sources/e10_measures.csv",
        "e10/C/units.csv": "paper_sources/e10_c_units.csv",
        "e10/B/units.csv": "figures/E10/B/units.csv",
        "e10/B/measures.csv": "figures/E10/B/measures.csv",
        "e10-mpc/claim_status.csv": "paper_sources/e10_mpc_claim_status.csv",
        "e11/units.csv": "figures/E11/units.csv",
        "e11/paired_redesign_units.csv": "figures/E11/paired_redesign_units.csv",
        "e11/measures.csv": "figures/E11_1D_analysis/measures.csv",
        "e11/figures_data/cross_tier_matching.csv": "figures/E11_1D_analysis/figures_data/cross_tier_matching.csv",
        "e11/figures_data/kappa_by_platform.csv": "figures/E11_1D_analysis/figures_data/kappa_by_platform.csv",
        "e11/figures_data/rule_risk_and_loss.csv": "figures/E11_1D_analysis/figures_data/rule_risk_and_loss.csv",
    }
    for name in (
        "claim_status", "response_estimates", "policy_endpoints", "policy_loss_intervals",
        "equal_deployments", "prediction_scorecard", "paired_redesign", "decisions",
    ):
        explicit[f"e11/{name}.csv"] = f"paper_sources/e11_{name}.csv"
    explicit["e11/kappa_prediction.csv"] = "paper_sources/e11_kappa.csv"
    return explicit


def overlay_analysis(analysis, target):
    """Read freshly generated L1 outputs at the same release paths used by L0."""
    shutil.copytree(ROOT / "results", target, dirs_exist_ok=True)
    for source, destination in analysis_source_names().items():
        shutil.copyfile(analysis / source, target / destination)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/paper"))
    parser.add_argument("--analysis-root", type=Path, help="Overlay replayed analysis outputs from e10, e10-mpc and e11")
    parser.add_argument("--theory-score-root", type=Path, help="Use score reports from a fresh theory replay")
    parser.add_argument("--allow-fresh-differences", action="store_true",
                        help="Report differences on a fresh analysis overlay and still build its figures")
    parser.add_argument("--skip-figures", action="store_true", help="Generate and verify just the seven tables and numbers")
    args = parser.parse_args()
    if args.allow_fresh_differences and args.analysis_root is None and args.theory_score_root is None:
        parser.error("--allow-fresh-differences requires --analysis-root or --theory-score-root")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    if args.analysis_root:
        input_dir = out / "analysis-inputs"
        overlay_analysis(args.analysis_root, input_dir)
        os.environ["PDE_PAPER_RESULTS"] = str(input_dir)
    if args.theory_score_root:
        os.environ["PDE_PAPER_THEORY_SCORES"] = str(args.theory_score_root.resolve())
    from paper import check, numbers, tables

    number_file = out / "numbers.json"
    tex_file = out / "numbers.tex"
    numbers.write(number_file, tex_file)
    tables.write(out / "tables")
    compared = check.report(number_file, out)
    differences = []
    comparisons = (
        (number_file, ROOT / "paper" / "numbers.json"),
        (tex_file, ROOT / "paper" / "numbers.tex"),
        (out / "tables" / "tables.json", ROOT / "results" / "paper_expected" / "tables.json"),
        (out / "paper_number_checks.csv", ROOT / "results" / "paper_expected" / "paper_number_checks.csv"),
        (out / "consistency.md", ROOT / "paper" / "consistency.md"),
    )
    table_outputs = (
        f"table_{number}.{suffix}" for number in range(1, 8) for suffix in ("csv", "tex")
    )
    expected_tables = ROOT / "results" / "paper_expected"
    for actual, expected in comparisons + tuple(
        (out / "tables" / name, expected_tables / name) for name in table_outputs
    ):
        if actual.read_bytes() != expected.read_bytes():
            differences.append(actual.relative_to(out).as_posix())
    if differences and not args.allow_fresh_differences:
        raise AssertionError(f"Unexpected manuscript output differences: {', '.join(differences)}")

    hashes = {}
    if not args.skip_figures:
        figure_dir = out / "figures"
        env = {**os.environ, "PDE_PAPER_FIGURE_DIR": str(figure_dir)}
        for script in SCRIPTS:
            subprocess.run([sys.executable, "-B", str(ROOT / "paper" / "figures" / f"{script}.py")],
                           env=env, cwd=ROOT, check=True)
        hashes = verify_figures(figure_dir, allow_fresh_differences=args.allow_fresh_differences)
    receipt = {
        "raster_dpi": 300, "figures": hashes, "paper_excerpt_checks": dict(Counter(r["status"] for r in compared)),
        "tables": 7, "elapsed_seconds": perf_counter() - start,
        "scope": "fresh manuscript overlay" if args.allow_fresh_differences else "strict archived manuscript replay",
        "archived_output_differences": differences,
        "archived_figure_differences": [name for name, info in hashes.items() if not info["reference_equal"]],
    }
    (out / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(f"{len(hashes)} figures, 7 tables and {len(compared)} manuscript number checks; {receipt['elapsed_seconds']:.2f} seconds.")


if __name__ == "__main__":
    main()
