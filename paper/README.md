# Manuscript figures and tables

From the repository root, run `.venv-figures/bin/python -B reproduce/paper.py` in the pinned figures environment. The command writes nine PDF/PNG pairs, seven CSV/LaTeX table pairs, `numbers.json`, `numbers.tex`, `paper_number_checks.csv` and a comparison report under `build/paper`. No external artifact is needed. Use `--skip-figures` to check the tables and numerical excerpts without Matplotlib. Use `--analysis-root build/analysis` to take result tables from freshly run E10, MPC and E11 L1 analyses. Figure 5 uses the bundled P2 field arrays. Theory scores come from the bundled results unless `--theory-score-root` supplies another directory.

Archive mode checks the generated tables and number files byte for byte and the nine PDFs pixel for pixel. To render from new analyses or theory scores, pass `--allow-fresh-differences` to permit changes and list the changed files in the comparison report. This flag requires `--analysis-root` or `--theory-score-root`. When a registered statistic is undefined, the JSON records `null` and the table shows it as unavailable. Frozen decision labels such as inconclusive remain separate from the missing values.

For a theory overlay, pass the directory of scorer outputs with `--theory-score-root`. Its files follow the schemas emitted by `theory/verify.py`: `W2.json`, `W5.json`, `learning_W3.json`, `W6_log_interval.json` and `P1_certificate.json`. W2 and W3 verdicts use the scorer's missingness and coverage checks. W5 lists the platforms outside tolerance or unscored. An optional `W6_nonlinear.json` can contain the same W6 score schema for a separately rematched P2–P4 pool. Without it the replay calculates that descriptive comparison from the archived P2–P4 inputs. The comparison rows and their assessments appear in `paper_number_checks.csv` and `consistency.md`.

To use a generated number in LaTeX, load `\input{build/paper/numbers.tex}` and write `\PaperNumber{fresh.excited_clusters}`. Keys match `numbers.json`. The macro prints the generated raw value. A percentage should be formatted as a percentage by the surrounding document author. See `paper/numbers.tex` for the pinned archive output. For direct table inclusion, load `\usepackage{longtable}` and use `\input{build/paper/tables/table_4.tex}` at the document body level. The other tables use ordinary tabular environments and can sit inside floats.


| Manuscript item | Entry | Result sources |
| --- | --- | --- |
| Fig. 1 | `.venv-figures/bin/python -B paper/figures/make_overview.py` | Analytic illustration |
| Fig. 2 and 6 | `.venv-figures/bin/python -B paper/figures/make_mechanism.py` | `results/figures/E10/B`, `E11_1D_analysis/measures.csv`, and both E10 claim-status tables |
| Fig. 3 and 7 | `.venv-figures/bin/python -B paper/figures/make_prediction.py` | E11 units, measures, matched comparisons and kappa balanced accuracy |
| Fig. 4 | `.venv-figures/bin/python -B paper/figures/make_mitigation.py` | E11 paired redesign and rule-risk/loss tables |
| Fig. 5 | `.venv-figures/bin/python -B paper/figures/make_pde.py` | Frozen `results/figures/pde/P2.npz` |
| Fig. 8 and 9 | `.venv-figures/bin/python -B paper/figures/make_theory.py` | E11 full paired-price table; Fig. 9 is a schematic |
| Tables 1–7 | `.venv-figures/bin/python -B -m paper.tables` | Cohort/platform sources, analysis outputs, and sealed theory scores |
| Manuscript numbers | `.venv-figures/bin/python -B -m paper.numbers` | The `source` field of each generated JSON value names its input |

The figures use the original 200 dpi for embedded PDF raster images and 300 dpi for saved PNGs. The verification renders both reference and generated PDFs through the same PDFium build at 300 dpi. The PDF containers need not be byte-identical. Figure 6 uses three-decimal values from the archived claim-status tables, which preserves the original artist coordinates; the machine-readable numbers preserve the full precision.

Table 4 and Figure 6 use the C1.1 predictors from the frozen analysis. The FNO MPC comparison on P2–P4 uses response agreement and the on-graph state-part error.

`paper_numbers.csv` pins excerpts from the paper by section, figure caption, or table location and a short text anchor. A generated number is compared at the manuscript's stated precision or by the specified inequality. Settings use normalized exact strings. The [consistency report](consistency.md) lists the results and display notes. The [paper source hash](../docs/verification/manuscript_source.json) identifies the source archive.

## Re-export the fixed P2 sample

In the analysis environment, extract the records, inputs and full groups into `release_data`. The `runs/` hierarchy contains both original P2 logs and their bundle records, the frozen platform and initial bank, and the Fig. 5 unit. Then run:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv-analysis/bin/python -B -m paper.export_p2_fields --artifact-root release_data --out build/P2.npz
```

The exporter slices the two observed logs and reads the gains from the archived design records. It uses the frozen P2 stepper and the bank's median-distance selection rule to reconstruct the three 200-step fields, actions and costs. It reads the identity and seeds from `results/paper_sources/p2_export_identity.json`. The comparison checks all 73 named fields for dtype, shape and bytes. On macOS arm64, all 73 fields match the archive. On Linux x86-64, 19 floating-point fields differ in bytes, with a maximum absolute difference of 8.2 × 10⁻¹⁴. L0 renders Figure 5 from the bundled arrays on both platforms. The figure shows one initial state. The harmful label uses the full bank of 256 initial states.

Regenerate README preview assets with `.venv-figures/bin/python -B -m paper.readme_assets` after a full L0 replay.
