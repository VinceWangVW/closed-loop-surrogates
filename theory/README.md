# Theory verification and fixed-gain repricing

Run these commands from the repository root in the analysis environment. The [theory manifest](source_manifest.json) pins the input tables and numerical arrays. Each command writes its results to `--out`.

Times are approximate on an Apple silicon CPU with one numerical thread.

| Check | Command | Time |
| --- | --- | ---: |
| Paired decomposition | `.venv-analysis/bin/python -B theory/verify.py --check identity --out build/identity` | 1 s |
| Exact rational counterexample | `.venv-analysis/bin/python -B theory/verify.py --check counterexample --out build/counterexample` | <1 s |
| E.2 learning score | `.venv-analysis/bin/python -B theory/verify.py --check learning --out build/learning` | <1 s |
| Appendix F sealed W2/W5 scores | `.venv-analysis/bin/python -B theory/verify.py --check sealed --out build/sealed` | <1 s |
| P1 log certificate grade | `.venv-analysis/bin/python -B theory/verify.py --check certificate --out build/certificate-grade` | 10 s |
| W6.2 interval comparison | `.venv-analysis/bin/python -B theory/verify.py --check interval --out build/interval` | 5 s |
| All six | `.venv-analysis/bin/python -B theory/verify.py --out build/theory` | 20 s |

The P1 decomposition check evaluates 1,024 frozen draws. On Apple silicon the maximum normalized residual is `5.393645795334478e-16` against a threshold of `2.220446049250313e-14`. The counterexample returns `269/36` and `1973/324` exactly. The E.2 learning score is 52 of 72 against a requirement of 54. W2 scores all 2,868 archived price rows, and W5 reaches 3 of 4 platform forecasts. W6.2 returns matched-safe-rate differences of −0.42407407407407405 (LR) and −0.403960396039604 (DPC).

The certificate grades 432 natural-controller records using the sealed predictions, bank decisions, fixed P1 matrices and true-system endpoints. The paper uses the subset with positive excitation across four tiers. With `full` extracted, `.venv-analysis/bin/python -B reproduce/certificate.py --out build/certificate` rebuilds the predictions from 48 paired training and validation log bundles, computes the bank decisions and reruns grading. On an Apple silicon CPU with one numerical thread, this takes about one minute and reproduces all 432 forecasts, decisions and grades. [Certificate results](../docs/verification/analysis_theory.json)

## Price fixed gains

```sh
.venv-analysis/bin/python -B reproduce/reprice.py --audit --workers 4 --out build/reprice-audit
```

Extract `records`, `models` and `inputs` into `release_data/`. The command verifies each E11 final unit and deployed checkpoint, reconstructs the recorded float64 surrogate correction and frozen plant, and prices the same fixed gains on the 256-initial-state evaluation bank. Price status and gain SHA256 must agree exactly. Finite costs, paired differences, decomposition terms and closure are compared with absolute and relative tolerances of `1e-8`. The ten-row sample covers both methods and all four PDE platforms. On an Apple silicon CPU with four workers and one numerical thread per worker, it takes about seven minutes and matches all ten rows exactly. [macOS repricing results](../docs/verification/reprice.json)

In Linux x86-64 user space under Rosetta, eight rows pass and the verifier exits with status 1. The two differences are in surrogate-side costs, off-policy estimates and decomposition terms for redesigned DPC on corrected P2 DeepONets. Their true-system costs and gain hashes agree. For `LOG2/04`, for example, the candidate surrogate cost is 8.4787924256 under Rosetta and 8.4539608461 in the archive. [Linux repricing results](../docs/verification/l2_reprice_linux_rosetta.json)

W2 dominance is evaluated on the optimistic side, where the surrogate-minus-true pricing gap `D` is negative. The Linux values give the same classifications as the archive.

| P2 DeepONet unit | Linux `D` | True-system harm | W2 dominance |
| --- | ---: | --- | --- |
| `LOG2/04` | −0.0324188 | Non-harmful | Anchor-dominant |
| `LOG4/09` | 0.0920942 | Non-harmful | Neither response- nor anchor-dominant |

The two rows are outside the harmful-only W2 tally.

Use `--all` in place of `--audit` to reprice the full roster. The original macOS arm64 run took about 11 hours with up to eight workers, each using one numerical thread. The command writes per-unit prices and a comparison with the archive. Figure 8 uses the bundled [price table](../results/figures/E11T/reprice/full/prices.csv).
