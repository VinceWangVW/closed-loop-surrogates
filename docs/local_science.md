# Local scientific stages

`pde_control/release/run.py` executes the registered production tasks. E10 groups DPC by its registered batch order, runs GPU MPC in separate phases and runs CPU LR serially. E11 follows `dataset → fit → estimate → natural LR and DPC → identify → corrected designs → readouts → truth`. The selection and abstention gates follow the registered values and order.

The schedule in `configs/frozen/run_schedule.json` contains 5,603 E10 generation and intake tasks and 9,792 E11 tasks. The two E10 analysis tasks run separately. E10 includes 192 A dataset tasks, 1,060 preparation tasks, 576 preseal tasks, 3,765 unit phases, eight B selection tasks and two intakes. Experiment B selects units from A and changes the bound surrogate. Experiment C covers data dose, double budget and contamination under their registered assignments. P2–P4 FNO MPC uses the archived A100 same-method references. A selected E10 unit may require related fits because the registered DPC optimization put them in the same preseal group.

## Commands

Run from the checkout. Extract the required volumes into the common `release_data` root before invoking the commands. `build` is writable. The local runner materializes the verified admission and bank inputs into an isolated work tree. Seeds and matched-reference paths are derived from the same one-dimensional identities and fixed settings.

```sh
.venv-analysis/bin/python -B -m pde_control.release.run --cohort e10 --platform P1 --tier LOG4 --seed-index 0 --backbone deeponet --plan
.venv-analysis/bin/python -B -m pde_control.release.run --smoke --inputs release_data --work-dir build/e10-smoke
.venv-analysis/bin/python -B -m pde_control.release.run --cohort e11 --smoke --tier LOG4 --inputs release_data --work-dir build/e11-smoke
.venv-gpu/bin/python -B -m pde_control.release.run --cohort e10 --all --inputs release_data --work-dir build/e10 --devices 0 1 2 3
.venv-gpu/bin/python -B -m pde_control.release.run --cohort e11 --all --inputs release_data --work-dir build/e11 --devices 0 1 2 3
.venv-analysis/bin/python -B reproduce/evaluate.py --inputs release_data --records release_data --out build/verify-l2.json
```

On an Apple silicon CPU with one numerical thread, each smoke run takes about 5 seconds. The E10 command fits one P1 unit for one epoch and evaluates its held-out endpoints. The E11 command runs 18 events, including estimation, identification and the two corrected designs. The outputs are marked as smoke runs. [E10 smoke outputs](verification/run_smoke.json) · [E11 smoke outputs](verification/run_e11_smoke.json)

The full pipeline uses FP64 and the registered device and thread counts. GPU tasks require the A100-SXM4-80GB device class. E10 used about 441 GPU-hours and 698 CPU-core-hours, including about 51 GPU-hours for MPC. E11 used about 270 GPU-hours and 304 CPU-core-hours.

## Complete rerun

Create the three Linux environments first. The four arguments at the end select four GPU indices. Use the two checked-in CPU locks for analysis and figures. [Install commands](reproducibility.md)

```sh
RELEASE_GPU_PYTHON="$PWD/.venv-gpu/bin/python" \
RELEASE_ANALYSIS_PYTHON="$PWD/.venv-analysis/bin/python" \
RELEASE_FIGURES_PYTHON="$PWD/.venv-figures/bin/python" \
bash reproduce/run_all.sh release_data release_data/analysis build/full 0 1 2 3
```

The wrapper prints the new `build/full/replay.XXXXXX` directory containing `analysis/` and `paper/`. If both production cohorts finished and analysis or rendering was interrupted, replay from the completed intakes:

```sh
bash reproduce/run_all.sh --analysis-only release_data release_data/analysis build/full
```

This path verifies the locally sealed intake references during analysis and starts a new replay directory on every attempt. Earlier outputs and the two production work trees remain available.

The wrapper runs L1 on both new production cohorts and reads the sealed exploratory inputs for E10X. To regenerate the E10X measurements and redesigns for one unit, use the [E10X commands](e10x_local.md). For full paired repricing, use the [theory commands](../theory/README.md#price-fixed-gains).

L2 fixed linear designs consume only the numerical gain/decision events and archived physical truth inputs. E10 MPC consumes the deployment member as well. This P2 FNO example uses the standalone MPC `receipt.json` with both a seal and an outcome, and requires `records models inputs`:

```sh
unit=release_data/runs/e10/production/units/A/P2/fno/LOG4/00/natural
.venv-gpu/bin/python -B reproduce/evaluate.py --inputs release_data --unit "$unit/receipt.json" \
  --method MPC --device cuda --model "$unit/member0.pt" \
  --model-sha256 3ae9a68531f9f699cc909746ada0d34c414983eddf6732aed50cd7f210c77cdd \
  --out build/verify-mpc.json
```

Re-evaluating 24 fixed LR/DPC cases takes about 30 seconds on an Apple silicon CPU with one numerical thread. It compares endpoint arrays, protection status and harmful and near-optimal labels. Floating-point checks use relative and absolute tolerances of 10⁻¹⁰. The largest absolute true-cost difference is about 1.8 × 10⁻¹⁵ on macOS arm64. [Fixed-gain comparison](verification/l2_fixed_gain_24.json)

On macOS arm64, P1 regenerates the original E11 log bytes. P2–P4 reproduce seeds and shapes with small differences in floating-point values. The largest absolute differences in the log arrays are about 7.1 × 10⁻¹⁴ for P2, 1.0 × 10⁻¹⁵ for P3 and 1.1 × 10⁻¹⁵ for P4. Including the training split, the largest difference is about 2.3 × 10⁻¹³ for P2 actions. The comparison command reports numerical differences and returns exit status 2 if a held-out log seed or hash differs. [Log regeneration and platform differences](reproducibility.md#commands)

## Numerical source closure

The [numerical source manifest](science_source_manifest.json) lists the one-dimensional entry points, imports and frozen function and class definitions. The runner uses the original module paths, floating-point operations, stopping conditions and constants. The smoke command uses the rehearsal implementation. Local adapters read the archived E10 and E11 schemas and supply the work-tree root to the simulation. `pde_control/release/runtime.py` and `pde_control/release/seeds.py` define the phase prerequisites, output bindings, two seed algorithms and local SQLite transactions.

The numerical modules provide E2 slopes, E3 controller evaluation, ETDRK4 and guarded stepping, E4 readout composition, E5 canonical input and checkpoint handling, E6 protected design and E7b–E9 readout adapters.
