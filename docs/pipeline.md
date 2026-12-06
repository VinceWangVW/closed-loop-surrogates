# Pipeline

The experiments use one-dimensional PDE plants driven by conservative incumbent controllers. The two cohorts share plants, incumbent policies, design and evaluation banks, and model families. Separate random streams supply the logs and numerical random choices. E10X explores a different readout on E10 models. E11 A-prime evaluates the fixed rule on fresh seeds.

```mermaid
flowchart LR
    A[Frozen admission and truth references] --> B[Logs and held-out paths]
    B --> C[Deployed model and ensemble]
    C --> D[Natural LR, DPC or MPC]
    B --> E[Residual response estimate]
    C --> E
    E --> F[Corrected LR and DPC]
    D --> F
    F --> G[Sealed reads and truth evaluation]
    D --> G
    G --> H[Registered analysis and paper display]
    G --> I[Paired theory repricing]
    I --> H
```

| Directory | Responsibility |
| --- | --- |
| `pde_control/` | Numerical components, with a local I/O adapter in `pde_control/release/`. |
| `configs/`, `preregistration/` | Configuration hashes, YAML views, frozen identities, schedules, registered tests and sealed predictions. |
| `reproduce/` | Command entry points for figures, tables, registered analysis, data regeneration, fixed-gain endpoints, paired repricing and production sequencing. |
| `paper/`, `results/` | Figure scripts, LaTeX/table and key-number builders, paper comparison, frozen result tables, raw-input pointers and image references. |
| `theory/` | Numeric identity, learning and prediction scores, exact counterexample and log-certificate checks. |
| `examples/`, `docs/assets/` | Stand-alone CPU tour of one cluster and paper illustration exports. |
| `tests/`, `.github/workflows/` | Scientific invariants and reproduction checks on CPU. |

The [source manifest](science_source_manifest.json) lists the numerical modules and the SHA256 of each frozen file or definition. These modules provide statistics, error measures, incumbent matrices, controller solvers and support for loading model weights. `pde_control.release` handles local storage, admission checks, journal transitions, scheduling and validation.

The production scheduler retains admitted task dependencies and same-shape DPC batches. E10 B uses the preregistered natural-unit selection and same-model response/state intervention. E10 C binds the data-dose or double-budget assignment. E10 MPC runs only for admitted P2–P4/FNO and matched anchor routes. The E11 local worker seals the first estimate before natural LR and DPC. Its chronology retains separate correction and readout phases, with truth evaluation after decisions. Run `--plan` for the selected closure’s total task and GPU-task counts. Run `--all` for the registered auxiliary routes.

[Reproduction commands](reproducibility.md) · [Frozen configuration](configs.md) · [Artifact layout](data.md)
