"""One-entry E10 tabulation, report template and restore recipe."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from pde_control.records import file_hash

from .claims import UNKNOWN, analyze, analyze_mpc, normalize_design_outcomes, recorded_release
from .descriptive import tables as descriptive_tables

MEASURES = frozenset({
    "D0", "D0_status", "L_cons", "composite_risk", "e1", "e10", "PE",
    "ens_log", "ens_act", "ens_rollout", "ope_design", "ope_cross", "lstd",
    "nn_fqe", "action_deviation", "c", "c_score", "state_error", "hurt_unprotected", "closed_spectral_radius",
})
TRUTH = frozenset({"loss", "loss_public", "ruler_a", "ruler_b", "harmful", "j", "j_old",
                   "j_ref", "c", "c_score", "state_error", "hurt_unprotected", "closed_spectral_radius",
                   "method_harm", "j_mpc64", "j_unprotected", "loss_unprotected", "diverged", "truth_diverged",
                   "diverged_unprotected", "design_failed_unprotected", "loss_public_unprotected", "ruler_b_unprotected",
                   "lr_method_j_ref", "lr_method_relative_excess", "lr_method_partition",
                   "same_data_ls_relative_holdout_error", "same_data_ls_action_error"})
DESIGN = frozenset({"sigma", "dose", "tier", "seed_index", "arm"})
NUMERIC = (MEASURES - {"D0_status", "hurt_unprotected"}) | {"sigma", "dose", "loss",
          "loss_public", "j", "j_ref", "j_old", "j_mpc64", "j_unprotected", "loss_unprotected", "loss_public_unprotected",
          "lr_method_j_ref", "lr_method_relative_excess", "same_data_ls_relative_holdout_error",
          "same_data_ls_action_error"}
BOOLEAN = frozenset({"harmful", "hurt_unprotected", "method_harm", "design_failed",
                     "diverged", "truth_diverged", "diverged_unprotected", "design_failed_unprotected", "D0_LR_release",
                     "composite_LR_release", "composite_DPC_release", "action_ensemble_LR_release"})
PRIMARY_CODES = ("C1.1", "C1.2", "C1.3", "C2.1", "C2.2", "C2.3", "C3.1", "C3.2")


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def parse_rows(path):
    rows = csv_rows(path)
    for row in rows:
        for field in ("practical_LR_release", "natural_release"):
            if row.get(field):
                row[field] = json.loads(row[field])
        for key in NUMERIC & row.keys():
            row[key] = float(row[key]) if row[key] else None
        for key in BOOLEAN & row.keys():
            row[key] = ({"true": True, "false": False, "1": True, "0": False}[row[key].lower()]
                        if row[key] else None)
        for key in row:
            if row[key] == "":
                row[key] = None
        if row.get("seed_index") is not None:
            row["seed_index"] = int(row["seed_index"])
    return rows


def _serialize(x):
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(f"Cannot serialize {type(x)}")


def emit(path, rows, *, fields=()):
    path.parent.mkdir(exist_ok=True, parents=True)
    headers = list(dict.fromkeys([*fields, *(k for row in rows for k in row)]))
    if not headers:
        raise ValueError(f"Empty table requires declared columns: {path}")
    with path.open("w", newline="") as file:
        out = csv.DictWriter(file, fieldnames=headers)
        out.writeheader()
        for row in rows:
            out.writerow({key: json.dumps(value, ensure_ascii=False, default=_serialize)
                          if isinstance(value, (list, tuple, dict, np.ndarray))
                          else value for key, value in row.items()})


def tagged(field, *, experiment=None):
    key = field.removesuffix("_status")
    if key in TRUTH or (experiment == "B" and key in {"D0", "e1", "e10", "L_cons", "composite_risk"}):
        return field + "__truth"
    if field in DESIGN:
        return field + "__design"
    if field in MEASURES or key in MEASURES:
        return field + "__free"
    return field + "__metadata"


def normalize_for_risk(rows, config):
    for row in rows:
        if row.get("D0_status") is not None:
            row["D0_risk"] = row.get("D0") if row["D0_status"] == "complete" else np.inf
        else:
            row["D0_risk"] = None
        if row["D0_risk"] == np.inf:
            row["composite_risk"] = np.inf
        elif row.get("D0") is not None and row.get("L_cons") is not None:
            row["composite_risk"] = max(row["D0"] / config["d0_threshold"],
                                        row["L_cons"] / config["lcons_threshold"])
        if row.get("PE") is not None:
            row["PE"] = -row["PE"]
        for key in ("ope_design", "ope_cross", "lstd", "nn_fqe"):
            if row.get(key + "_status") == "undefined" and row.get(key) is None:
                row[key] = np.inf


def export_observations(output, name, rows, config):
    obs_fields = [tagged(k) for k in ("unit_id", "cluster_id", "platform", "backbone", "controller")]
    base = ("unit_id", "cluster_id", "platform", "backbone", "controller")
    units = [{tagged(k, experiment=name): v for k, v in row.items()
              if k.removesuffix("_status") not in MEASURES and not k.endswith("_risk")}
             for row in rows]
    measurements = [{tagged(k, experiment=name): v for k, v in row.items()
                     if k in (*base, *MEASURES) or k.removesuffix("_status") in MEASURES} for row in rows]
    emit(output / name / "units.csv", units, fields=obs_fields)
    emit(output / name / "measures.csv", measurements, fields=obs_fields)
    if name in ("A", "C"):
        decisions = []
        for row in rows:
            method = row["controller"]
            if method not in ("LR", "DPC", "MPC"):
                continue
            d = row.get("D0")
            available = row.get("design_failed") is not True
            base_release = (available and d is not None and row.get("D0_status") == "complete"
                            and np.isfinite(d) and d < config["d0_threshold"])
            decision_values = {key: (-row[key] if key == "PE" else row[key])
                               for key in config["practical_thresholds"] if row.get(key) is not None}
            lcons = row.get("L_cons")
            composite = base_release and lcons is not None and np.isfinite(lcons) and lcons < config["lcons_threshold"]
            natural = (row.get("natural_release") or {}).get(method, {})
            decisions.append({"unit_id__metadata": row["unit_id"], "controller__metadata": method,
                              "d0_lr_release__free": recorded_release(row, "D0_LR_release", base_release)
                              if method == "LR" else None,
                              "composite_lr_release__free": recorded_release(row, "composite_LR_release", composite)
                              if method == "LR" else None,
                              "action_ensemble_lr_release__free": recorded_release(
                                  row, "action_ensemble_LR_release", "ens_act" in decision_values
                                  and config["practical_thresholds"].get("ens_act") is not None
                                  and decision_values["ens_act"] < config["practical_thresholds"]["ens_act"])
                              if method == "LR" else None,
                              "composite_dpc_release__free": recorded_release(row, "composite_DPC_release", composite)
                              if method == "DPC" else None,
                              **{f"{key}_lr_release__free": recorded_release(row, "practical_LR_release",
                                  available and cutoff is not None and key in decision_values
                                  and decision_values[key] < cutoff, reading=key) for key, cutoff in config["practical_thresholds"].items()
                                  if method == "LR"},
                              **{f"{key}_natural_release__free": available and natural.get(
                                  key, row.get(key) is not None and np.isfinite(row[key]) and row[key] < 1.)
                                  for key in ("ope_design", "ope_cross", "lstd", "nn_fqe")
                                  if key in natural or row.get(key) is not None}})
        emit(output / name / "decisions.csv", decisions,
             fields=("unit_id__metadata", "controller__metadata", "d0_lr_release__free", "composite_dpc_release__free"))


def _write_readouts(output, table, mode, route):
    heading = (("E10 统一协议 v1 MPC 补充报告" if route == "mpc" else "E10 统一协议 v1 主分析报告")
               if mode == "production" else
               f"E10 分析演练（{mode}）。表中判定仅用于检查脚本。")
    full = [heading, "", "首页判定表", "主张 | 范围 | 判定 | 关键数字"]
    for code in (("C1.1", "C1.2", "C2.2") if route == "mpc" else PRIMARY_CODES):
        candidates = [r for r in table if r["claim"] == code and r["line"] in
                      ("main", "joint_map_main", "coverage_main", "pollution_main",
                       "sigma_main", "dose_main", "pooled_budget", "factor_summary",
                       "MPC_FNO", "MPC_partitions")]
        if not candidates:
            full.append(f"{code} | — | {UNKNOWN} | 未运行或输入未齐")
        for row in candidates:
            if code == "C1.1" and route == "primary":
                digits = f"留一数据簇 BA={row.get('cluster_holdout_ba')}；留一数据档 BA={row.get('data_design_holdout_ba')}；n={row.get('n')}"
            elif code == "C1.1":
                digits = f"留一数据簇 BA={row.get('ba')}；近最优 {row['near']}/{row['n']}"
            elif code == "C1.3" and row["line"] == "factor_summary":
                digits = f"{row['total_factors']} 个因素里 {row['passing_factors']} 个通过"
            else:
                digits = "；".join(f"{k}={row[k]}" for k in
                                  ("n", "p", "harmful", "harm_possible", "released_harm", "upper_95",
                                   "release_safe", "auc", "layer1", "layer2", "layer3") if k in row)
            full.append(f"{code} | {row['scope']} | {row['status']} | {digits}")
    full += ["", "本批结果", "详细计数、配对分母、有效性条件与区间见 claim_status.csv。",
             "", "综合来看", "仅在生产结果产生后填入与 E1–E9 的方向性对照，同时列明平台、配方、架构、"
             "保护、尺子、参照、误差与 σ 网格的差异。"]
    (output / "report.txt").write_text("\n".join(full) + "\n")
    for experiment, codes in {"A": {"C1.1", "C2.2", "C2.3", "C3.1"},
                              "B": {"C1.2", "C2.1"}, "C": {"C1.3", "C3.2"}}.items():
        lines = [heading, f"实验 {experiment}"]
        lines += [f"{r['claim']} {r['scope']} {r['line']} {r['status']}"
                  for r in table if r["claim"] in codes]
        (output / f"{experiment}_readout.txt").write_text("\n".join(lines) + "\n")
    (output / "practitioner_note.txt").write_text(
        f"{heading}\n部署规则只用有记录的状态、动作和代理；D0 无效或超过阈值时保留旧策略。\n"
        "门控通过降低需部署的优化型控制器比例避开相应失败。近乎确定性行为数据上的 FQE 必须向未覆盖动作外推。\n")


def run(input_dir, output, *, mode, route="primary", archived_input_sha256):
    if mode != "production":
        raise ValueError("The release replays production analysis")
    if output.exists() or output.is_symlink():
        raise ValueError("The rerun needs a new output directory")
    expected = {name: file_hash(input_dir / name) for name in
                ("A.csv", "B.csv", "C.csv", "analysis_config.json")}
    if archived_input_sha256 != expected:
        raise ValueError("Production analysis input files differ from the sealed intake")
    cfg = json.loads((input_dir / "analysis_config.json").read_text())
    if cfg["provenance"] != mode:
        raise ValueError("Input provenance and requested run mode disagree")
    datasets = {k: parse_rows(input_dir / f"{k}.csv") for k in "ABC"}
    for source in datasets.values():
        normalize_design_outcomes(source)
    raw_natural_rows = datasets["A"]
    datasets = {name: [row for row in rows if (row["controller"] == "MPC") == (route == "mpc")]
                for name, rows in datasets.items()}
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in datasets.items():
        export_observations(output, name, rows, cfg)
    # Include the paired LR 64-state costs when preparing the MPC supplement.
    normalize_for_risk(raw_natural_rows, cfg)
    for name in ("B", "C"):
        normalize_for_risk(datasets[name], cfg)
    if route == "mpc":
        table, extra = analyze_mpc(datasets["A"], datasets["B"], replicates=cfg["bootstrap_replicates"])
    else:
        table, extra = analyze(*(datasets[k] for k in "ABC"), threshold=cfg["d0_threshold"],
                               practical_thresholds=cfg["practical_thresholds"],
                               replicates=cfg["bootstrap_replicates"])
    table = [{**row, "provenance": mode} for row in table]
    emit(output / "claim_status.csv", table, fields=("claim", "scope", "line", "status", "valid", "reason", "provenance"))
    descriptions = descriptive_tables(raw_natural_rows, *(datasets[k] for k in "ABC"), cfg, route=route)
    for name, (rows, fields) in descriptions.items():
        emit(output / "descriptive" / f"{name}.csv", rows, fields=fields)
    emit(output / "figures_data" / "mechanism_interventions.csv", extra["mechanism_interventions"],
         fields=("platform", "backbone", "cluster_id", "response", "state", "interaction"))
    emit(output / "figures_data" / "budget_pairs.csv", extra["budget_pairs"],
         fields=("platform", "cluster_id", "backbone", "double_budget_minus_tenth_dose"))
    emit(output / "figures_data" / "natural_outcomes.csv",
         [{k: row[k] for k in ("platform", "cluster_id", "backbone", "controller", "ruler_b", "sigma")}
          for row in datasets["A"]], fields=("platform", "cluster_id", "backbone", "controller", "ruler_b", "sigma"))
    emit(output / "figures_data" / "dose_outcomes.csv",
         [{k: row.get(k) for k in ("platform", "cluster_id", "backbone", "controller", "arm", "dose", "loss_public")}
          for row in datasets["C"]], fields=("platform", "cluster_id", "backbone", "controller", "arm", "dose", "loss_public"))
    _write_readouts(output, table, mode, route)
    (output / "analysis_receipt.json").write_text(json.dumps(
        {"mode": mode, "route": route, "counts": {k: len(v) for k, v in datasets.items()},
         "claim_rows": len(table), "descriptive_rows": {k: len(v[0]) for k, v in descriptions.items()},
         "input_sha256": {name: file_hash(input_dir / name)
                          for name in ("A.csv", "B.csv", "C.csv", "analysis_config.json")},
         "analysis_source_sha256": {name: file_hash(Path(__file__).with_name(name))
                                    for name in ("report.py", "claims.py", "statistics.py", "descriptive.py")},
         "run_at": datetime.now(timezone.utc).isoformat(),
         "restore": False}, indent=2) + "\n")

