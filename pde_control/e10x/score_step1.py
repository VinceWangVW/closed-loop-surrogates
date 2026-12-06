"""Score E10X Step 1 only after verifying the entire immutable free-reading seal."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from datetime import datetime
from itertools import combinations, product
import json
import math
import os
from pathlib import Path
import re
from statistics import median
from tempfile import mkdtemp
import shutil

from scipy.stats import spearmanr

from pde_control.e10.analysis.statistics import TIE, balanced_accuracy, stratified_auc
from pde_control.e10.protocol import three_regions
from pde_control.e10x.measure_io import (
    BACKBONES, METHODS, PLATFORMS, ROOT, TIERS, checked, natural_identity, pin, read_json,
)

SPEC = Path("docs/e10x/spec.txt")
REGISTRATION = Path("docs/e10/preregistration/stage2_registration.json")
CONFIG = "docs/e10/preregistration/analysis_config.json"
PRIMARY = Path("runs/e10/production/analysis/primary")
READINGS = ("kappa", "natural_c", "D0", "PE")


def roster(tiers=TIERS):
    identities = (
        natural_identity(f"runs/e10/production/units/A/{p}/{a}/{t}/{i:02}/natural")
        for p, a, t, i in product(PLATFORMS, BACKBONES, tiers, range(8))
    )
    return {case["unit_id"]: case for case in identities}


def number(value):
    if value is None or value == "" or isinstance(value, bool):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def flag(value):
    if value in ("True", "true", True, "1"):
        return True
    if value in ("False", "false", False, "0"):
        return False
    if value in ("", None):
        return None
    raise ValueError(f"Expected an explicit outcome flag, got {value!r}")


def instant(value):
    result = datetime.fromisoformat(value)
    if result.utcoffset() is None:
        raise ValueError("Seal and diagnostic timestamps must be timezone-aware")
    return result


def cluster(identity):
    return f"{identity['platform']}/{identity['tier']}/{identity['seed_index']}"


def check_identity(row, identity, *, legacy=False):
    required = ("unit_id", "platform", "backbone", "tier", "seed_index", "cluster_id")
    if not legacy:
        required += ("architecture",)
    for key in required:
        expected = identity[key]
        actual = row[key]
        if key == "seed_index":
            actual = int(actual) if legacy else actual
        if key == "cluster_id":
            expected = cluster(identity)
            if legacy:
                if actual == identity["cluster_id"]:
                    actual = expected
        if actual != expected:
            raise ValueError(f"Identity mismatch for {identity['unit_id']}: {key}")


def pinned_json(path, checksum):
    if not isinstance(checksum, str) or re.fullmatch(r"[0-9a-f]{64}", checksum) is None:
        raise ValueError("Supply the exact lowercase SHA256 pin")
    path, observed = checked({"path": path, "sha256": checksum}, prefix=ROOT)
    return read_json(path), observed


def indexed_units(index, expected):
    records = index["units"]
    if not isinstance(records, dict) or records.keys() != expected.keys():
        raise ValueError("Index does not cover exactly the frozen roster")
    paths = [record["path"] for record in records.values()]
    if any("bytes" not in record for record in records.values()) or len(set(paths)) != len(paths):
        raise ValueError("Every indexed unit requires a distinct path and byte count")
    return records


def load_free(path, checksum):
    index, source = pinned_json(path, checksum)
    spec = pin(SPEC)
    if index["schema"] != "e10x-step1-free-seal-v1" or index["spec_sha256"] != spec["sha256"]:
        raise ValueError("Unexpected Step 1 free seal or E10X specification")
    sealed_at = instant(index["sealed_at_utc"])
    order = roster()
    readings = {}
    shared_inputs = None
    for unit_id, record in indexed_units(index, order).items():
        item, _ = checked(record, prefix=ROOT)
        free = read_json(item)
        if free["schema"] != "e10x-free-measurement-v1":
            raise ValueError(f"Unexpected free measurement schema: {unit_id}")
        check_identity(free, order[unit_id])
        source_pins = free["inputs"]
        authority_pins = {name: source_pins[name] for name in ("text_spec", "spec", "roster")}
        if shared_inputs is None:
            shared_inputs = authority_pins
            machine, _ = checked(shared_inputs["spec"])
            source_roster, _ = checked(shared_inputs["roster"], prefix=ROOT)
            if (shared_inputs["text_spec"] != spec or machine != Path("docs/e10x/spec.json")
                    or shared_inputs["spec"]["sha256"] != index["machine_spec_sha256"]
                    or shared_inputs["roster"]["sha256"] != index["roster_sha256"]):
                raise ValueError("Free seal differs from the frozen E10X input sources")
            machine_body, roster_body = read_json(machine), read_json(source_roster)
            registration = pin(REGISTRATION)
            if (machine_body.get("text_spec") != spec or roster_body.get("spec") != spec
                    or roster_body.get("machine_spec") != shared_inputs["spec"]
                    or roster_body.get("e10_registration") != registration
                    or machine_body["e10_registration_sha256"] != registration["sha256"]
                    or roster_body["units"].keys() != order.keys()):
                raise ValueError("Frozen E10X sources do not cover exactly the original registered cohort")
        elif authority_pins != shared_inputs:
            raise ValueError(f"Free readout changes frozen input provenance: {unit_id}")
        method_rows = free["policies"]
        eligible = free["eligibility"]["eligible"]
        kappa = number(free["kappa"]["value"])
        relative_se = number(free["kappa"]["denominator_relative_se"])
        if (instant(free["created_at_utc"]) > sealed_at or free["information"] != "free"
                or type(eligible) is not bool or set(method_rows) != set(METHODS)
                or number(free["sigma"]) is None or free["sigma"] < 0
                or (eligible and (free["original_d0_status"] != "complete"
                                  or free["kappa"]["defined"] is not True or kappa is None
                                  or relative_se is None or not 0 <= relative_se <= .3))
                or eligible != (free["eligibility"].get("reason") is None)):
            raise ValueError(f"Inconsistent eligibility or seal time: {unit_id}")
        expected = (kappa >= .31) if eligible else None
        if free["dpc_near_prediction"] is not expected:
            raise ValueError(f"Incorrect frozen κ threshold or abstention: {unit_id}")
        for method in METHODS:
            policy = method_rows[method]
            rho = number(policy["rho"])
            release = eligible and rho is not None and rho < 1
            if (policy["release"] is not release or policy["information"] != "free"
                    or policy["decision"] != ("release" if release else "retain_old")
                    or (rho is not None) != (policy["status"] == "complete")):
                raise ValueError(f"Incorrect ρ release decision: {unit_id}/{method}")
        readings[unit_id] = free
    if sum(row["sigma"] == 0 for row in readings.values()) != 96:
        raise ValueError("Expected exactly 96 original σ=0 models")
    return readings, index, source, spec


def load_truth(path, checksum, free, seal, seal_source):
    index, source = pinned_json(path, checksum)
    if (index["schema"] != "e10x-step1-truth-index-v1"
            or index["free_seal_sha256"] != seal_source["sha256"]):
        raise ValueError("Truth index does not bind the full free seal")
    sealed_at = instant(seal["sealed_at_utc"])
    truths = {}
    for unit_id, record in indexed_units(index, free).items():
        item, _ = checked(record, prefix=ROOT)
        truth = read_json(item)
        check_identity(truth, free[unit_id])
        if (truth["schema"] != "e10x-truth-diagnostic-v1" or truth["information"] != "truth"
                or number(truth["sigma"]) != number(free[unit_id]["sigma"])
                or instant(truth["created_at_utc"]) < sealed_at
                or truth["global_seal"] != seal_source):
            raise ValueError(f"Unexpected truth diagnostic or preseal time: {unit_id}")
        link = truth["free_readout"]
        expected = seal["units"][unit_id]
        if any(link.get(k) != expected[k] for k in ("path", "sha256")):
            raise ValueError(f"Truth diagnostic uses a different measurement: {unit_id}")
        for field in ("corrected_c", "baseline_c", "truth_response_selfcheck"):
            diag = truth[field]
            finite, total = diag["finite"], diag["total"]
            if (diag["information"] != "truth" or type(finite) is not int or type(total) is not int
                    or not 0 <= finite <= total
                    or bool(finite) != (number(diag["value"]) is not None)):
                raise ValueError(f"Malformed {field} diagnostic summary: {unit_id}")
        truths[unit_id] = truth
    return truths, source


def formal_inputs(names):
    """Bind the immutable primary analysis inputs in the local public release."""
    from pde_control.release.replay import e10_inputs

    csv_paths, config, evidence = e10_inputs("e10")
    selected = (*names, "analysis_config.json")
    return {name: csv_paths[name] for name in selected}, config, evidence


def original_a(path, identities):
    rows = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            method, identity = row["controller"], row["unit_id"]
            if method in {"PESS", "PESS_LOW", "PESS_HIGH"}:
                continue
            if method not in METHODS or row["arm"] != "natural":
                raise ValueError("Original primary A evidence contains an unexpected controller or arm")
            check_identity(row, identities[identity], legacy=True)
            key = identity, method
            if key in rows or number(row["sigma"]) != number(identities[identity]["sigma"]):
                raise ValueError(f"Duplicate row or excitation mismatch in original A: {key}")
            rows[key] = row
    if rows.keys() != {(unit_id, method) for unit_id in identities for method in METHODS}:
        raise ValueError("Expected exactly two formal natural A controller rows per model")
    return rows


def prediction_fields(row, config):
    natural_c = number(row["c"])
    d0 = number(row["D0"]) if row["D0_status"] == "complete" else None
    pe = number(row["PE"]) if row["PE_status"] == "complete" else None
    return {"natural_c": natural_c, "D0": d0, "PE": pe}, {
        "natural_c": None if natural_c is None else natural_c >= .31,
        "D0": None if d0 is None else d0 < config["d0_threshold"],
        "PE": None if pe is None else -pe < config["practical_thresholds"]["PE"],
    }


def build_models(free, truths, old, config):
    models = []
    for unit_id, readout in free.items():
        truth = truths[unit_id]
        eligible = readout["eligibility"]["eligible"]
        kappa = number(readout["kappa"]["value"])
        design = old[unit_id, "DPC"]
        available, predictions = prediction_fields(design, config)
        models.append({
            **{key: readout[key] for key in ("unit_id", "platform", "backbone", "architecture", "tier",
                                              "cluster_id", "seed_index", "sigma")},
            "eligible__free": eligible, "abstention_reason__free": readout["eligibility"].get("reason"),
            "original_d0_status__free": readout["original_d0_status"],
            "response_failure__free": readout.get("response_failure"),
            "kappa__free": kappa, "kappa_relative_se__free": number(readout["kappa"]["denominator_relative_se"]),
            "dpc_near_prediction__free": readout["dpc_near_prediction"],
            "corrected_c__truth": number(truth["corrected_c"]["value"]),
            "corrected_c_queries_finite__truth": truth["corrected_c"]["finite"],
            "corrected_c_queries_total__truth": truth["corrected_c"]["total"],
            "baseline_diagnostic_c__truth": number(truth["baseline_c"]["value"]),
            "natural_c__truth": available["natural_c"],
            "truth_response_c__truth": number(truth["truth_response_selfcheck"]["value"]),
            "truth_response_max_absolute_error__truth": number(truth["truth_response_selfcheck"]["max_absolute_error"]),
            "p1_relative_action_response_error__truth": number(truth.get("p1_relative_action_response_error__truth")),
            "p1_relative_data_only_action_response_error__truth": number(
                truth.get("p1_relative_data_only_action_response_error__truth")),
            "p1_original_same_data_ls_action_error__truth": number(design.get("same_data_ls_action_error")),
            "D0__free": available["D0"], "PE__free": available["PE"],
            **{f"{name}_near_prediction{'__truth' if name == 'natural_c' else '__free'}": value
               for name, value in predictions.items()},
            **{f"{method.lower()}_{field}__free": readout["policies"][method][field]
               for method in METHODS for field in ("rho", "release", "status")},
            **{f"{method.lower()}_{field}__truth": old_flag_or_value(old[unit_id, method], field)
               for method in METHODS for field in ("ruler_b", "harmful", "design_failed", "loss_public")},
        })
    return models


def old_flag_or_value(row, field):
    if field in ("harmful", "design_failed"):
        return flag(row[field])
    if field == "loss_public":
        return number(row[field])
    return row[field] or None


def proportion(k, n):
    return k / n if n else None


def grouped(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[name] for name in key)].append(row)
    return groups


def corrected_table(models):
    rows = []
    for key in (("platform", "backbone", "tier"), ("platform", "tier")):
        for identity, group in grouped(models, key).items():
            finite = [row["corrected_c__truth"] for row in group if row["corrected_c__truth"] is not None]
            hit = sum(.8 <= value <= 1.2 for value in finite)
            pooled = len(key) == 2
            if len(group) != (24 if pooled else 8):
                raise ValueError(f"Unexpected preregistered cell size: {identity}")
            rows.append({"platform": identity[0], "backbone": "ALL", "tier": identity[-1],
                         **dict(zip(key, identity)), "n_registered": len(group), "n_finite__truth": len(finite),
                         "n_abstained__free": sum(not row["eligible__free"] for row in group),
                         "median_c__truth": median(finite) if finite else None, "n_inside__truth": hit,
                         "fraction_inside_finite__truth": proportion(hit, len(finite)),
                         "fraction_inside_registered__truth": proportion(hit, len(group)),
                         "passes_75pct__truth": hit >= 18 if pooled else None})
    return rows


def reading(row, name):
    if name == "kappa":
        return row["kappa__free"] if row["eligible__free"] else None
    return row[name + ("__truth" if name == "natural_c" else "__free")]


def predicted(row, name):
    if name == "kappa":
        return row["dpc_near_prediction__free"]
    return row[name + "_near_prediction" + ("__truth" if name == "natural_c" else "__free")]


def order_accuracy(known, metric):
    opportunity = scored = ties = correct = 0
    for cluster_rows in grouped(known, ("cluster_id",)).values():
        for a, b in combinations(cluster_rows, 2):
            left = three_regions(a["dpc_ruler_b__truth"])
            right = three_regions(b["dpc_ruler_b__truth"])
            if left == right:
                continue
            opportunity += 1
            x, y = reading(a, metric), reading(b, metric)
            if x is None or y is None:
                continue
            scored += 1
            if abs(x - y) < TIE:
                ties += 1
            elif ((x < y) if metric == "D0" else (x > y)) == (left > right):
                correct += 1
    return {"discordant_pairs__truth": opportunity, "scored_pairs__truth": scored,
            "missing_pairs__truth": opportunity - scored, "tied_pairs__truth": ties,
            "correctly_ranked_pairs__truth": correct, "pair_accuracy__truth": proportion(correct + .5 * ties, scored)}


def prediction_table(models):
    rows = []
    for platform in PLATFORMS:
        group = [row for row in models if row["platform"] == platform]
        comparison = [(reading(row, "kappa"), reading(row, "natural_c")) for row in group]
        pairs = [(x, y) for x, y in comparison if x is not None and y is not None]
        x, y = zip(*pairs) if pairs else ((), ())
        rho = number(spearmanr(x, y).statistic) if len(set(x)) > 1 and len(set(y)) > 1 else None
        close = sum(abs(left - right) <= .1 for left, right in pairs)
        known = [row for row in group if row["dpc_ruler_b__truth"] is not None]
        common = [row for row in known if all(reading(row, name) is not None for name in READINGS)]
        y_full = [row["dpc_ruler_b__truth"] == "near_optimal" for row in known]
        y_common = [row["dpc_ruler_b__truth"] == "near_optimal" for row in common]
        for metric in READINGS:
            rows.append({"platform": platform, "reading": metric, "n_registered": len(group),
                         "n_m1_design_failures__truth": sum(row["dpc_design_failed__truth"] is True for row in group),
                         "n_outcomes__truth": len(known), "n_near__truth": sum(y_full),
                         "n_common__truth": len(common), "n_near_common__truth": sum(y_common),
                         "n_score_available__truth": sum(reading(row, metric) is not None for row in known),
                         "balanced_accuracy__truth": balanced_accuracy(y_full, [bool(predicted(row, metric)) for row in known]),
                         "balanced_accuracy_common__truth": balanced_accuracy(y_common, [bool(predicted(row, metric)) for row in common]),
                         "kappa_c_pairs__truth": len(pairs) if metric == "kappa" else None,
                         "kappa_c_spearman__truth": rho if metric == "kappa" else None,
                         "kappa_c_absolute_gap_le_0_1__truth": close if metric == "kappa" else None,
                         "kappa_c_absolute_gap_le_0_1_fraction__truth": proportion(close, len(pairs)) if metric == "kappa" else None,
                         **order_accuracy(known, metric)})
    return rows


def release_table(models, old, config):
    rows = []
    for platform, method in product((*PLATFORMS, "ALL"), METHODS):
        group = [row for row in models if row["sigma"] > 0 and platform in ("ALL", row["platform"])]
        all_old = [old[row["unit_id"], method] for row in group]
        candidates = [(row, prior) for row, prior in zip(group, all_old)
                      if flag(prior["design_failed"]) is False and flag(prior["harmful"]) is not None]
        for gate in ("rho", "original_D0", "original_ope_design"):
            outcomes = []
            for row, prior in candidates:
                if gate == "rho":
                    score = number(row[f"{method.lower()}_rho__free"]) if row["eligible__free"] else None
                    release = row[f"{method.lower()}_release__free"]
                else:
                    field, limit = ("D0", config["d0_threshold"]) if gate == "original_D0" else ("ope_design", 1.)
                    score = number(prior[field]) if prior[field + "_status"] == "complete" else None
                    release = score is not None and score < limit
                outcomes.append((flag(prior["harmful"]), release, score is not None))
            harmed = sum(harmful for harmful, _, _ in outcomes)
            harmed_released = sum(harmful and release for harmful, release, _ in outcomes)
            safe = len(outcomes) - harmed
            safe_released = sum(not harmful and release for harmful, release, _ in outcomes)
            rows.append({"platform": platform, "method": method, "gate": gate, "n_sigma_positive": len(group),
                         "n_common__truth": len(outcomes), "n_harmful__truth": harmed, "n_safe__truth": safe,
                         "n_m1_failures_excluded__truth": sum(flag(row["design_failed"]) is True for row in all_old),
                         "n_other_excluded__truth": len(group) - len(outcomes)
                         - sum(flag(row["design_failed"]) is True for row in all_old),
                         "n_gate_scores_unavailable__free": sum(not valid for _, _, valid in outcomes),
                         "n_harmful_released__truth": harmed_released, "n_safe_released__truth": safe_released,
                         "harmful_release_fraction__truth": proportion(harmed_released, harmed),
                         "safe_release_fraction__truth": proportion(safe_released, safe)})
    return rows


def auc_table(models):
    rows = []
    for platform, method, name in product((*PLATFORMS, "ALL"), METHODS, ("kappa", "rho")):
        group = [row for row in models if platform in ("ALL", row["platform"])]
        candidates = []
        for row in group:
            value = (reading(row, "kappa") if name == "kappa" else
                     number(row[f"{method.lower()}_rho__free"]) if row["eligible__free"] else None)
            harmful, failed = (row[f"{method.lower()}_{field}__truth"] for field in ("harmful", "design_failed"))
            if value is None or harmful is None or failed is not False:
                continue
            candidates.append({**row, "score": -value if name == "kappa" else value, "harmful": harmful})
        stats = stratified_auc(candidates, "score")
        rows.append({"platform": platform, "method": method, "reading": name, "n_registered": len(group),
                     "n_scored__truth": len(candidates), "n_harmful_scored__truth": sum(r["harmful"] for r in candidates),
                     **{key + "__truth": value for key, value in stats.items()}})
    return rows


def display(value):
    return "未定义" if value is None else f"{value:.3f}"


def describe(models, tables, exceptions):
    corrected, predictions, releases, aucs = tables
    pooled = [row for row in corrected if row["backbone"] == "ALL"]
    kappa = [row for row in predictions if row["reading"] == "kappa"]
    lines = [
        "E10X 动作响应去偏｜第一步探索读出",
        "复用已见过 E10 结局的原数据与模型。本批为探索，未训练代理，也未新增种子。",
        "全量 576 个逐模型真值无关读数和门控决定封存之后，才读取正式 A 结局与修正代理真值诊断。",
        "",
        "A　修正一步模型对真响应的 c_truth",
        f"平台×数据档 24 格有 {sum(r['passes_75pct__truth'] for r in pooled)}/24 达标，每格区间内至少 18/24。",
        "每格有限诊断比例及区间内/有限、区间内/登记数均在 A_corrected_c.csv。",
    ]
    selfchecks = [r["truth_response_max_absolute_error__truth"] for r in models
                  if r["truth_response_max_absolute_error__truth"] is not None]
    lines.append(f"以真响应代 G 的自检覆盖 {len(selfchecks)}/576，逐查询最大 |c−1| 为 "
                 + (f"{max(selfchecks):.3g}。" if selfchecks else "未定义。"))
    for tier, reference in (("LOG2", .016), ("LOG3", .0026), ("LOG4", .0010)):
        p1 = [r for r in models if r["platform"] == "P1" and r["tier"] == tier]
        err = [r["p1_relative_action_response_error__truth"] for r in p1
               if r["p1_relative_action_response_error__truth"] is not None]
        ls = [r["p1_relative_data_only_action_response_error__truth"] for r in p1
              if r["p1_relative_data_only_action_response_error__truth"] is not None]
        old_ls = [r["p1_original_same_data_ls_action_error__truth"] for r in p1
                  if r["p1_original_same_data_ls_action_error__truth"] is not None]
        g_value = f"{median(err):.3%}" if err else "未定义"
        ls_value = f"{median(ls):.3%}" if ls else "未定义"
        old_ls_value = f"{median(old_ls):.3%}" if old_ls else "未定义"
        lines.append(f"P1 {tier} 的 G 相对误差中位数 {g_value}（{len(err)}/24），"
                     f"E10X 纯数据对照为 {ls_value}（{len(ls)}/24），"
                     f"原 E10 同数据闭式 LS 为 {old_ls_value}（{len(old_ls)}/24），历史参考量级约 {reference:.2%}。")
    hits = sum(r["balanced_accuracy__truth"] is not None and r["balanced_accuracy__truth"] >= .8 for r in kappa)
    lines += ["", "B　κ 预测原自然策略的 DPC 近最优",
              f"固定 κ≥0.31 的 BA 有 {hits}/4 个平台达到 0.8。"]
    for row in kappa:
        lines.append(f"{row['platform']} BA {display(row['balanced_accuracy__truth'])}"
                     f"（{row['n_near__truth']}/{row['n_outcomes__truth']} 真近优），"
                     f"κ–c Spearman {display(row['kappa_c_spearman__truth'])}，"
                     f"|κ−c|≤0.1 {row['kappa_c_absolute_gap_le_0_1__truth']}/{row['kappa_c_pairs__truth']}。")
    lines += ["", "C　σ>0 的策略放行", f"σ=0 按 96 个模型检查弃权，例外 {len(exceptions)} 个。"]
    for row in releases:
        if row["platform"] == "ALL":
            lines.append(f"{row['method']} {row['gate']} 有害放行 {row['n_harmful_released__truth']}/{row['n_harmful__truth']}，"
                         f"安全放行 {row['n_safe_released__truth']}/{row['n_safe__truth']}。")
    lines += ["", "D　以原 C2.2 层、层内正负配对数加权的 AUC"]
    for row in aucs:
        if row["platform"] == "ALL":
            lines.append(f"{row['method']} {row['reading']} AUC {display(row['auc__truth'])}，"
                         f"{row['n_pairs__truth']} 个层内正负对，{row['mixed_layers__truth']} 个混合层。")
    lines += ["", "逐模型字段 __truth 表示使用真系统或 E10 正式结局；__free 表示读数或决定本身无真值。",
              "门控无效按保留旧。主要 BA 对弃权/缺分按非近优并另列有效共同子集，排序缺分退出，"
              "同分半分。DPC 的原 D0 为同阈值对照。AUC 排除失败设计和无效分数。",
              "以上仅用于判断确认性复核价值。第二步的新设计、配对重估与 B 的真响应参照另行报告。"]
    return "\n".join(lines) + "\n"


def write_csv(path, rows, *, fields=None):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields if fields is not None else tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def publish(out, tables, report, receipt):
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise ValueError(f"Use a new regular score directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=".score-", dir=out.parent))
    try:
        for name, (rows, fields) in tables.items():
            write_csv(staging / name, rows, fields=fields)
        (staging / "report.txt").write_text(report, encoding="utf-8")
        from pde_control.records import file_hash
        receipt["outputs"] = {path.name: {"bytes": path.stat().st_size, "sha256": file_hash(path)}
                              for path in sorted(staging.iterdir())}
        (staging / "score_receipt.json").write_text(
            json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        os.rename(staging, out)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return out / "score_receipt.json"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seal", required=True)
    parser.add_argument("--seal-sha256", required=True)
    parser.add_argument("--truth-index", required=True)
    parser.add_argument("--truth-index-sha256", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    free, seal, seal_source, spec = load_free(args.seal, args.seal_sha256)
    paths, config, original = formal_inputs(("A.csv",))
    truths, truth_source = load_truth(args.truth_index, args.truth_index_sha256, free, seal, seal_source)
    old = original_a(paths["A.csv"], free)
    models = build_models(free, truths, old, config)
    tables = corrected_table(models), prediction_table(models), release_table(models, old, config), auc_table(models)
    exception_fields = ("unit_id", "platform", "backbone", "tier", "cluster_id", "sigma",
                        "eligible__free", "kappa__free", "kappa_relative_se__free",
                        "lr_release__free", "dpc_release__free")
    exceptions = [{key: row[key] for key in exception_fields}
                  for row in models if row["sigma"] == 0 and row["eligible__free"]]
    outputs = {name: (rows, None) for name, rows in zip(
        ("A_corrected_c.csv", "B_prediction.csv", "C_release.csv", "D_stratified_auc.csv", "models.csv"),
        (*tables, models), strict=True)}
    outputs["sigma0_exceptions.csv"] = exceptions, exception_fields
    receipt = {"schema": "e10x-step1-score-receipt-v1", "mode": "exploratory",
               "models": len(models), "spec": spec, "free_seal": seal_source,
               "truth_index": truth_source, "original_E10_primary": original}
    print(publish(args.out, outputs, describe(models, tables, exceptions), receipt))


if __name__ == "__main__":
    main()
