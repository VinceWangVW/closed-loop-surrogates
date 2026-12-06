"""Pair sealed E10X Step 2 evaluations with the registered natural and B endpoints."""

from argparse import ArgumentParser
import csv
from statistics import median

from pde_control.e10.analysis.statistics import TIE
from pde_control.e10.protocol import three_regions
from pde_control.e10x.score_step1 import (
    METHODS, ROOT, check_identity, checked, display, flag, formal_inputs, grouped, instant,
    load_free, number, original_a, pinned_json, publish, read_json, roster,
)

TIERS = ("LOG3", "LOG2", "LOG4", "EP3")
PROTECTIONS = ("protected", "unprotected")
OUTCOME_FIELDS = ("ruler_b", "loss_public", "harmful")


def evaluations(path, checksum, seal, seal_source, free):
    index, source = pinned_json(path, checksum)
    if (index["schema"] != "e10x-step2-evaluation-index-v1"
            or index["free_seal_sha256"] != seal_source["sha256"]):
        raise ValueError("Step 2 evaluations must bind the complete Step 1 free seal")
    identities = roster(TIERS)
    if index["units"].keys() != identities.keys():
        raise ValueError("Expected exactly 384 Step 2 natural models")
    records = {}
    paths = set()
    free_sealed_at = instant(seal["sealed_at_utc"])
    for uid, methods in index["units"].items():
        if methods.keys() != set(METHODS):
            raise ValueError(f"Expected both Step 2 controllers: {uid}")
        for method, record in methods.items():
            if "bytes" not in record or record["path"] in paths:
                raise ValueError(f"Step 2 endpoints require distinct byte-counted pins: {uid}/{method}")
            paths.add(record["path"])
            evaluation = read_json(checked(record, prefix=ROOT / "step2")[0])
            check_identity(evaluation, identities[uid])
            design_at, rho_at, start_at, end_at = (instant(evaluation[field]) for field in
                ("design_at_utc", "rho_sealed_at_utc", "evaluation_started_at_utc", "evaluated_at_utc"))
            if (evaluation["schema"] != "e10x-step2-evaluation-v1" or evaluation["information"] != "truth"
                    or evaluation["method"] != method
                    or free_sealed_at > design_at or not design_at < rho_at < start_at <= end_at
                    or number(evaluation["sigma"]) != number(free[uid]["sigma"])
                    or evaluation["eligible"] is not free[uid]["eligibility"]["eligible"]):
                raise ValueError(f"Unexpected Step 2 transcript, eligibility, or chronology: {uid}/{method}")
            redesign_path, _ = checked(evaluation["inputs"]["redesign"], prefix=ROOT / "step2")
            redesign = read_json(redesign_path)
            expected = seal["units"][uid]
            measure = redesign["binding"]["measure"]
            gain_path, _ = checked(evaluation["design"], prefix=ROOT / "step2")
            gain = read_json(gain_path)
            if (redesign["schema"] != "e10x-step2-redesign-v1" or gain["schema"] != "e10x-step2-gain-v1"
                    or redesign["unit_id"] != uid or redesign["method"] != method
                    or any(measure.get(k) != expected[k] for k in ("path", "sha256"))
                    or redesign["gain"] != evaluation["design"] or evaluation["inputs"]["gain"] != evaluation["design"]
                    or gain["binding"] != redesign["binding"]
                    or gain["metadata"]["unit_id"] != uid or gain["method"] != method
                    or any(evaluation[k] != redesign[k] for k in
                           ("design_at_utc", "rho_sealed_at_utc", "eligible", "rho", "rho_status", "rho_release"))):
                raise ValueError(f"Step 2 used a different sealed response, redesign or gain: {uid}/{method}")
            outcome = evaluation["outcome"]
            status = ("abstained" if not evaluation["eligible"] else
                      "design_failed" if outcome["design_failed"] else "evaluated")
            if (evaluation["status"] != status or outcome["public_initial_count"] != 256
                    or (status != "evaluated" and (outcome["ruler_b"], outcome["loss_public"], outcome["harmful"]) !=
                        ("old_policy_tie", 1., False))):
                raise ValueError(f"Unexpected Step 2 endpoint definition or fallback: {uid}/{method}")
            records[uid, method] = evaluation
    return records, source


def outcome(endpoint, method, protection):
    """Retain E10's single LR gain and distinguish an unresolved raw DPC endpoint."""
    status = flag(endpoint["design_failed"])
    raw = protection == "unprotected"
    label = endpoint.get("ruler_b_unprotected" if raw else "ruler_b") or None
    loss = number(endpoint.get("loss_public_unprotected" if raw else "loss_public"))
    source = (endpoint.get("unprotected_source") or "unprotected") if raw else "protected"
    if raw and label is None:
        if status is True:
            return ("old_policy_tie", 1., False), "m1_old_fallback"
        if method != "LR":
            return (None, None, None), "raw_design_unavailable"
        label = endpoint["ruler_b"] or None
        loss = number(endpoint["loss_public"])
        source = "same_lr_gain"
    three_regions(label)
    harmful = (None if label is None else label == "harmful") if raw else flag(endpoint["harmful"])
    return (label, loss, harmful), source


def change(before, after):
    if before is None or after is None:
        return None
    if after < before - TIE:
        return "improved"
    if after > before + TIE:
        return "worsened"
    return "tie"


def make_pairs(free, old, new):
    pairs = []
    for identity, method in new:
        prior = old[identity, method]
        evaluation = new[identity, method]
        for protection in PROTECTIONS:
            a, old_source = outcome(prior, method, protection)
            b, new_source = outcome(evaluation["outcome"], method, protection)
            a_harm, b_harm = a[-1], b[-1]
            pairs.append({
                **{key: free[identity][key] for key in
                   ("unit_id", "platform", "backbone", "tier", "cluster_id", "seed_index", "sigma")},
                "method": method, "protection": protection,
                "old_endpoint_source": old_source, "new_endpoint_source": new_source,
                "redesign_status": evaluation["status"], "rho__free": number(evaluation["rho"]),
                "rho_release__free": evaluation["rho_release"],
                "rho_gated_loss_public__truth": number(evaluation["rho_gated_outcome"]["loss_public"]),
                "rho_gated_harmful__truth": evaluation["rho_gated_outcome"]["harmful"],
                **{f"old_{key}__truth": value for key, value in zip(OUTCOME_FIELDS, a)},
                **{f"new_{key}__truth": value for key, value in zip(OUTCOME_FIELDS, b)},
                "loss_change__truth": change(a[1], b[1]),
                "newly_harmful__truth": None if a_harm is None or b_harm is None else (not a_harm and b_harm),
            })
    return pairs


def summaries(rows):
    summaries = []
    for dimensions in (("platform", "backbone", "tier", "method", "protection"), ("method", "protection")):
        for key, group in grouped(rows, dimensions).items():
            row = {"platform": "ALL", "backbone": "ALL", "tier": "ALL", **dict(zip(dimensions, key))}
            paired = [entry for entry in group if entry["loss_change__truth"] is not None]
            row.update(n_registered=len(group), n_paired_loss__truth=len(paired),
                       n_paired_harm__truth=sum(r["newly_harmful__truth"] is not None for r in group))
            for prefix in ("old", "new"):
                regions = [three_regions(r[f"{prefix}_ruler_b__truth"]) for r in group]
                row.update({f"{prefix}_{name}__truth": regions.count(i) for i, name in
                            enumerate(("harmful", "safe_suboptimal_or_old_tie", "near_optimal"))})
                row[f"{prefix}_missing_region__truth"] = regions.count(None)
                losses = [r[f"{prefix}_loss_public__truth"] for r in paired]
                row[f"{prefix}_paired_loss_median__truth"] = median(losses) if losses else None
            row.update({f"{category}__truth": sum(r["loss_change__truth"] == category for r in group)
                        for category in ("improved", "worsened", "tie")})
            row["newly_harmful__truth"] = sum(r["newly_harmful__truth"] is True for r in group)
            row["abstained__free"] = sum(r["redesign_status"] == "abstained" for r in group)
            row["design_failed__truth"] = sum(r["redesign_status"] == "design_failed" for r in group)
            summaries.append(row)
    return summaries


def rescued_cells(rows):
    cells = []
    groups = grouped([r for r in rows if (r["method"], r["protection"]) == ("DPC", "protected")],
                     ("platform", "backbone", "tier"))
    for key, group in groups.items():
        if len(group) != 8:
            raise ValueError(f"Expected eight paired natural models in DPC cell {key}")
        near = {prefix: sum(r[f"{prefix}_ruler_b__truth"] == "near_optimal" for r in group)
                for prefix in ("old", "new")}
        known = all(r[f"{prefix}_ruler_b__truth"] is not None for r in group for prefix in ("old", "new"))
        cells.append({"platform": key[0], "backbone": key[1], "tier": key[2], "n_registered": len(group),
                      "original_below_6__truth": near["old"] < 6 if known else None,
                      "old_near__truth": near["old"], "new_near__truth": near["new"],
                      "rescued__truth": near["old"] < 6 <= near["new"] if known else None,
                      "newly_harmful__truth": sum(r["newly_harmful__truth"] is True for r in group)})
    return cells


def b_comparison(path, originals, pairs):
    keys = ("platform", "backbone", "tier", "seed_index", "cluster_id", "controller")
    retained = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["arm"] not in ("natural", "repair_response") or row["controller"] not in METHODS:
                continue
            identity = tuple(row[key] for key in keys) + (row["arm"],)
            if identity in retained:
                raise ValueError(f"Duplicate formal B comparison cell: {identity}")
            retained[identity] = row
    comparisons = []
    new = {(r["unit_id"], r["method"], r["protection"]): r for r in pairs}
    for identity, natural in retained.items():
        if natural["arm"] != "natural":
            continue
        uid, method = natural["unit_id"], natural["controller"]
        original = originals[uid, method]
        repair = retained.get((*identity[:-1], "repair_response"))
        if repair is None:
            raise ValueError(f"Missing original B repair_response for selected natural cluster {identity}")
        for protection in PROTECTIONS:
            base, _ = outcome(natural, method, protection)
            if base != outcome(original, method, protection)[0]:
                raise ValueError(f"Original B links a different natural endpoint: {identity}")
            target, source = outcome(repair, method, protection)
            corrected = new.get((uid, method, protection))
            comparisons.append({
                "unit_id": uid, "repair_response_unit_id": repair["unit_id"],
                **{key: natural[key] for key in keys if key != "controller"},
                "method": method, "protection": protection,
                "matching_e10x_assignment": corrected is not None,
                "missing_pair_reason": None if corrected is not None else "outside_E10X_registered_subset",
                "repair_response_endpoint_source": source,
                "b_endpoint_defined__truth": target[0] is not None,
                "e10x_endpoint_defined__truth": corrected is not None and corrected["new_ruler_b__truth"] is not None,
                **{f"natural_{field}__truth": value for field, value in zip(OUTCOME_FIELDS, base)},
                **{f"b_repair_response_{field}__truth": value for field, value in zip(OUTCOME_FIELDS, target)},
                **{f"e10x_{field}__truth": corrected[f"new_{field}__truth"] if corrected is not None else None
                   for field in OUTCOME_FIELDS},
            })
    if any((*identity[:-1], "natural") not in retained for identity, row in retained.items()
           if row["arm"] == "repair_response"):
        raise ValueError("At least one original B response-repair lacks its linked natural unit")
    return comparisons


def report(summary, rescued, b_pairs):
    eligible = sum(r["original_below_6__truth"] is True for r in rescued)
    changed = sum(r["rescued__truth"] is True for r in rescued)
    b_units = {r["unit_id"] for r in b_pairs}
    matched = {r["unit_id"] for r in b_pairs if r["matching_e10x_assignment"]}
    lines = ["E10X 动作响应去偏｜第二步探索配对",
             "比较同一自然模型的原控制器和修正模型重设计控制器，复用 256 个真系统初值。",
             "本批复用已见过结局的 E10 数据与模型。只做探索描述。",
             "",
             f"保护下 DPC 原先不足 6/8 近优的格子有 {eligible}/{len(rescued)} 个，其中 {changed} 个达到 6/8。",
             f"近优状态未齐的格子 {sum(r['rescued__truth'] is None for r in rescued)} 个。",
             f"B 真值版只修动作响应来自冻结选择的 {len(b_units)}/64 簇，匹配 {len(matched)}，未匹配"
             f" {len(b_units) - len(matched)}。两种干预均与原自然同簇端点配对，B 比较限于这些簇。", ""]
    for row in summary:
        if row["platform"] == "ALL":
            lines.append(f"{row['method']} {row['protection']}，公共损失中位数 "
                         f"{display(row['old_paired_loss_median__truth'])} → {display(row['new_paired_loss_median__truth'])}，"
                         f"改善 {row['improved__truth']}，变差 {row['worsened__truth']}，平局 {row['tie__truth']}"
                         f"（{row['n_paired_loss__truth']}/{row['n_registered']} 对）；新增有害 "
                         f"{row['newly_harmful__truth']}/{row['n_paired_harm__truth']}。")
    lines += ["", "LR 无独立未保护增益，沿用同一端点。失败与弃权落到旧控。缺失的未保护 DPC 端点"
              "保留缺失；改善/变差用双方公共损失齐全样本。门控部署端点与设计本身的效果分别列在逐模型表。"]
    return "\n".join(lines) + "\n"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seal", required=True)
    parser.add_argument("--seal-sha256", required=True)
    parser.add_argument("--score1", required=True)
    parser.add_argument("--score1-sha256", required=True)
    parser.add_argument("--evaluation-index", required=True)
    parser.add_argument("--evaluation-index-sha256", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    free, seal, seal_source, spec = load_free(args.seal, args.seal_sha256)
    from pathlib import Path
    from pde_control.records import file_hash

    score1_path = Path(args.score1)
    if (not score1_path.is_file() or score1_path.is_symlink()
            or file_hash(score1_path) != args.score1_sha256):
        raise ValueError("Step 1 receipt differs from the pinned replay output")
    score1 = read_json(score1_path)
    score1_source = {"path": "step1/score_receipt.json", "sha256": args.score1_sha256,
                     "bytes": score1_path.stat().st_size}
    if (score1["schema"] != "e10x-step1-score-receipt-v1" or score1["free_seal"] != seal_source
            or score1["spec"] != spec or score1["models"] != len(free)):
        raise ValueError("Step 2 requires a completed Step 1 score against the same seal")
    paths, _, original = formal_inputs(("A.csv", "B.csv"))
    first_original = score1["original_E10_primary"]
    if (any(original[k] != first_original[k] for k in ("registration", "report", "configuration"))
            or original["intake"]["attempt_id"] != first_original["intake"]["attempt_id"]
            or any(original["intake"]["outputs"].get(k) != v
                   for k, v in first_original["intake"]["outputs"].items())):
        raise ValueError("Step 1 and Step 2 require the same original E10 analysis and registration")
    old = original_a(paths["A.csv"], free)
    actual, index = evaluations(args.evaluation_index, args.evaluation_index_sha256, seal, seal_source, free)
    pairs = make_pairs(free, old, actual)
    summary, rescued, b_pairs = summaries(pairs), rescued_cells(pairs), b_comparison(paths["B.csv"], old, pairs)
    outputs = {"paired_models.csv": (pairs, None), "paired_summary.csv": (summary, None),
               "rescued_dpc_cells.csv": (rescued, None), "b_response_repair_comparison.csv": (b_pairs, None)}
    receipt = {"schema": "e10x-step2-score-receipt-v1", "mode": "exploratory",
               "models": len(actual) // len(METHODS), "spec": spec, "step1_score": score1_source,
               "free_seal": seal_source, "evaluation_index": index, "original_E10_primary": original}
    print(publish(args.out, outputs, report(summary, rescued, b_pairs), receipt))


if __name__ == "__main__":
    main()
