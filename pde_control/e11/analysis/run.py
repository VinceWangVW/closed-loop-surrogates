"""One-dimensional E11 analysis. Rehearsal modes never publish a claim verdict."""

from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from pde_control.e10.analysis.report import emit
from pde_control.records import file_hash
from .dataset import normalize_units
from .exports import FIGURES, scorecard, unit_and_reading_exports
from .prediction import (
    auc_tables, equal_deployment_table, estimates_and_abstention, paired_redesign_table, prediction_table,
)
from .rules import policy_outputs

REQUIRED_TABLES = (
    "equal_deployments.csv", "kappa_prediction.csv", "policy_endpoints.csv", "policy_loss_intervals.csv",
    "rho_auc_gaps.csv", "reading_auc_by_platform.csv", "response_estimates.csv",
    "paired_redesign.csv", "paired_redesign_units.csv", "paired_redesign_cluster_means.csv", "claim_status.csv",
)


def read_tables(natural, measured, redesigned):
    matching, c22 = equal_deployment_table(natural)
    predictions = prediction_table(natural)
    auc_gaps, auc_by_platform = auc_tables(natural)
    policies, intervals, practice, conclusions = policy_outputs(redesigned)
    paired, details, cluster = paired_redesign_table(redesigned)
    kappa = [{"claim": "C2.2′b", "scope": row["platform"], "method": "DPC", **row}
             for row in predictions if row["sigma"] == "positive"]
    c33 = [{"claim": "C3.3′", "scope": row["platform"] + "/" + row["backbone"], "method": "DPC",
            **{field: value for field, value in row.items() if field not in {"scope", "method"}}} for row in paired
           if row["method"] == "DPC" and row["scope"] == "platform_backbone"]
    closed_loop = []
    for claim, rule in (("C2.3′", "rho_LR"), ("C3.1′", "debiased_LR")):
        point, = (row for row in policies if row["scope"] == "ALL" and row["sigma"] == "all" and row["rule"] == rule)
        closed_loop.append({"claim": claim, "scope": "ALL", "method": "LR", "status__truth": conclusions[claim],
                            **{field: point[field] for field in (
                                "positive_sigma_clusters", "harmful_clusters__truth", "zero_sigma_harmful_clusters__truth",
                                "upper95_positive_sigma_denominator__truth", "positive_sigma_safe_release_fraction__truth",
                                "positive_sigma_deployment_fraction", "fraction_of_improvement_to_reference__truth")}})
    statuses = [*c22, *kappa, *c33, *closed_loop]
    output = dict(zip(REQUIRED_TABLES, (matching, predictions, policies, intervals, auc_gaps, auc_by_platform,
                                       estimates_and_abstention(measured), paired, details, cluster, statuses), strict=True))
    units, readings, decisions = unit_and_reading_exports(measured, redesigned)
    output.update({"units.csv": units, "measures.csv": readings, "decisions.csv": decisions,
                   "prediction_scorecard.csv": scorecard(output)})
    for name, source in FIGURES.items():
        output["figures_data/" + name] = output[source]
    return output, practice


def render_report(tables, practice, *, mode, checks=()):
    evidence = "探索演练，复用 E10X 已见结局" if mode == "historical" else "合成数据演练" if mode == "synthetic" else "E11 一维正式预注册分析"
    lines = [evidence, "", "本批 A′",
             "C2.2′a 的匹配只用读数和封存放行数。PE 取负号，FQE 的比较范围为 P2–P4。"
             "并列按期望分摊至各簇；分层 AUC 只比较同档内排序。",
             "C2.2′b 主范围为 σ>0。C2.3′、C3.1′ 的有害簇分母只取有激励簇；"
             "σ=0 的有害部署仍计入分子并单列。C3.3′ 逐平台与主干看未弃权配对。", ""]
    for row in tables["claim_status.csv"]:
        branch = row.get("rehearsal_branch__truth", row["status__truth"])
        if branch != "描述":
            lines.append(f"{row['claim']} {row['scope']} {row['method']}　{branch}")
    lines.extend(("", "规则和保护比较",
                  f"描述用实践读数 {practice['reading']}，分层 AUC {practice['auc__truth']}，"
                  f"匹配部署目标 {practice['matched_target_models']}。神经网络 FQE 排除在保护比较候选外。",
                  "有害簇和平均公共损失详见 policy_endpoints.csv，保留弃权、设计失败与无保护端点的区分。"))
    if mode == "production":
        lines.extend(("", "与 E10 的综合",
                      "一维轨道换新种子并保持平台、σ、旧控制器与配方。E10 的原判定照原范围引用。",
                      "E10X 只作探索性对照。P2 的真响应随状态变动，常数 G 的限制按分平台表解释。"))
    return "\n".join(lines) + "\n"


def run(args, *, release_settings, release_input):
    rules, inherited = release_settings
    path = Path(args.out)
    if path.exists() or path.is_symlink():
        raise ValueError("Choose a new E11 analysis output directory")
    if args.mode != "production":
        raise ValueError("Released endpoint records apply only to production analysis")
    bodies, evidence = release_input
    measured, rows = normalize_units(bodies, inherited)
    tables, practice = read_tables(rows, measured, measured)
    checks = []
    redesign = measured
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".e11-analysis-", dir=path.parent) as temp:
        destination = Path(temp) / "result"
        destination.mkdir()
        for name, records in tables.items():
            if records:
                emit(destination / name, records)
            else:
                emit(destination / name, [], fields=("no_rows",))
        report_text = render_report(tables, practice, mode=args.mode, checks=checks)
        (destination / "report.txt").write_text(report_text, encoding="utf-8")
        (destination / "A_readout.txt").write_text(report_text, encoding="utf-8")
        (destination / "practitioner_note.txt").write_text(
            "E11 一维的规则从当前训练日志估计动作响应。部署前先做可辨识性检查，再由封存的 ρ 门决定是否出手。"
            "规则的部署覆盖率和有害簇上界一起读，分平台看 P2 的状态依赖性与常数 G 的适用边界。"
            "既有数据上的演练以新种子的预注册读出为准。\n", encoding="utf-8")
        copied = {file.relative_to(destination).as_posix(): {"bytes": file.stat().st_size, "sha256": file_hash(file)}
                  for file in sorted(destination.rglob("*")) if file.is_file()}
        receipt = {"schema": "e11-oned-analysis-receipt-v1", "mode": args.mode,
                   "at_utc": datetime.now(timezone.utc).isoformat(), "evidence": evidence,
                   "rules": rules["authority"], "recorded_models": len(measured), "redesign_models": len(redesign),
                   "registered_production_analysis": args.mode == "production",
                   "outputs": copied, "author_checks": len(checks),
                   "author_matches": sum(bool(row["matches__truth"]) for row in checks)}
        (destination / "receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
        destination.rename(path)
    receipt_path = path / "receipt.json"
    print(json.dumps({"bytes": receipt_path.stat().st_size, "sha256": file_hash(receipt_path)},
                     ensure_ascii=False))

