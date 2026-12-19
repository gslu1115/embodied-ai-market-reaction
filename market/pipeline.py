"""Coordinate private inputs and reproducible outputs. No estimator reads disk."""

import platform
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from market.audit import AuditedData, audit
from market.charts import render
from market.contract import RELEVANCE_FILE, aligned_features
from market.demo import simulate
from market.dml import Settings
from market.experiments import run
from market.report import report
from market.snapshot import prepare_snapshot, save_json


def fingerprint(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def provenance(mode: str, settings: Settings, explore: bool) -> dict:
    packages = ["numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "matplotlib"]
    if explore:
        packages.append("econml")
    return {
        "模式": mode,
        "配置": asdict(settings),
        "因果森林": explore,
        "Python": platform.python_version(),
        "依赖": {name: version(name) for name in packages},
    }


def input_hashes(snapshot: Path, delivery: Path, labels: Path | None) -> dict:
    """Use role-relative names so identically named rosters remain distinguishable."""
    files = {
        "联调": (delivery, ["公司清单.csv", "文本特征_联调.csv", "BGE入选段落.csv"]),
        "复算": (snapshot / "复算输出", ["01_公司覆盖.csv", "05_事前变量.csv", "06_市场反应.csv"]),
    }
    if labels is not None:
        names = ["文本特征.csv", "阶段标签.csv"]
        names.extend(n for n in ["公司清单.csv", RELEVANCE_FILE] if (labels / n).is_file())
        files["冻结"] = labels, names
    return {
        f"{role}/{name}": fingerprint(folder / name)
        for role, (folder, names) in files.items()
        for name in names
    }


def save_audit(folder: Path, checked: AuditedData) -> list[Path]:
    """Stock identifiers stay in the private audit directory, outside the report."""
    files = []
    for name, records in [("排除清单", checked.exclusions), ("ROE校订", checked.corrections)]:
        path = folder / f"{name}.csv"
        records.to_csv(path, encoding="utf-8-sig", index=False)
        files.append(path)
    return files


def execute(args) -> Path:
    mode = "audit" if args.command == "prepare" else args.command
    workspace = args.workspace.resolve()
    folder = workspace / mode
    settings = Settings(seed=getattr(args, "seed", 20261117))
    explore = mode in ("formal", "demo") and not args.skip_forest
    metadata = provenance(mode, settings, explore)
    counts, tables, audit_files = None, {}, []

    if mode == "demo":
        companies, daily = simulate(settings.seed)
        metadata["模拟公司"] = len(companies)
    else:
        snapshot = workspace / "snapshot"
        if args.command == "prepare":
            prepare_snapshot(args.source, workspace, args.extra, args.fetch_missing)
        checked = audit(snapshot, args.delivery, args.compare_v1)
        counts = checked.counts
        print("核验通过", counts)
        metadata.update({"样本": "v2", "覆盖": counts})
        labels = args.labels if mode == "formal" else None
        if mode == "audit":
            folder.mkdir(parents=True, exist_ok=True)
            audit_files = save_audit(folder, checked)
        else:
            features = checked.features
            if labels is not None:
                features = aligned_features(labels, features, snapshot)
                frozen = features.loc[features["标注状态"].eq("已冻结"), "业务阶段"]
                metadata["冻结阶段"] = frozen.value_counts().to_dict()
            companies = checked.companies.join(features, validate="one_to_one")
            daily = checked.panel.daily
            metadata["标注状态"] = features["标注状态"].value_counts().to_dict()
        metadata["输入SHA256"] = input_hashes(snapshot, args.delivery, labels)

    if mode != "audit":
        results = run(companies, daily, settings, grouped=mode != "preview", explore=explore)
        tables = results.tables()
        metadata["输出行数"] = {name: len(table) for name, table in tables.items()}
        print("汇总记录", metadata["输出行数"])
    folder.mkdir(parents=True, exist_ok=True)
    images = [] if args.tables_only else render(folder / "图表", mode, tables, counts)
    output, files = report(folder, mode, images, tables, settings.seed, counts)
    metadata["本次产物SHA256"] = {
        p.relative_to(folder).as_posix(): fingerprint(p) for p in [*audit_files, *files]
    }
    save_json(folder / "运行记录.json", metadata)
    print("已保存", output)
    return output
