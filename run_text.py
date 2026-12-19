"""Run member A's text pipeline from a local snapshot."""

import argparse
import json
import shutil
from pathlib import Path

import classify
import handoff
import retrieve
from corpus import CACHE, RESULTS, ROOT, corpus, rows, save


def use_cache(data, cache):
    """Rebuild the passage index. classify.run checks the digest before using scores."""
    CACHE.mkdir(exist_ok=True)
    payload = json.dumps(corpus(data), ensure_ascii=False)
    (CACHE / "passages.json").write_text(payload, encoding="utf8")
    target = CACHE / "full_scores.npz"
    if cache.resolve() != target.resolve():
        shutil.copyfile(cache, target)


def integration(data, output, destination):
    data = handoff.tables(data)
    base = handoff.keyed(rows(data / "01_公司覆盖.csv"))
    preview = handoff.keyed(rows(output / "文本特征_联调.csv"), base)
    for table in ("05_事前变量.csv", "06_市场反应.csv"):
        if (data / table).is_file():
            handoff.keyed(rows(data / table), base)
    for row in preview.values():
        if list(row) != handoff.FIELDS or any(
            row[k] for k in ("业务阶段", "分组", "模型预测阶段", "严格交付")
        ):
            raise ValueError("Integration output must be blind")
    destination.mkdir(parents=True, exist_ok=True)
    save(
        destination / "公司清单.csv",
        [{k: v[k] for k in ("代码", "简称", "来源主题")} for v in base.values()],
    )
    shutil.copyfile(output / "文本特征_联调.csv", destination / "文本特征_联调.csv")
    shutil.copyfile(RESULTS / "BGE入选段落.csv", destination / "BGE入选段落.csv")
    shutil.copyfile(ROOT / "sample/changes.csv", destination / "变更表.csv")
    print("Checked unique IDs and blind columns:", len(preview))


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data", type=Path, required=True, help="Folder with the versioned input snapshot"
    )
    p.add_argument(
        "--cache",
        type=Path,
        help="Optional local full_scores.npz, validated against the cleaned text",
    )
    p.add_argument("--reviews", type=Path, help="Optional human review sheets")
    p.add_argument("--version", default="v01")
    args = p.parse_args()
    if not args.version.startswith("v") or not args.version[1:].isdigit():
        p.error("Use a version like v01")
    data = args.data.resolve()
    if args.cache:
        use_cache(data, args.cache)
    else:
        retrieve.run(data)
    classify.run()
    output = ROOT / "private" / "文本交付" / args.version
    handoff.export(data, output, args.reviews)
    dest = ROOT / "03_数据与程序" / "文本交付" / args.version
    integration(data, output, dest)


if __name__ == "__main__":
    main()
