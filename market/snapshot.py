"""Assemble a separate input snapshot from a local package and optional supplements."""

import json
import shutil
from pathlib import Path

from corpus import ROOT, rows
from prepare import rebuild


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _copy_missing(sources: list[Path], destination: Path, relative: Path) -> None:
    target = destination / relative
    if target.exists():
        return
    for source in sources:
        path = source / relative
        if path.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            return


def _download_missing(target: Path, codes: list[str], urls: dict) -> None:
    # Network access is opt-in. Avoid importing third-party PDF tools in offline runs.
    from fetch import extract, prices
    from fundamentals import cols, download

    for key, spec in cols.items():
        download(key, *spec, codes=codes, root=target)
    prices("000300", target)
    for code in codes:
        prices(code, target)
        extract(code, urls[code], target)


def assemble(source: Path, target: Path, extra: Path | None, fetch_missing: bool) -> None:
    """Keep the original package immutable. Reusing a target never refreshes observations."""
    sources = [source] if extra is None else [source, extra]
    if any(not p.is_dir() or p.resolve() == target.resolve() for p in sources):
        raise ValueError("数据源须为已存在且独立于工作快照的目录")
    target.mkdir(exist_ok=True, parents=True)
    for name in ("pool.csv", "report_urls.json"):
        if (target / name).exists() and (target / name).read_bytes() != (ROOT / name).read_bytes():
            raise ValueError("清单或报告来源已变更，请使用新的工作目录")
        shutil.copyfile(ROOT / name, target / name)
    codes = [row["代码"] for row in rows(target / "pool.csv")]
    if (
        not codes
        or len(set(codes)) != len(codes)
        or any(not (len(c) == 6 and c.isascii() and c.isdigit()) for c in codes)
    ):
        raise ValueError("候选公司代码错误或重复")
    urls = load_json(target / "report_urls.json")
    for filename in ("balance.json", "profit.json"):
        merged = {}
        for directory in [target, *sources]:
            file = directory / filename
            if file.is_file():
                snapshot = load_json(file)
                for code in codes:
                    if code in snapshot:
                        merged.setdefault(code, snapshot[code])
        save_json(target / filename, merged)

    files = [Path("行情") / f"{code}.csv" for code in ["000300", *codes]]
    files += [Path("半年报章节") / f"{code}.txt" for code in codes]
    for path in files:
        _copy_missing(sources, target, path)
    if fetch_missing:
        _download_missing(target, codes, urls)
    missing = [str(p) for p in files if not (target / p).is_file()]
    for name in ("balance.json", "profit.json"):
        missing.extend(f"{name}: {k}" for k in sorted(set(codes) - load_json(target / name).keys()))
    if missing:
        raise ValueError(
            f"缺 {len(missing)} 项，请补充数据或用 --fetch-missing。示例 {missing[:4]}"
        )


def prepare_snapshot(
    source: Path, workspace: Path, extra: Path | None, fetch_missing: bool
) -> Path:
    target = workspace / "snapshot"
    assemble(source, target, extra, fetch_missing)
    rebuild(target, target / "复算输出", load_json(ROOT / "roe_sources.json"))
    return target
