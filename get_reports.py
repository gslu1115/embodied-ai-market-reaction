"""Optional download of the 12 fund reports and primary sources used in corrections."""

import hashlib
import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent


def pdf(path, url, digest=""):
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        raw = path.read_bytes()
    else:
        r = requests.get(url.split("#")[0], timeout=45)
        r.raise_for_status()
        raw = r.content
        time.sleep(0.5)
    if not raw.startswith(b"%PDF") or (digest and hashlib.sha256(raw).hexdigest() != digest):
        raise ValueError(f"Source verification failed: {path}")
    if not path.exists():
        path.write_bytes(raw)


def main():
    sources = json.loads((ROOT / "funds.json").read_text(encoding="utf8"))
    for name, url in sources.items():
        pdf(ROOT / "持仓来源" / f"{name}.pdf", url)
    extra = json.loads((ROOT / "roe_sources.json").read_text(encoding="utf8"))
    for code, record in extra.items():
        pdf(ROOT / "核验依据" / f"{code}_2026Q3.pdf", record["url"], record["sha256"])
    reports = json.loads((ROOT / "report_urls.json").read_text(encoding="utf8"))
    pdf(
        ROOT / "核验依据" / "688795_2026H1.pdf",
        reports["688795"],
        "9b94e95257cba64637d52af9b41e058543c1bb7a7a0fe3e9de87f584e5a9cea3",
    )


if __name__ == "__main__":
    main()
