"""Fetch disclosed controls only. Run in this directory. Standardized date codes, not a revision archive."""

import csv
import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
base = "https://datacenter-web.eastmoney.com/api/data/v1/get"
with (ROOT / "pool.csv").open(encoding="utf-8-sig") as f:
    codes = sorted({r["代码"] for r in csv.DictReader(f)})
cols = {
    "balance": (
        "RPT_DMSK_FN_BALANCE",
        "REPORT_DATE",
        "SECURITY_CODE,SECURITY_NAME_ABBR,REPORT_DATE,NOTICE_DATE,TOTAL_ASSETS,TOTAL_LIABILITIES,DEBT_ASSET_RATIO,INDUSTRY_CODE,INDUSTRY_NAME",
    ),
    "profit": (
        "RPT_LICO_FN_CPD",
        "REPORTDATE",
        "SECURITY_CODE,SECURITY_NAME_ABBR,REPORTDATE,NOTICE_DATE,UPDATE_DATE,WEIGHTAVG_ROE,YSTZ,TOTAL_OPERATE_INCOME,PARENT_NETPROFIT,BPS,BASIC_EPS",
    ),
}


def download(key, source, dt, columns):
    target = ROOT / (key + ".json")
    data = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
    groups = [c for c in codes if c not in data]
    for start in range(0, len(groups), 60):
        batch = groups[start : start + 60]
        condition = "(SECURITY_CODE in (" + ",".join('"' + c + '"' for c in batch) + "))"
        req = {
            "reportName": source,
            "columns": columns,
            "pageSize": 100,
            "pageNumber": 1,
            "source": "WEB",
            "client": "WEB",
            "sortColumns": "SECURITY_CODE",
            "sortTypes": "1",
            "filter": "(" + dt + "='2026-09-30')" + condition,
        }
        r = requests.get(base, params=req, timeout=16).json()
        if not r["success"]:
            raise RuntimeError(str(r["message"]))
        for obs in r["result"]["data"]:
            assert obs[dt][:10] == "2026-09-30" and obs["SECURITY_CODE"] in batch
            data[obs["SECURITY_CODE"]] = obs
        target.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf8")
        time.sleep(0.45)
    print(
        key,
        len(data),
        len(
            [
                c
                for c, r in data.items()
                if r["NOTICE_DATE"][:10] <= "2026-11-09"
                and str(r.get("UPDATE_DATE") or "")[:10] <= "2026-11-09"
            ]
        ),
    )


if __name__ == "__main__":
    for key, conf in cols.items():
        download(key, *conf)
