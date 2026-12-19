"""Fetch disclosed controls only. Run in this directory. Standardized date codes, not a revision archive."""

import csv
import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
base = "https://datacenter-web.eastmoney.com/api/data/v1/get"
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


def download(key, source, dt, columns, *, codes=None, root=ROOT):
    if codes is None:
        with (root / "pool.csv").open(encoding="utf-8-sig") as f:
            codes = sorted({r["代码"] for r in csv.DictReader(f)})
    target = root / (key + ".json")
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
        response = requests.get(base, params=req, timeout=16)
        response.raise_for_status()
        r = response.json()
        if not r["success"]:
            raise RuntimeError(str(r["message"]))
        for obs in r["result"]["data"]:
            if obs[dt][:10] != "2026-09-30" or obs["SECURITY_CODE"] not in batch:
                raise ValueError("Unexpected quarter or code")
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
