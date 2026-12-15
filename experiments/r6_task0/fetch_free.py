"""Task 0 (round 6): free official downloads. Generic client name, no personal details; every request is logged with
its UTC time to data/r6/free/fetched_utc.txt. A blocked page is logged and the source skipped (no work-arounds).

    .venv-arm\\Scripts\\python experiments/r6_task0/fetch_free.py
"""
from __future__ import annotations

import datetime as dt
import time
import urllib.request
from pathlib import Path

F = Path("data/r6/free")
F.mkdir(parents=True, exist_ok=True)
UA = "Mozilla/5.0 (compatible; research-client/1.0)"
LOG = F / "fetched_utc.txt"

BBK = "https://api.statistiken.bundesbank.de/rest/download/BBSIS/D.I.ZST.ZI.EUR.S1311.B.A604.{m}.R.A.A._Z._Z.A?format=csv&lang=en"
JOBS = [
    ("https://www.bankofengland.co.uk/-/media/boe/files/statistics/yield-curves/glcnominalddata.zip", "boe_glcnominalddata.zip"),
    ("https://www.bankofengland.co.uk/-/media/boe/files/statistics/yield-curves/latest-yield-curve-data.zip", "boe_latest.zip"),
    ("https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/historical/jgbcme_all.csv", "mof_jgbcme_all.csv"),
    ("https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/jgbcme.csv", "mof_jgbcme_recent.csv"),
    ("https://www.bankofcanada.ca/rates/interest-rates/bond-yield-curves/", "boc_page.html"),
    (BBK.format(m="R01XX"), "bbk_zero_01y.csv"),
    (BBK.format(m="R09XX"), "bbk_zero_09y.csv"),
    (BBK.format(m="R10XX"), "bbk_zero_10y.csv"),
    ("https://www.nyse.com/trade/hours-calendars", "nyse_hours_calendars.html"),
]


def fetch(url, fn):
    t = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            b = r.read()
            code = r.status
    except Exception as e:  # noqa: BLE001
        code, b = getattr(e, "code", "ERR"), b""
        msg = f"{t} {url} -> FAILED ({code}: {str(e)[:80]})"
    else:
        (F / fn).write_bytes(b)
        msg = f"{t} {url} -> {fn} ({code}, {len(b)} bytes)"
    with LOG.open("a") as h:
        h.write(msg + "\n")
    print(msg, flush=True)
    return code


if __name__ == "__main__":
    for u, fn in JOBS:
        fetch(u, fn)
        time.sleep(2)


# Second pass (2026-12-15): Python's certificate store rejected api.statistiken.bundesbank.de, so the Bundesbank files
# are fetched with the system curl (Windows certificate store); the Bank of Canada CSV is the page's own GET form.
def fetch_curl(url, fn):
    import subprocess
    t = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    p = subprocess.run(["curl", "-sL", "-A", UA, "-o", str(F / fn), "-w", "%{http_code} %{size_download}", url],
                       capture_output=True, text=True)
    msg = f"{t} {url} -> {fn} (curl {p.stdout.strip()})"
    with LOG.open("a") as h:
        h.write(msg + "\n")
    print(msg, flush=True)


JOBS2 = [
    ("https://www.bankofcanada.ca/stats/results/csv?lookupPage=lookup_yield_curve.php&startRange=1986-01-01&searchRange=all",
     "boc_zero_curves_all.csv"),
] + [(BBK.format(m=m), f"bbk_zero_{m[1:3]}y.csv") for m in ("R01XX", "R09XX", "R10XX")]

if __name__ == "__main__":
    # Result 2026-12-15: Bundesbank 200 (three files); Bank of Canada CSV form 403 "Access Denied" -> Canada skipped.
    for u, fn in JOBS2:
        fetch_curl(u, fn)
        time.sleep(2)
