"""Download the SEC "Insider Transactions Data Sets" (quarterly Form 3/4/5 zips) into data/r3/insider/sec/.

    .venv-arm\\Scripts\\python experiments/r3c_insider_clusters/get_sec.py

The SEC asks automated clients to identify themselves in the User-Agent. The contact string is read from
the SEC_USER_AGENT environment variable (process env, else HKCU\\Environment); it is never printed or logged.
One request at a time with a pause between files (far below the SEC's 10 requests/s limit).
Progress and the list of files fetched: results/get_sec.log.
"""
from __future__ import annotations

import os
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path("data/r3/insider/sec")
LOG = HERE / "results" / "get_sec.log"
URL = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{y}q{q}_form345.zip"


def say(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as fh:
        fh.write(line + "\n")


def user_agent() -> str:
    v = os.environ.get("SEC_USER_AGENT")
    if v:
        return v
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
        return winreg.QueryValueEx(h, "SEC_USER_AGENT")[0]


def main():
    ua = user_agent()
    OUT.mkdir(parents=True, exist_ok=True)
    for y in range(2018, 2027):
        for q in range(1, 5):
            f = OUT / f"{y}q{q}_form345.zip"
            if f.exists() and f.stat().st_size > 0:
                continue
            url = URL.format(y=y, q=q)
            req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept-Encoding": "identity"})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                f.write_bytes(data)
                say(f"fetched {url} ({len(data)/1e6:.1f} MB)")
            except urllib.error.HTTPError as ex:
                say(f"not available: {url} (HTTP {ex.code})")
            time.sleep(1.5)


if __name__ == "__main__":
    main()
