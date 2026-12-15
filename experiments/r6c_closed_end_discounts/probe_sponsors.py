"""R6-C stage C0, rung 1: probe closed-end fund sponsors' own sites for a documented daily NAV and price history
(plain HTTP, generic client, no logins, no script-driven browser, no guessed endpoints). Each page is saved under
data/r6/free/cef/ and logged in data/r6/free/fetched_utc.txt; the script lists the links on it that mention a
history, NAV, download, CSV or Excel file.
    .venv-arm\\Scripts\\python experiments/r6c_closed_end_discounts/probe_sponsors.py [round]
"""
import datetime as dt
import re
import sys
import time
import urllib.request
from pathlib import Path

F = Path("data/r6/free/cef")
LOG = Path("data/r6/free/fetched_utc.txt")
UA = "Mozilla/5.0 (compatible; research-client/1.0)"
PAGES = {
    "firsttrust_FPF": "https://www.ftportfolios.com/Retail/Cef/CefSummary.aspx?Ticker=FPF",
    "eatonvance_EVV": "https://funds.eatonvance.com/limited-duration-income-fund-evv.php",
    "pimco_PDI": "https://www.pimco.com/us/en/investments/closed-end-funds/pimco-dynamic-income-fund/common",
    "abrdn_ASGI": "https://www.abrdn.com/en-us/investor/fund-centre/closed-end-funds/asgi",
    "gabelli_GAB": "https://www.gabelli.com/funds/closed-end/GAB",
    "cohensteers_UTF": "https://www.cohenandsteers.com/funds/infrastructure-fund-utf/",
    "calamos_CHI": "https://www.calamos.com/funds/closed-end/convertible-opportunities-and-income-fund/",
    "franklin_FTF": "https://www.franklintempleton.com/investments/options/closed-end-funds/products/4157/SINGLCLASS/templeton-global-income-fund/GIM",
    "invesco_VKQ": "https://www.invesco.com/us/financial-products/closed-end/product-detail?audienceType=Investor&ticker=VKQ",
    "guggenheim_GOF": "https://www.guggenheiminvestments.com/cef/fund/gof",
}
KEY = re.compile(r"(histor|nav|download|\.csv|\.xls|export|pricing)", re.I)


def fetch(name, url):
    t = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=40) as r:
            b, code = r.read(), r.status
        (F / f"{name}.html").write_bytes(b)
        msg = f"{t} {url} -> cef/{name}.html ({code}, {len(b)} bytes)"
    except Exception as e:  # noqa: BLE001
        b, msg = b"", f"{t} {url} -> FAILED ({getattr(e, 'code', 'ERR')}: {str(e)[:70]})"
    with LOG.open("a") as h:
        h.write(msg + "\n")
    print(msg)
    s = b.decode("utf8", "replace")
    links = set(m for m in re.findall(r'(?:href|src|data-url)="([^"]+)"', s) if KEY.search(m))
    words = sorted(set(w.lower() for w in re.findall(r"(?:NAV|Price) Histor\w*|Historical (?:NAV|Price)s?|Download\w*", s)))
    print("   phrases:", words[:8])
    for l in sorted(links)[:25]:
        print("   link:", l)


if __name__ == "__main__":
    for n, u in PAGES.items():
        fetch(n, u)
        time.sleep(2)


def fetch_curl(name, url):
    """System curl (Windows certificate store) for hosts Python's store rejects (ftportfolios.com)."""
    import subprocess
    t = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    p = subprocess.run(["curl", "-sL", "-A", UA, "-o", str(F / f"{name}.html"), "-w", "%{http_code} %{size_download}",
                        url], capture_output=True, text=True)
    msg = f"{t} {url} -> cef/{name}.html (curl {p.stdout.strip()})"
    with LOG.open("a") as h:
        h.write(msg + "\n")
    print(msg)
