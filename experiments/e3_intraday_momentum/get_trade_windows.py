"""E3 stage B data: SPY trades on Nasdaq, 15:00-15:30 New York time, one request per kept day.

    .venv-x64\\Scripts\\python experiments/e3_intraday_momentum/get_trade_windows.py [--quote-only] [--worker=k/K]

Pass 1 quotes every day (metadata.get_cost is free) and writes results/stage_b_quotes.csv.
If the total exceeds the $3.90 cap, the earliest days are dropped until it fits (spec).
Pass 2 downloads the chosen days (resumable: existing files are skipped) and
stops if cumulative spend would pass the cap. Progress: results/get_trade_windows.log.
"""
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import dbget  # noqa: E402

CAP = 3.90
HERE = Path(__file__).resolve().parent
OUT = Path("data/e3/trades")
QUOTES = HERE / "results" / "stage_b_quotes.csv"
LOG = HERE / "results" / "get_trade_windows.log"


def say(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with LOG.open("a") as fh:
        fh.write(line + "\n")


def window(d):
    s = pd.Timestamp(f"{d} 15:00", tz="America/New_York").tz_convert("UTC")
    return s.isoformat(), (s + pd.Timedelta(minutes=30)).isoformat()


def req(d):
    s, e = window(d)
    return dict(dataset="XNAS.ITCH", schema="trades", symbols=["SPY"], start=s, end=e)


def main():
    days = pd.read_csv(HERE / "results" / "stage_a_days.csv")
    days = days[days.kept].date.tolist()
    if QUOTES.exists():
        q = pd.read_csv(QUOTES)
    else:
        q = pd.DataFrame(columns=["date", "cost"])
    done = set(q.date)
    rows = q.to_dict("records")
    for i, d in enumerate(days):
        if d in done:
            continue
        for attempt in range(4):
            try:
                rows.append({"date": d, "cost": dbget.quote(**req(d))})
                break
            except Exception as ex:  # network hiccup: back off and retry
                say(f"quote {d} failed ({type(ex).__name__}), retry {attempt + 1}")
                time.sleep(2 ** attempt)
        if i % 100 == 0:
            pd.DataFrame(rows).to_csv(QUOTES, index=False)
            say(f"quoted {i + 1}/{len(days)}, running total ${sum(r['cost'] for r in rows):.4f}")
    q = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    q.to_csv(QUOTES, index=False)
    total = q.cost.sum()
    say(f"total quote for {len(q)} days: ${total:.4f} (cap ${CAP})")
    while q.cost.sum() > CAP:
        q = q.iloc[1:]
    if len(q) < len(days):
        say(f"dropped earliest days to fit the cap: now {q.date.iloc[0]} .. {q.date.iloc[-1]}, ${q.cost.sum():.4f}")
    if "--quote-only" in sys.argv:
        return
    spent = 0.0
    k, K = 0, 1                      # --worker k/K: download every K-th day (parallel, disjoint)
    for a in sys.argv:
        if a.startswith("--worker="):
            k, K = map(int, a.split("=")[1].split("/"))
    for j, d in enumerate(q.date):
        if j % K != k:
            continue
        p = OUT / f"{d}.trades.dbn.zst"
        if p.exists():
            continue
        remaining = CAP - dbget.spent("E3-B")
        for attempt in range(4):
            try:
                spent += dbget.get(p, cap=min(remaining, 0.05), experiment="E3-B", **req(d))
                break
            except SystemExit:
                raise
            except Exception as ex:
                say(f"download {d} failed ({type(ex).__name__}), retry {attempt + 1}")
                time.sleep(2 ** attempt)
        if j % 50 == 0:
            say(f"downloaded {j + 1}/{len(q)}; E3-B spend ${dbget.spent('E3-B'):.4f}")
    say(f"done; E3-B spend ${dbget.spent('E3-B'):.4f}")


if __name__ == "__main__":
    main()
