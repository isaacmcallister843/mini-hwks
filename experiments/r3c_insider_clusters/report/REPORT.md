# R3-C: insider clusters — PARKED (not run, not dead)

**Status: parked on Isaac's instruction (2026-12-13, Pacific).** Isaac asked to put this experiment on the
back burner until he has time for the SEC download question. Nothing was downloaded from the SEC and no
Databento money was spent on R3-C. This is not a negative result: the hypothesis has not been tested.

## What is ready

* `get_sec.py`: downloads the SEC "Insider Transactions Data Sets" (one zip per quarter, 2018 Q1 onward,
  URL pattern `https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{YYYY}q{Q}_form345.zip`)
  into `data/r3/insider/sec/`, one request at a time with a 1.5 s pause. It reads the SEC contact string
  from the `SEC_USER_AGENT` environment variable (never printed or logged). Isaac approved using his own
  contact for this; the variable was not set when the experiment was parked.
* As of the SEC's page (last reviewed 2026-03-31), quarterly files run to 2026 Q1. The spec's test window
  runs to 2026-08-31, so the 2026 Q2 and Q3 files may not be posted yet; check before resuming.

## To resume

1. Set `SEC_USER_AGENT` (or download the zips by hand into `data/r3/insider/sec/`).
2. Run `get_sec.py`, then implement the event builder and C1/C2 exactly as
   `experiments/round3/specs/03_r3c_insider_clusters.md` describes. Budget $1.50 is unspent.

## Spend

$0.00 (Databento), no SEC requests made.
