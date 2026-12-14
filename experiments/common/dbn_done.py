"""Print paths of DBN files in the spend ledger (i.e. fully downloaded) that match a substring."""
import csv
import sys
from pathlib import Path

with open("data/spend_ledger.csv") as fh:
    for r in csv.DictReader(fh):
        if sys.argv[1] in r["path"].replace("\\", "/") and Path(r["path"]).exists():
            print(r["path"].replace("\\", "/"))
