import os, databento as db
c = db.Historical(os.environ["DATABENTO_API_KEY"])
print("xnas ohlcv-1d all, 1 wk", c.metadata.get_cost(dataset="XNAS.ITCH", symbols="ALL_SYMBOLS", schema="ohlcv-1d", start="2025-03-03", end="2025-03-08"))
print("xnas bbo-1m all, 1 day", c.metadata.get_cost(dataset="XNAS.ITCH", symbols="ALL_SYMBOLS", schema="bbo-1m", start="2025-03-04", end="2025-03-05"))
print("xnas bbo-1m all, 1 wk", c.metadata.get_cost(dataset="XNAS.ITCH", symbols="ALL_SYMBOLS", schema="bbo-1m", start="2025-03-03", end="2025-03-08"))
