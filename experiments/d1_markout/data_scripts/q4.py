import os, databento as db
c = db.Historical(os.environ["DATABENTO_API_KEY"])
S=["ATAT","VITL","ZLAB","DRS","WSBC","SRRK","CRNX","FORM"]
for d in ["ARCX.PILLAR","BATS.PITCH","XNYS.PILLAR","EQUS.MINI"]:
    print(d, c.metadata.list_schemas(d))
    for sch in ["bbo-1s","mbp-1"]:
        try: print("  ", sch, c.metadata.get_cost(dataset=d, symbols=S, schema=sch, start="2025-03-10", end="2025-03-22"))
        except Exception as e: print("  ", sch, "ERR", str(e)[:80])
print(c.metadata.list_publishers()[:0])
pubs = c.metadata.list_publishers()
print([p for p in pubs if p["dataset"]=="EQUS.MINI"])
