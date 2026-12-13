import os, databento as db
c = db.Historical(os.environ["DATABENTO_API_KEY"])
ds = c.metadata.list_datasets(); print([d for d in ds if d.startswith(("EQUS","DBEQ","XNAS","XNYS","ARCX","BATS"))])
S=["ATAT","VITL","ZLAB","DRS","WSBC","SRRK","CRNX","FORM"]
for d in ["EQUS.SUMMARY","EQUS.ALL","EQUS.PLUS","EQUS.MINI","DBEQ.BASIC"]:
    if d in ds:
        try: print(d, c.metadata.list_schemas(d)); print(d, "bbo-1s 8 syms 15d", c.metadata.get_cost(dataset=d, symbols=S, schema="bbo-1s", start="2025-03-03", end="2025-03-22"))
        except Exception as e: print(d, "ERR", str(e)[:150])
