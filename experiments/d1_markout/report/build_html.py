"""Turn REPORT.md into a styled index.html next to it (figures stay in figs/).

    python experiments/d1_markout/report/build_html.py
Needs: pip install markdown pymdown-extensions
"""
from pathlib import Path

import markdown

HERE = Path(__file__).parent
md = (HERE / "REPORT.md").read_text(encoding="utf-8")
title_line, body_md = md.split("\n", 1)
title = title_line.lstrip("# ").strip()

# The lead paragraph and key-figures table go in the green band; the rest below.
lead_md, rest_md = body_md.split("\n---\n", 1)
ext = ["tables", "fenced_code", "pymdownx.arithmatex"]
cfg = {"pymdownx.arithmatex": {"generic": True}}
lead = markdown.markdown(lead_md, extensions=ext, extension_configs=cfg)
rest = markdown.markdown(rest_md, extensions=ext, extension_configs=cfg)

sections = [line[3:].strip() for line in rest_md.splitlines() if line.startswith("## ")]
nav = "".join(f'<a href="#s{i}">{s.split(". ", 1)[-1].split(":")[0]}</a>' for i, s in enumerate(sections))
for i, s in enumerate(sections):
    rest = rest.replace(f"<h2>{s}</h2>", f'<h2 id="s{i}">{s}</h2>', 1)

html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="claude:search" content="A research report on simulated passive quoting in eight Nasdaq stocks, testing whether a Hawkes-process order-flow forecast filters out adversely selected fills. Long-form write-up with a green summary band, key figures, equations and twelve charts: markout curves, waterfalls, lag sweep, parameter stability and a national-best-quote check.">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter+Tight:wght@700&family=Inter:wght@400;600&display=swap">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.css">
<style>
:root{{color-scheme:light dark;--bg:light-dark(#fff,#101614);--ink:light-dark(#14201d,#e8efe9);--ink2:light-dark(#4d5b57,#a9b8b2);--rule:light-dark(#dfe6e3,#2a3532);--hero:#00463c;--lime:#e6f5c8;--coral:#ff6f59;--card:light-dark(#f5f8f6,#18211e)}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16.5px/1.6 Inter,system-ui,sans-serif;overflow-x:clip}}
header{{background:var(--hero);color:#fff;padding:40px 20px 32px}}
header .in,main,nav .in{{max-width:1000px;margin:0 auto}}
h1{{font:700 clamp(30px,5vw,48px)/1.06 "Inter Tight",Inter,sans-serif;margin:0 0 18px;color:var(--lime)}}
header p{{max-width:72ch;font-size:17px}}
header strong{{color:#fff}}
header img{{width:100%;background:#fff;border-radius:6px;margin:18px 0;display:block}}
header table{{border-collapse:collapse;width:100%;font-size:15px}}
header td{{border-top:1px solid #ffffff33;padding:9px 10px 9px 0;vertical-align:top}}
header td:first-child{{color:var(--lime);width:38%}}
header thead{{display:none}}
nav{{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--rule);z-index:2}}
nav .in{{display:flex;gap:18px;overflow-x:auto;padding:10px 20px;font-size:14px;white-space:nowrap}}
nav a{{color:var(--ink2);text-decoration:none;flex:none}}nav a:hover{{color:var(--ink)}}
main{{padding:8px 20px 60px}}
h2{{font:700 26px/1.15 "Inter Tight",Inter,sans-serif;margin:44px 0 12px;padding-top:16px;border-top:3px solid var(--hero)}}
h3{{font:600 18px/1.3 Inter,sans-serif;margin:28px 0 8px}}
p,li{{max-width:72ch}}
main img{{width:100%;border:1px solid var(--rule);border-radius:6px;background:#fff;margin:10px 0 6px}}
strong{{font-weight:600}}
code{{font-size:14px;background:var(--card);padding:1px 4px;border-radius:3px;overflow-wrap:anywhere}}
pre{{background:var(--card);padding:12px;border-radius:6px;overflow-x:auto}}pre code{{background:none;padding:0}}
.arithmatex{{overflow-x:auto;overflow-y:hidden}}
main table{{border-collapse:collapse;font-size:15px}}main td,main th{{border-bottom:1px solid var(--rule);padding:6px 10px 6px 0;text-align:left}}
html{{scroll-padding-top:56px}}
</style></head><body>
<header><div class="in"><h1>{title}</h1>{lead}</div></header>
<nav><div class="in">{nav}</div></nav>
<main>{rest}</main>
<script src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/contrib/auto-render.min.js"></script>
<script>{{try{{renderMathInElement(document.body,{{delimiters:[{{left:"\\\\[",right:"\\\\]",display:true}},{{left:"\\\\(",right:"\\\\)",display:false}}]}})}}catch(e){{}}}}</script>
</body></html>
"""
(HERE / "index.html").write_text(html, encoding="utf-8")
print("wrote", HERE / "index.html")
