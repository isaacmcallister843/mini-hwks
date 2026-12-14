"""Combine experiment REPORT.md files into one HTML page with their figures (for sharing).

    .venv-arm\\Scripts\\python experiments/build_reports_html.py OUTDIR TITLE exp1 [exp2 ...]

Writes OUTDIR/index.html and copies each experiment's report/figs into OUTDIR/<exp>/figs.
Needs: markdown, pymdown-extensions.
"""
import re
import shutil
import sys
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
out, title, exps = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
out.mkdir(parents=True, exist_ok=True)
ext = ["tables", "fenced_code", "pymdownx.arithmatex"]
cfg = {"pymdownx.arithmatex": {"generic": True}}
parts, nav = [], []
for i, e in enumerate(exps):
    rep = HERE / e / "report" if (HERE / e / "report").is_dir() else HERE / e
    md = (rep / "REPORT.md").read_text(encoding="utf-8") if rep.is_dir() else (HERE / e).read_text(encoding="utf-8")
    h1 = md.split("\n", 1)[0].lstrip("# ").strip()
    html = markdown.markdown(md, extensions=ext, extension_configs=cfg)
    html = re.sub(r'src="figs/', f'src="{e}/figs/', html)
    html = re.sub(r'(href|src)="([\w./-]+?)/report/', r'\1="\2/', html)   # round-summary links
    html = re.sub(r"<table>", '<div class="scroll"><table>', html).replace("</table>", "</table></div>")
    html = html.replace("<h1>", f'<h1 id="r{i}">', 1)
    if rep.is_dir():
        shutil.copytree(rep / "figs", out / e / "figs", dirs_exist_ok=True)
    parts.append(f"<article>{html}</article>")
    nav.append(f'<a href="#r{i}">{h1.split(":")[0]}</a>')

import os
SUB = os.environ.get("REPORT_SUBTITLE", "Simulated on real Nasdaq order-book data, March 2025. Costs and rebates are shown separately throughout.")
body = "".join(parts)
for i, e in enumerate(exps):   # links between reports become in-page anchors
    body = re.sub(rf'href="{re.escape(e.rstrip("/"))}/REPORT\.md"', f'href="#r{i}"', body)
body = re.sub(r'href="([\w-]+\.(?:md|json))"', r'href="#"', body)
page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="claude:search" content="Research reports on simulated passive quoting experiments with US stock order-book data. Long-form article pages with charts, tables and formulas, each opening with its bottom line.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Spectral:wght@500;600&family=Inter:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{{color-scheme:light dark;--bg:light-dark(#fff,#0d0e18);--ink:light-dark(#14110f,#e8e8ee);--mut:light-dark(#5c6070,#a3a7b8);--acc:light-dark(#1d2bd8,#8f99ff);--rule:light-dark(#e3e5ea,#262838)}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16.5px/1.6 Inter,system-ui,sans-serif;overflow-x:clip}}
header{{background:var(--acc);color:#fff;padding:28px 16px}}
header h1{{font:600 clamp(30px,5vw,46px)/1.08 Spectral,Georgia,serif;margin:0 auto;max-width:980px}}
header p{{max-width:980px;margin:10px auto 0;opacity:.9}}
nav{{display:flex;gap:18px;flex-wrap:wrap;max-width:980px;margin:0 auto;padding:12px 16px;border-bottom:1px solid var(--rule)}}
nav a{{color:var(--acc);font-weight:600;text-decoration:none}}
@media(min-width:900px){{nav{{position:sticky;top:0;background:var(--bg);z-index:2}}}}
article{{max-width:980px;margin:0 auto;padding:24px 16px 48px;border-bottom:6px solid var(--acc)}}
article h1{{font:600 clamp(28px,4vw,40px)/1.1 Spectral,Georgia,serif;margin:.6em 0 .4em}}
h2{{font:600 26px/1.2 Spectral,Georgia,serif;margin:1.8em 0 .5em}}
h3{{font-size:18px}}
p,li{{max-width:72ch}}
img{{max-width:100%;height:auto;display:block;margin:18px 0;border:1px solid var(--rule);border-radius:4px;background:#fff}}
.scroll{{overflow-x:auto;margin:14px 0}}
table{{border-collapse:collapse;font-size:14.5px;font-variant-numeric:tabular-nums}}
th,td{{padding:6px 10px;border-bottom:1px solid var(--rule);text-align:left;vertical-align:top}}
th{{color:var(--mut);font-weight:600}}
strong{{color:var(--acc)}}
code{{font-size:.9em;overflow-wrap:anywhere}}
hr{{border:0;border-top:1px solid var(--rule);margin:28px 0}}
html{{scroll-padding-top:60px}}
</style>
<script>window.MathJax={{tex:{{inlineMath:[['\\\\(','\\\\)']],displayMath:[['\\\\[','\\\\]']]}}}};</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"></script>
</head><body>
<header><h1>{title}</h1><p>{SUB}</p></header>
<nav>{''.join(nav)}</nav>
{body}
</body></html>"""
(out / "index.html").write_text(page, encoding="utf-8")
print(out / "index.html")
