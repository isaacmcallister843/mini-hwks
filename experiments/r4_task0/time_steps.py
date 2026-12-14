"""S1 timers: run each round 3 compute step once, as it is, and log its wall-clock.

    .venv-arm\\Scripts\\python experiments/r4_task0/time_steps.py [step ...] [--profile]

Log: experiments/r4_task0/results/timers.log. With --profile each step runs under cProfile and the top 15
lines by cumulative time go to results/profile_<step>.txt.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments/r4_task0/results"
PY = str(ROOT / ".venv-arm/Scripts/python.exe")
STEPS = {
    "build_panel_dev": ["experiments/r3_task0_panel/build_panel.py", "--half", "dev"],
    "r3a_dev": ["experiments/r3a_night_shift/analysis.py", "--half", "dev"],
    "r3b_dev": ["experiments/r3b_morning_gap/analysis.py", "--half", "dev"],
    "build_html": ["experiments/build_reports_html.py", "data/r4/tmp_site", "timing", "r3_task0_panel", "r3a_night_shift", "r3b_morning_gap"],
}
prof = "--profile" in sys.argv
names = [a for a in sys.argv[1:] if not a.startswith("--")] or list(STEPS)
RES.mkdir(parents=True, exist_ok=True)
for n in names:
    cmd = [PY] + (["-m", "cProfile", "-s", "cumulative"] if prof else []) + STEPS[n]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    out = p.stdout + p.stderr
    (RES / f"timer_{n}{'_prof' if prof else ''}.out").write_text(out)
    if prof:
        lines = out.splitlines()
        i = next((k for k, l in enumerate(lines) if "ncalls" in l), 0)
        (RES / f"profile_{n}.txt").write_text("\n".join(lines[i:i + 16]) + "\n")
    line = f"{time.strftime('%H:%M:%S')} {n} rc={p.returncode} wall={dt:.1f}s{' (cProfile)' if prof else ''}"
    print(line, flush=True)
    with (RES / "timers.log").open("a") as fh:
        fh.write(line + "\n")
