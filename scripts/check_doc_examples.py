"""Run every bash and python example in README.md and docs/*.md, and examples/*.py.

Usage, from the repository root with the package installed:

    python scripts/check_doc_examples.py LOGDIR

Downloads processor and config files of every documented model (no weights)
and runs remote code (MiniCPM-o, Nemotron, LFM3-Omni, WeMM-Video, Qwen4).
The examples write their outputs (HTML pages, demo images) into the working
tree, so run it in a disposable copy.

Bash blocks run as scripts. A page's python blocks run in order in one
namespace, as later snippets use names from earlier ones. Install and
development blocks are listed but not run. Each block's output goes to
LOGDIR; the exit status is 1 when any example fails.
"""

import contextlib
import io
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

BLOCK = re.compile(r"^```(bash|python)\n(.*?)^```", re.S | re.M)
NOT_RUN = re.compile(
    r"^\s*(pip install|uv (add|sync|build|init|python pin)|git clone|brew |"
    r"mkdir test_project|cd |MLLM_TOKENS_INTEGRATION=|uv run (ruff|pytest))",
    re.M,
)
TIMEOUT = 1800


def report(status: str, where: str, kind: str, seconds: float, detail: str = ""):
    print(f"{status:5} {where} [{kind}] {seconds:6.1f}s {detail}", flush=True)
    return status


def last_line(text: str) -> str:
    lines = text.strip().splitlines()
    return lines[-1][:160] if lines else ""


def run_bash(code: str, log: Path) -> tuple[bool, str]:
    code = code.replace("uv run python", "python")
    proc = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", code],
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
    )
    log.write_text(f"$ {code}\n--- stdout\n{proc.stdout}\n--- stderr\n{proc.stderr}")
    return proc.returncode == 0, last_line(proc.stderr)


def run_python(code: str, name: str, namespace: dict, log: Path) -> tuple[bool, str]:
    output = io.StringIO()
    ok, detail = True, ""
    try:
        with contextlib.redirect_stdout(output):
            exec(compile(code, name, "exec"), namespace)
    except Exception as error:  # noqa: BLE001 - reported per block
        ok, detail = False, f"{type(error).__name__}: {str(error)[:150]}"
        output.write(traceback.format_exc())
    log.write_text(f"{code}\n--- output\n{output.getvalue()}")
    return ok, detail


def main(log_dir: Path) -> int:
    log_dir.mkdir(parents=True, exist_ok=True)
    statuses = []
    for page in [Path("README.md"), *sorted(Path("docs").glob("*.md"))]:
        text = page.read_text()
        namespace: dict = {"__name__": "__doc_example__"}
        for match in BLOCK.finditer(text):
            kind, code = match.groups()
            line = text[: match.start()].count("\n") + 1
            where, log = f"{page}:{line}", log_dir / f"{page.stem}-{line}.log"
            if kind == "bash" and NOT_RUN.search(code):
                statuses.append(report("SKIP", where, kind, 0, "install/development"))
                continue
            start = time.time()
            if kind == "bash":
                ok, detail = run_bash(code, log)
            else:
                ok, detail = run_python(code, where, namespace, log)
            status = "PASS" if ok else "FAIL"
            statuses.append(report(status, where, kind, time.time() - start, detail))

    for script in sorted(Path("examples").glob("*.py")):
        start = time.time()
        proc = subprocess.run(
            [sys.executable, str(script)],
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
        )
        log = log_dir / f"examples-{script.stem}.log"
        log.write_text(f"{proc.stdout}\n--- stderr\n{proc.stderr}")
        ok = proc.returncode == 0
        detail = "" if ok else last_line(proc.stderr)
        status = "PASS" if ok else "FAIL"
        statuses.append(
            report(status, str(script), "script", time.time() - start, detail)
        )

    counts = {s: statuses.count(s) for s in ("PASS", "FAIL", "SKIP")}
    print("SUMMARY", counts, flush=True)
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1])))
