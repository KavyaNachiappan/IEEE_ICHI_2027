"""Run a track container the way the official run does, check its output and score it.

    python run_docker.py IMAGE --data DIR [--env-file .env] [--answer-key KEY.jsonl]
                         [--timeout-hours 12] [--platform linux/amd64]

The official run:
- mounts a copy of the release WITHOUT answer keys read-only at /data;
- mounts an empty, writable /output and reads /output/submission.jsonl when the container exits;
- passes the LLM endpoint only through the environment (OPENAI_BASE_URL, OPENAI_API_KEY,
  LLM_MODEL, EMBEDDING_MODEL);
- stops the container at the time cap and scores whatever it wrote by then.

This script checks every submission line (fields, label, criterion_id form, known patient and
trial, evidence form, duplicates) and reports what the scorer will ignore or count against you.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

LABELS = {"Met", "Unmet", "Not Assessable", "Conflicting"}
CRITERION = re.compile(r"^(IN|EX)[1-9][0-9]*$")
FIELDS = {"patient_id", "nct_id", "criterion_id", "label", "evidence"}


def stage(data: Path, into: Path) -> Path:
    """A copy of the release without answer keys (what the official run mounts)."""
    out = into / "data"
    shutil.copytree(data, out, ignore=shutil.ignore_patterns("answer_key*"))
    return out


def run(image, data, output, env_file, timeout, platform):
    cmd = ["docker", "run", "--rm", "--platform", platform,
           "-v", f"{data.resolve()}:/data:ro", "-v", f"{output.resolve()}:/output"]
    if env_file:
        cmd += ["--env-file", str(env_file)]
    name = f"ichi-run-{int(time.time())}"
    cmd += ["--name", name, image]
    start = time.monotonic()
    try:
        proc = subprocess.run(cmd, timeout=timeout)
        code = proc.returncode
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True)
        code = "timeout"
    return code, time.monotonic() - start


def check(path: Path, data: Path):
    """Problems per kind, and the number of usable lines."""
    import pyarrow.parquet as pq

    manifest = json.loads((data / "manifest.json").read_text())
    trials = set(manifest["trials"])
    persons = {str(p) for p in pq.read_table(data / "omop" / "person.parquet", columns=["person_id"])
               .column("person_id").to_pylist()}
    problems: dict[str, int] = {}
    seen, usable = set(), 0

    def bad(kind):
        problems[kind] = problems.get(kind, 0) + 1

    if not path.exists():
        return {"no /output/submission.jsonl": 1}, 0
    for raw in path.read_text().splitlines():
        if not raw.strip():
            continue
        try:
            d = json.loads(raw)
        except json.JSONDecodeError:
            bad("not JSON")
            continue
        if not isinstance(d, dict) or not FIELDS <= set(d):
            bad("missing field")
            continue
        if d["label"] not in LABELS:
            bad("unknown label")
            continue
        if not isinstance(d["evidence"], list):
            bad("evidence not a list")
            continue
        if not isinstance(d["criterion_id"], str) or not CRITERION.match(d["criterion_id"]):
            bad("criterion_id not IN<n>/EX<n>")
        if d["nct_id"] not in trials:
            bad("unknown nct_id")
        if str(d["patient_id"]) not in persons:
            bad("unknown patient_id")
        for e in d["evidence"]:
            ok = (isinstance(e, dict) and ((set(e) == {"note_id"} and isinstance(e["note_id"], int))
                  or (set(e) == {"table", "row_id"} and isinstance(e["table"], str)
                      and isinstance(e["row_id"], int))))
            if not ok:
                bad("malformed evidence item (counted as a false positive)")
        key = (str(d["patient_id"]), d["nct_id"], d["criterion_id"])
        if key in seen:
            bad("duplicate line (first one wins)")
            continue
        seen.add(key)
        usable += 1
    return problems, usable


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("image")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--env-file", type=Path)
    ap.add_argument("--answer-key", type=Path)
    ap.add_argument("--timeout-hours", type=float, default=12.0)
    ap.add_argument("--platform", default="linux/amd64")
    ap.add_argument("--keep", type=Path, help="copy the submission here")
    a = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        data = stage(a.data, tmp)
        output = tmp / "output"
        output.mkdir()
        code, seconds = run(a.image, data, output, a.env_file, a.timeout_hours * 3600, a.platform)
        sub = output / "submission.jsonl"
        problems, usable = check(sub, data)
        report = {"exit": code, "minutes": round(seconds / 60, 1), "usable_lines": usable,
                  "problems": problems}
        if a.keep and sub.exists():
            a.keep.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(sub, a.keep)
        if a.answer_key and sub.exists():
            scored = subprocess.run([sys.executable, str(Path(__file__).with_name("score.py")),
                                     str(a.answer_key), str(sub)], capture_output=True, text=True)
            report["score"] = json.loads(scored.stdout) if scored.returncode == 0 else scored.stderr
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
