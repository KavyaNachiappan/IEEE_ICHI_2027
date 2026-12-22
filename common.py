import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

LABELS = ["Met", "Unmet", "Not Assessable", "Conflicting"]
_client = None


def client():
    global _client
    if _client is None:
        _client = OpenAI(base_url=os.environ["OPENAI_BASE_URL"], api_key=os.environ["OPENAI_API_KEY"])
    return _client


def chat(prompt, json_mode=False):
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    resp = client().chat.completions.create(
        model=os.environ["LLM_MODEL"], messages=[{"role": "user", "content": prompt}], **kwargs
    )
    return resp.choices[0].message.content


def embed(texts, batch=100):
    vecs = []
    for i in range(0, len(texts), batch):
        chunk = [t[:8000] for t in texts[i : i + batch]]
        resp = client().embeddings.create(model=os.environ["EMBEDDING_MODEL"], input=chunk)
        vecs += [d.embedding for d in resp.data]
    return vecs


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="output/submission.jsonl")
    return ap.parse_args()


CRITERION_ID = "criterion_id is IN<n> or EX<n>: the n-th inclusion or exclusion criterion of the trial text"


def list_criteria(text):
    prompt = f"""{text}

List the criteria of this trial ({CRITERION_ID}).
Answer as JSON: {{"criteria": [{{"criterion_id": "IN1", "type": "inclusion"}}]}}"""
    try:
        return json.loads(chat(prompt, json_mode=True))["criteria"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return []


def load_release(data):
    data = Path(data)
    manifest = json.loads((data / "manifest.json").read_text())
    trials = []
    for nct in manifest["trials"]:
        text = (data / "trials" / f"{nct}.txt").read_text()
        trials.append({"nct_id": nct, "text": text, "criteria": list_criteria(text)})
    return manifest, trials


def load_table(data, name):
    return pd.read_parquet(Path(data) / "omop" / f"{name}.parquet")


def load_notes(data):
    return pd.read_json(Path(data) / "notes.jsonl", lines=True, dtype={"note_date": str})


def table_overview(data):
    """Column names, types and two example rows of every OMOP table."""
    parts = []
    for path in sorted((Path(data) / "omop").glob("*.parquet")):
        df = pd.read_parquet(path)
        parts.append(f"## {path.stem}\n{df.dtypes.to_string()}\n{df.head(2).to_string()}")
    return "\n\n".join(parts)


def criteria_text(trial):
    return trial["text"]


def extract_code(text):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def run_script(code, data, screening_date, timeout=600):
    """Run a generated script as `python script.py OMOP_DIR SCREENING_DATE`; return its stdout parsed as JSON."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
    try:
        out = subprocess.run(
            [sys.executable, f.name, str(Path(data) / "omop"), screening_date],
            capture_output=True, text=True, timeout=timeout,
        )
        if out.returncode != 0:
            print(out.stderr[-2000:], file=sys.stderr)
            return None
        return json.loads(out.stdout)
    except (subprocess.TimeoutExpired, json.JSONDecodeError) as e:
        print(f"generated script failed: {e}", file=sys.stderr)
        return None
    finally:
        os.unlink(f.name)


def line(patient_id, trial, criterion_id, label, evidence):
    if label not in LABELS:
        label = "Not Assessable"
    return {"patient_id": str(patient_id), "nct_id": trial["nct_id"], "criterion_id": criterion_id,
            "label": label, "evidence": evidence}


def write_submission(lines, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for ln in lines:
            f.write(json.dumps(ln) + "\n")
    print(f"wrote {len(lines)} lines to {out}")


class NoteLabeler:
    """Embedding retrieval of a patient's notes, then one LLM call that labels every criterion."""

    def __init__(self, data, screening_date, k=5):
        self.persons = load_table(data, "person").set_index("person_id")
        notes = load_notes(data)
        self.notes = notes[notes["note_date"] <= screening_date].reset_index(drop=True)
        self.vecs = embed(self.notes["note_text"].tolist()) if len(self.notes) else []
        self.screening_date = screening_date
        self.k = k

    def label(self, trial, person_id):
        query = embed([criteria_text(trial)])[0]
        mine = [(cosine(query, v), i) for i, v in enumerate(self.vecs) if self.notes.at[i, "person_id"] == person_id]
        top = self.notes.loc[[i for _, i in sorted(mine, reverse=True)[: self.k]]]
        p = self.persons.loc[person_id]
        notes_text = "\n\n".join(
            f"[note_id {r.note_id}] {r.note_date} {r.note_title}\n{r.note_text}" for r in top.itertuples()
        )
        prompt = f"""Screening date: {self.screening_date}
Patient: sex {p['gender_source_value']}, born {p['year_of_birth']}-{p['month_of_birth']:02d}-{p['day_of_birth']:02d}

Notes:
{notes_text or '(none)'}

Criteria:
{criteria_text(trial)}

For every criterion ({CRITERION_ID}) return one label from {LABELS} and the note_ids that support it.
Answer as JSON: {{"labels": [{{"criterion_id": "...", "label": "...", "note_ids": [1, 2]}}]}}"""
        try:
            answer = {a["criterion_id"]: a for a in json.loads(chat(prompt, json_mode=True))["labels"]}
        except (json.JSONDecodeError, KeyError, TypeError):
            answer = {}
        lines = []
        for c in trial["criteria"]:
            a = answer.get(c["criterion_id"], {})
            evidence = [{"note_id": int(n)} for n in a.get("note_ids", []) if str(n).isdigit()]
            lines.append(line(person_id, trial, c["criterion_id"], a.get("label"), evidence))
        return lines
