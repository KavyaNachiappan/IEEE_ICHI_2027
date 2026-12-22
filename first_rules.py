"""First answer file using only simple rules. No AI calls, so it is free."""

import json
import re
from datetime import date
from pathlib import Path

import pandas as pd

from criteria import split_trial

DATA = Path("data")
AGE = re.compile(r"\bage\s+(\d+)\s+years? or older|\bat least (\d+) years (?:old|of age)", re.I)
ALWAYS = re.compile(r"informed consent|complete all required tests", re.I)

manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
screening = date.fromisoformat(manifest["screening_date"][:10])
persons = pd.read_parquet(DATA / "omop" / "person.parquet")


def age_of(p):
    had_birthday = (screening.month, screening.day) >= (p.month_of_birth, p.day_of_birth)
    return screening.year - p.year_of_birth - (0 if had_birthday else 1)


def decide(rule_id, text, person):
    inclusion = rule_id.startswith("IN")
    age = AGE.search(text)
    if age and inclusion:
        minimum = int(age.group(1) or age.group(2))
        return "Met" if age_of(person) >= minimum else "Unmet"
    if ALWAYS.search(text):
        return "Met" if inclusion else "Unmet"
    return "Not Assessable"  # not handled yet


Path("output").mkdir(exist_ok=True)
count = 0
with open("output/rules.jsonl", "w", encoding="utf-8") as out:
    for nct in manifest["trials"]:
        rules = split_trial(DATA / "trials" / f"{nct}.txt")
        for person in persons.itertuples():
            for rule_id, text in rules.items():
                row = {"patient_id": str(person.person_id), "nct_id": nct, "criterion_id": rule_id,
                       "label": decide(rule_id, text, person), "evidence": []}
                out.write(json.dumps(row) + "\n")
                count += 1

print("wrote", count, "lines to output/rules.jsonl")
