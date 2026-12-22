"""Track 1: one LLM call per trial writes a Python script over the OMOP tables that labels every patient."""

from common import (args, chat, criteria_text, extract_code, line, load_release, load_table, run_script,
                    table_overview, write_submission)

a = args()
manifest, trials = load_release(a.data)
patients = load_table(a.data, "person")["person_id"].astype(str).tolist()
lines = []
for trial in trials:
    prompt = f"""Write a Python script run as `python script.py OMOP_DIR SCREENING_DATE`.
OMOP_DIR holds one Parquet file per OMOP CDM table (read them with pandas):

{table_overview(a.data)}

Criteria of {trial['nct_id']}:
{criteria_text(trial)}

The script prints to stdout a JSON list with one object per patient and criterion:
{{"patient_id": "<person_id as string>", "criterion_id": "IN<n> or EX<n>, the n-th inclusion or exclusion criterion", "label": one of Met, Unmet, Not Assessable, Conflicting,
 "evidence": [{{"table": "<table name>", "row_id": <primary key of the row>}}]}}
Return only the script."""
    result = run_script(extract_code(chat(prompt)), a.data, manifest["screening_date"]) or []
    found = {(str(r.get("patient_id")), r.get("criterion_id")): r for r in result if isinstance(r, dict)}
    for pid in patients:
        for c in trial["criteria"]:
            r = found.get((pid, c["criterion_id"]), {})
            lines.append(line(pid, trial, c["criterion_id"], r.get("label"), r.get("evidence") or []))
write_submission(lines, a.out)
