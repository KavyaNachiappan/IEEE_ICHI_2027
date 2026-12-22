"""Track 3: one LLM call per trial writes a Python prefilter over the OMOP tables; prefiltered patients are
labelled from their notes as in Track 2, the rest are written off."""

from common import (NoteLabeler, args, chat, criteria_text, extract_code, line, load_release, run_script,
                    table_overview, write_submission)

a = args()
manifest, trials = load_release(a.data)
labeler = NoteLabeler(a.data, manifest["screening_date"])
lines = []
for trial in trials:
    prompt = f"""Write a Python script run as `python script.py OMOP_DIR SCREENING_DATE`.
OMOP_DIR holds one Parquet file per OMOP CDM table (read them with pandas):

{table_overview(a.data)}

Criteria of {trial['nct_id']}:
{criteria_text(trial)}

The script prints to stdout a JSON list of the person_ids that may be eligible. Return only the script."""
    kept = run_script(extract_code(chat(prompt)), a.data, manifest["screening_date"])
    kept = {str(p) for p in kept} if isinstance(kept, list) else {str(p) for p in labeler.persons.index}
    for pid in labeler.persons.index:
        if str(pid) in kept:
            lines += labeler.label(trial, pid)
        else:
            for c in trial["criteria"]:
                label = "Unmet" if c["type"] == "inclusion" else "Not Assessable"
                lines.append(line(pid, trial, c["criterion_id"], label, []))
write_submission(lines, a.out)
