# ICHI 2027 Health Data Challenge: starter kit

A minimal end-to-end system for each track, run on the development release. It shows the input and output formats; it is not meant to score well.

## Setup

```bash
cp .env.example .env        # fill in your endpoint, key and model ids
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Unzip the development release inside this folder (`unzip ichi2027-dev-release.zip`): it creates
`data/`, the default of every script's `--data`. `data/` is the directory with `manifest.json`, `trials/`, `omop/`, `notes.jsonl` and the
`answer_key_track<N>.jsonl` files.

## Run

```bash
.venv/bin/python track1_structured.py --data data --out output/track1.jsonl
.venv/bin/python track2_notes.py      --data data --out output/track2.jsonl
.venv/bin/python track3_multimodal.py --data data --out output/track3.jsonl
```

## Score

```bash
.venv/bin/python score.py data/answer_key_track1.jsonl output/track1.jsonl
```

## Docker

```bash
docker build --platform linux/amd64 -f Dockerfile.track1 -t my-track1 .
docker run --rm --env-file .env -v "$PWD/data:/data:ro" -v "$PWD/output:/output" my-track1
```

The official run mounts the held-out data at `/data` and reads `/output/submission.jsonl`.

Before submitting, run your image the way the official run does:

```bash
python run_docker.py my-track1 --data data --env-file .env \
    --answer-key data/answer_key_track1.jsonl
```

It mounts a copy of the release without answer keys read-only at `/data`, an empty `/output`,
and your endpoint only through the environment. It stops the container at the time cap
(`--timeout-hours`, default 12), checks every line of `/output/submission.jsonl` and scores it
when `--answer-key` is given. Your container must not need anything else: no other mounts, no
files outside the image, no answer keys.

## Files

| Path | Content |
|---|---|
| `data/manifest.json` | release id, screening date, trial ids |
| `data/trials/<NCT>.txt` | eligibility criteria text |
| `data/omop/<table>.parquet` | OMOP CDM v5.4 tables |
| `data/notes.jsonl` | `note_id`, `person_id`, `note_date`, `note_title`, `note_text` |
| `data/answer_key_track<N>.jsonl` | reference labels and evidence for track N |
| `sample_submission.jsonl` | lines of a Track 1 run of this kit on the development release |
| `run_docker.py` | runs an image the way the official run does, checks and scores its output |

Each submission line: `patient_id` (the `person_id` as a string), `nct_id`, `criterion_id` (`IN<n>` or `EX<n>`: the n-th inclusion or exclusion criterion), `label` (Met, Unmet, Not Assessable, Conflicting), `evidence` (a list of `{"table": ..., "row_id": ...}` or `{"note_id": ...}`). Met means the criterion's condition holds for the patient: an inclusion is satisfied, an exclusion applies (the patient is excluded). The held-out data follow the development release's layout, without answer keys.
