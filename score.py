"""Score a submission against an answer key.

    python score.py ANSWER_KEY.jsonl SUBMISSION.jsonl

Q = 0.40 criterion F1 + 0.20 screening F1 + 0.20 evidence F1 + 0.20 ranking nDCG.

Ranking (plan section 4.3): every patient in the pool is ranked, Ineligible ones included. The
order is predicted status (Eligible > Uncertain > Ineligible), then R (mean label score, +1
favourable, -1 unfavourable, 0 Not Assessable, +0.5 Conflicting for both polarities), then patient_id. Gold relevance
is G + 0.5 * (R_gold + 1) / 2 with G = 2 / 1 / 0, so an Ineligible patient who fails fewer
criteria counts more than one who fails many.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

LABELS = ["Met", "Unmet", "Not Assessable", "Conflicting"]
STATUSES = ["Eligible", "Uncertain", "Ineligible"]
GROUP = {"Eligible": 2.0, "Uncertain": 1.0, "Ineligible": 0.0}
LAMBDA = 0.5  # provisional; below 1 so the status groups never overlap
LABEL_SCORE = {"Met": 1.0, "Unmet": -1.0, "Not Assessable": 0.0, "Conflicting": 0.5}
WEIGHTS = {"criterion_f1": 0.40, "screening_f1": 0.20, "evidence_f1": 0.20, "ranking_ndcg": 0.20}


def evidence_item(e):
    if isinstance(e, dict) and set(e) == {"note_id"} and isinstance(e["note_id"], int):
        return ("note", e["note_id"])
    if isinstance(e, dict) and set(e) == {"table", "row_id"} and isinstance(e["table"], str) \
            and isinstance(e["row_id"], int):
        return (e["table"], e["row_id"])
    return None


def read_lines(path):
    """First well-formed line per (patient, trial, criterion); malformed lines are dropped."""
    out = {}
    for raw in Path(path).read_text().splitlines():
        try:
            d = json.loads(raw)
            key = (str(d["patient_id"]), d["nct_id"], d["criterion_id"])
            if d["label"] not in LABELS or not isinstance(d["evidence"], list):
                continue
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        if key not in out:
            items = [evidence_item(e) for e in d["evidence"]]
            out[key] = (d["label"], {i for i in items if i is not None}, len(items) - sum(i is not None for i in items))
    return out


def f1(tp, fp, fn):
    return None if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def macro(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else 0.0


def macro_f1(pairs, classes):
    """pairs: (reference, predicted or None); a class absent from both sides is left out."""
    scores = []
    for c in classes:
        tp = sum(r == c and p == c for r, p in pairs)
        fp = sum(r != c and p == c for r, p in pairs)
        fn = sum(r == c and p != c for r, p in pairs)
        scores.append(f1(tp, fp, fn))
    return macro(scores)


def status(labels, types):
    """labels: {criterion_id: label}; a missing label counts as Not Assessable."""
    got = {c: labels.get(c, "Not Assessable") for c in types}
    if any(got[c] == "Unmet" if t == "inclusion" else got[c] == "Met" for c, t in types.items()):
        return "Ineligible"
    if all(got[c] == "Met" if t == "inclusion" else got[c] == "Unmet" for c, t in types.items()):
        return "Eligible"
    return "Uncertain"


def closeness(labels, types):
    """R in [-1, 1]: mean label score over the trial's criteria, signed so that the favourable
    label scores +1 (Met for inclusion, Unmet for exclusion); a missing label counts as 0."""
    total = 0.0
    for c, t in types.items():
        label = labels.get(c, "Not Assessable")
        v = LABEL_SCORE.get(label, 0.0)
        # Conflicting scores +0.5 for both polarities (favourable evidence exists); Met and
        # Unmet flip sign for exclusions (an exclusion is Met when the patient is excluded).
        total += v if t == "inclusion" or label == "Conflicting" else -v
    return total / len(types)


def relevance(labels, types):
    """Rel = G + LAMBDA * (R + 1) / 2, G = 2 / 1 / 0 for Eligible / Uncertain / Ineligible.
    Every patient, Ineligible ones included, gets a relevance from how close they are."""
    return GROUP[status(labels, types)] + LAMBDA * (closeness(labels, types) + 1) / 2


def ndcg(order, gains):
    dcg = sum(gains[p] / math.log2(i + 2) for i, p in enumerate(order))
    ideal = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(gains.values(), reverse=True)))
    assert ideal > 0, "IDCG must be positive"
    return dcg / ideal


def score(key, sub, trial_types):
    ref = read_lines(key)
    pred = read_lines(sub)

    criterion = macro_f1([(r[0], pred[k][0] if k in pred else None) for k, r in ref.items()], LABELS)

    per_criterion = defaultdict(lambda: [0, 0, 0])
    for k, (_, ref_items, _) in ref.items():
        cited, bad = (pred[k][1], pred[k][2]) if k in pred else (set(), 0)
        c = per_criterion[(k[1], k[2])]
        c[0] += len(cited & ref_items)
        c[1] += len(cited - ref_items) + bad
        c[2] += len(ref_items - cited)
    evidence = macro(f1(*c) for c in per_criterion.values())

    ref_by_pt, pred_by_pt = defaultdict(dict), defaultdict(dict)
    for (pid, nct, cid), r in ref.items():
        ref_by_pt[(nct, pid)][cid] = r[0]
        if (pid, nct, cid) in pred:
            pred_by_pt[(nct, pid)][cid] = pred[(pid, nct, cid)][0]
    ref_status = {k: status(v, trial_types[k[0]]) for k, v in ref_by_pt.items()}
    pred_status = {k: status(pred_by_pt[k], trial_types[k[0]]) for k in ref_by_pt}
    screening = macro_f1([(ref_status[k], pred_status[k]) for k in ref_by_pt], STATUSES)

    ndcgs = []
    for nct in sorted({k[0] for k in ref_by_pt}):
        pts = [k[1] for k in ref_by_pt if k[0] == nct]
        order = sorted(pts, key=lambda p: (STATUSES.index(pred_status[(nct, p)]),
                                           -closeness(pred_by_pt[(nct, p)], trial_types[nct]), p))
        ndcgs.append(ndcg(order, {p: relevance(ref_by_pt[(nct, p)], trial_types[nct]) for p in pts}))
    ranking = macro(ndcgs)

    parts = {"criterion_f1": criterion, "screening_f1": screening, "evidence_f1": evidence, "ranking_ndcg": ranking}
    return {"Q": sum(WEIGHTS[k] * v for k, v in parts.items()), **parts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("answer_key")
    ap.add_argument("submission")
    a = ap.parse_args()
    trial_types = defaultdict(dict)
    for _, nct, cid in read_lines(a.answer_key):
        trial_types[nct][cid] = "inclusion" if cid.startswith("IN") else "exclusion"
    print(json.dumps({k: round(v, 4) for k, v in score(a.answer_key, a.submission, trial_types).items()}, indent=2))


if __name__ == "__main__":
    main()
