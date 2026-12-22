"""Track 2: per patient, retrieve notes by embedding similarity and label every criterion in one LLM call."""

from common import NoteLabeler, args, load_release, write_submission

a = args()
manifest, trials = load_release(a.data)
labeler = NoteLabeler(a.data, manifest["screening_date"])
lines = []
for trial in trials:
    for pid in labeler.persons.index:
        lines += labeler.label(trial, pid)
write_submission(lines, a.out)
