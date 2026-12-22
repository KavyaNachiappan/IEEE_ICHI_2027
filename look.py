import pandas as pd
from pathlib import Path

for p in sorted(Path("data/omop").glob("*.parquet")):
    df = pd.read_parquet(p)
    print("\n==", p.stem, df.shape)
    print(list(df.columns))
    print(df.head(2).to_string())

for p in Path("data/trials").glob("*.txt"):
    print("\n==", p.name)
    print(p.read_text()[:4000])

notes = pd.read_json("data/notes.jsonl", lines=True)
print("\n== first note")
print(notes.iloc[0].note_text) 