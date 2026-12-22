import pandas as pd

tables = ["condition_occurrence", "drug_exposure", "procedure_occurrence", "measurement", "observation"]
rows = []
for table in tables:
    name = table.split("_")[0]
    df = pd.read_parquet(f"data/omop/{table}.parquet")
    counts = df.groupby([f"{name}_concept_id", f"{name}_source_value"]).size()
    for (concept_id, code), n in counts.items():
        rows.append([table, concept_id, code, n])
    print(table, len(counts), "different codes")

pd.DataFrame(rows, columns=["table", "concept_id", "code", "rows"]).to_csv("output/codes.csv", index=False)
