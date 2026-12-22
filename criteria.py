import re
from pathlib import Path

def split_trial(path):
    found = {"IN": [], "EX": []}
    section = None
    in_list = False    # True after a line ending in ":"
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        if len(text) < 40 and "inclusion criteria" in text.lower():
            section, in_list = "IN", False
        elif len(text) < 40 and "exclusion criteria" in text.lower():
            section, in_list = "EX", False
        elif section:
            sub_point = (in_list
                         and re.search(r"[<>\u2264\u2265]", text)
                         and not re.search(r"\b(must|within)\b", text, re.I))
            if sub_point:
                found[section][-1] += " " + text
            else:
                found[section].append(text)
                in_list = text.endswith(":")
    return {f"{s}{i}": t for s, rules in found.items() for i, t in enumerate(rules, 1)}

if __name__ == "__main__":
    for path in sorted(Path("data/trials").glob("*.txt")):
        rules = split_trial(path)
        print("\n==", path.name, len(rules), "rules")
        for rule_id, text in rules.items():
            print(rule_id, text[:80])