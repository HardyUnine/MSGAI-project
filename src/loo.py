"""Leave-one-out test: can the generator rebuild a hero it has never been shown?

    python src/loo.py tfidf            8 test heroes x 3 seeds = 24 heroes, compared with the real ones
    python src/loo.py tfidf --rescore  re-compare the saved heroes (no GPU)

The test heroes are SETTINGS["test_heroes"] in heroes.py: their pages, and every wiki section that names them, never
reach the model. For each one we send a request made from its wiki description WITHOUT its name
("A hero: a psychic sea anemone whose home in the Bermuda Triangle ...") and compare what comes back with the real hero:

  faction_match   the generated faction is the real hero's faction
  lore_recall     share of the real hero's lore pages (places, groups, events) that the generated story also uses
  word_recall     share of the real backstory's content words (5+ letters) that the generated story also uses
  name_leak       the model wrote the real hero's name, i.e. it knew the hero already (memorised, not rebuilt)

This is the only test with a real reference answer, so it is a sanity check for the other scores.
Results are appended to loo.csv.
"""
import csv
import json
import re
import sys
import time
from pathlib import Path

import score as S
from heroes import CHUNKS, PAGES, SETTINGS, as_list

HERE = Path(__file__).resolve().parent.parent   # the project folder (the scripts live in src/)
SEEDS = [0, 1, 2]
TEST = SETTINGS["test_heroes"]
BY_TITLE = {p["title"]: p for p in PAGES}

# faction name or alias -> the faction's page title
FACTION_OF = {}
for p in PAGES:
    if "Groups" in as_list(p.get("categories")) and p["title"] not in ("Brands", "Magical creatures"):
        for n in [p["title"]] + as_list(p.get("aliases")):
            if len(n) > 3:
                FACTION_OF[n.lower().replace("the ", "").strip()] = p["title"]


def which_faction(text):
    t = text.lower().replace("the ", "")
    for name in sorted(FACTION_OF, key=len, reverse=True):
        if S.has_word(name, t):
            return FACTION_OF[name]
    return None


def page_text(title):
    return " ".join(x for t, x in CHUNKS if t.split(" > ")[0] == title)


def content_words(text, drop=()):
    return {w for w in re.findall(r"[a-z]{5,}", text.lower())} - set(drop)


def gold(hero):
    """The real hero: a nameless description to ask for, and what a faithful answer should contain."""
    own = [hero] + [a for a in as_list(BY_TITLE[hero].get("aliases")) if len(a) > 3]
    mask = re.compile(r"\b(" + "|".join(re.escape(n) for n in own) + r")\b")
    intro = next(x for t, x in CHUNKS if t == f"{hero} > Intro")
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", intro) if s.strip()]
    desc = sentences[1] if len(sentences) > 1 else sentences[0]
    desc = re.sub(r"^(He|She|They|It) (is|are) ", "", mask.sub("someone", desc)).rstrip(".")
    lore = page_text(f"{hero}/Lore")
    counts = {}
    for name, title in FACTION_OF.items():
        counts[title] = counts.get(title, 0) + len(re.findall(r"\b" + re.escape(name) + r"\b", lore.lower()))
    best = max(counts, key=counts.get)
    official = BY_TITLE[f"{hero}/Lore"].get("official_lore") or lore
    return {
        "hero": hero,
        "request": f"A hero: {desc[0].upper() + desc[1:]}.",
        "faction": best if counts[best] >= 2 else None,           # None = no clear faction in the lore
        "lore_pages": sorted({page for term, page in S.LORE_TERMS.items() if S.has_word(term, lore)}),
        "words": sorted(content_words(official, drop=[n.lower() for n in own])),
        "names": own,
    }


def compare(h, g):
    if not S.valid(h):
        return {"valid": False}
    story = h["background"] + " " + h["personality"]
    made = {page for term, page in S.LORE_TERMS.items() if S.has_word(term, story)}
    return {
        "valid": True,
        "name": h["name"],
        "faction": h["faction"],
        "name_leak": any(S.has_word(n, h["name"]) for n in g["names"]),
        "faction_match": (which_faction(h["faction"]) == g["faction"]) if g["faction"] else None,
        "lore_recall": len(made & set(g["lore_pages"])) / len(g["lore_pages"]) if g["lore_pages"] else None,
        "word_recall": len(content_words(story) & set(g["words"])) / len(g["words"]) if g["words"] else None,
    }


def mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 3) if values else None


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    label, rescore = sys.argv[1], "--rescore" in sys.argv
    path = HERE / "results" / "runs" / f"loo_{label}.jsonl"
    golds = {h: gold(h) for h in TEST}

    if rescore:
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    else:
        import heroes as gen
        for arg in sys.argv[2:]:          # --set key=value: change one setting for this run only (same as score.py)
            if arg.startswith("--set="):
                key, value = arg[len("--set="):].split("=", 1)
                try:
                    gen.SETTINGS[key] = json.loads(value)
                except json.JSONDecodeError:
                    gen.SETTINGS[key] = value
                print(f"setting {key} = {gen.SETTINGS[key]}")
        rows = []
        for hero, g in golds.items():
            for seed in SEEDS:
                t = time.time()
                out, text, sources = gen.make_hero(g["request"], seed)   # no avoid-list: each case is independent
                rows.append({"hero": hero, "seed": seed, "seconds": round(time.time() - t, 1), "request": g["request"],
                             "sources": sources, "hero_out": out, "raw": text, "settings": gen.SETTINGS})
                print(f"{hero} seed {seed}: {out.get('name') if isinstance(out, dict) else 'INVALID'} ({rows[-1]['seconds']}s)")
        path.parent.mkdir(exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    results = [compare(r["hero_out"], golds[r["hero"]]) for r in rows]
    print(f"\n{'hero':10} {'seed':>4} {'generated':24} {'faction':28} {'f.ok':>5} {'lore':>5} {'words':>5} leak")
    for r, c in zip(rows, results):
        if not c["valid"]:
            print(f"{r['hero']:10} {r['seed']:>4} INVALID")
            continue
        fm = "-" if c["faction_match"] is None else ("yes" if c["faction_match"] else "no")
        print(f"{r['hero']:10} {r['seed']:>4} {c['name'][:24]:24} {c['faction'][:28]:28} {fm:>5} "
              f"{c['lore_recall'] if c['lore_recall'] is not None else '-':>5} {c['word_recall']:.2f}  "
              f"{'YES' if c['name_leak'] else ''}")

    ok = [c for c in results if c["valid"]]
    summary = {"valid": f"{len(ok)}/{len(results)}",
               "faction_match": mean([None if c["faction_match"] is None else float(c["faction_match"]) for c in ok]),
               "lore_recall": mean([c["lore_recall"] for c in ok]),
               "word_recall": mean([c["word_recall"] for c in ok]),
               "name_leak": f"{sum(c['name_leak'] for c in ok)}/{len(ok)}"}
    print(f"\nLOO '{label}':", summary)
    print("  real factions of the test heroes:", {h: g["faction"] for h, g in golds.items()})

    log = HERE / "results" / "loo.csv"
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "label", "valid", "faction_match", "lore_recall", "word_recall", "name_leak", "settings"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M"), label + (" (rescore)" if rescore else ""), summary["valid"],
                    summary["faction_match"], summary["lore_recall"], summary["word_recall"], summary["name_leak"],
                    json.dumps(rows[0]["settings"])])
    print(f"saved results/runs/loo_{label}.jsonl, added a line to results/loo.csv")


if __name__ == "__main__":
    main()
