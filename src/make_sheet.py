"""makes world_sheet.txt: one line per faction and per place (title + first 30 words)
python src/make_sheet.py [--force]
"""
import re
import sys
from pathlib import Path

from heroes import CHUNKS, DATA, GAME, PAGES, as_list

HERE = Path(__file__).resolve().parent.parent
SKIP = {"Lore", "Storyline", "Hero backstories", "Brands", "Minor characters", "Magical creatures",
        "United States of America", "Hideout", "The Library"}  # menu pages


def first_words(title, n=30):
    for t, text in CHUNKS:
        if t.split(" > ")[0] == title:
            text = re.sub(r"To make this page easier to read[^.]*\.", "", text)
            return " ".join(text.split()[:n]) + "..."
    return ""


def main():
    factions = [p["title"] for p in PAGES if {"Groups", "Factions"} & set(as_list(p.get("categories")))
                and p["title"] not in ("Brands", "Magical creatures")]
    places = [p["title"] for p in PAGES if p.get("entity_type") == "other" and p["title"] not in SKIP
              and p["title"] not in factions and "visual novel" not in p["title"] and first_words(p["title"])]

    if GAME != "deadlock":  #apex wiki has a lot of junk pages
        noise = re.compile(r"Players can find|game mode|utilizes|Collection Event|animated short|released on|"
                           r"map used|hero shooter game|Various Factions exist", re.I)
        factions = [t for t in factions if not noise.search(first_words(t))]
        cats = {p["title"]: set(as_list(p.get("categories"))) for p in PAGES}
        places = [t for t in places if not noise.search(first_words(t))
                  and not cats.get(t, set()) & {"Characters", "Weapons", "Quests", "Comics"}
                  and not re.match(r"Season \d|.*(Trailer|Comics|Mobile|Stories)", t)
                  and t not in {"Creatures", "Heirloom", "Loot Bunker", "Planets and systems", "Transition"}]

    sheet = ("Real factions and groups (a hero's faction should be one of these, or none):\n"
             + "\n".join(f"- {t}: {first_words(t)}" for t in factions)
             + "\n\nReal places, beings and events:\n" + "\n".join(f"- {t}: {first_words(t)}" for t in places))

    path = DATA / "world_sheet.txt"
    if path.exists() and "--force" not in sys.argv:  # has hand edits
        sys.exit(f"{path} already exists (it may have hand edits): pass --force to overwrite it")
    path.write_text(sheet, encoding="utf-8")
    print(f"saved world_sheet.txt: {len(factions)} factions, {len(places)} places/beings/events, "
          f"{len(sheet.split())} words")


if __name__ == "__main__":
    main()
