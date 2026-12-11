"""benchmark: generate the 60 heroes and score them

python src/score.py <name>                      generate + score
python src/score.py <name> --quick              first 4 requests only
python src/score.py <name> --rescore            score results/runs/<name>.jsonl again
python src/score.py <name> --set=world_sheet=false   change a setting
python src/score.py <name> --resume             continue a stopped run
python src/score.py <name> --seeds=10,11,12
"""
import csv
import json
import re
import sys
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
REQUESTS = [  #first 4 = --quick
    "A ranged weapon-damage hero with a bow and arrow.",
    "A support hero who keeps allies alive with spirit magic.",
    "A tank hero who protects a part of New York.",
    "A spirit-damage caster connected to the ritual.",
    "A close-range weapon-damage brawler who grew up in a New York street gang.",
    "A stealthy assassin who hunts targets from the rooftops.",
    "A spirit-damage caster who studies the Maelstrom.",
    "A support hero who repairs allies with occult machinery.",
    "A tank hero who used to work for Fairfax Industries.",
    "A hero who escaped from the Outer Planes.",
    "A summoner who controls small spirit creatures.",
    "A sniper with a long-range rifle and a strict code of honor.",
    "A hero who serves the Archmother.",
    "A trickster who steals rare artifacts for a living.",
    "A crowd-control hero who traps enemies with chains.",
    "A former journalist who uncovered something dangerous.",
    "A hero from outside the United States who came to New York for the ritual.",
    "A healer who works in the city's underground tunnels.",
    "A mobile duelist who fights with two blades.",
    "An elderly hero with a long history in the occult underworld.",
]
SEEDS = [0, 1, 2]


def as_list(value):
    return value if isinstance(value, list) else re.findall(r"'([^']*)'", value or "")


def has_word(term, text):
    return re.search(r"\b" + re.escape(term) + r"\b", text, flags=re.I) is not None


PAGES = [json.loads(line) for line in open(HERE / "data" / "deadlock" / "pages.jsonl", encoding="utf-8")]

#real factions = "Groups" pages + aliases
REAL_FACTIONS = {"soho coven"}
for p in PAGES:
    if "Groups" in as_list(p.get("categories")) and p["title"] not in ("Brands", "Magical creatures"):
        REAL_FACTIONS.add(p["title"].lower().replace("the ", ""))
        REAL_FACTIONS.update(a.lower().replace("the ", "") for a in as_list(p.get("aliases")) if len(a) > 3)
# followers of the gods count too (Hidden King's Court...)
for p in PAGES:
    if "Lore:Gods" in as_list(p.get("categories")) and p["title"] != "Patron":
        REAL_FACTIONS.update(n.lower().replace("the ", "") for n in [p["title"]] + as_list(p.get("aliases"))
                             if len(n) > 5)
GENERIC = {"none", "neutral", "independent", "unknown", "support", "civilian", "mercenary", "local hero", "ranger",
           "hunter", "huntress", "spirit", "order", "ritual", "ritualist", "new york", "new york city", "wanderer",
           "bounty hunter", "freelance", "freelancer", "vigilante", "solo"}

# lore term -> page
META_PAGES = {"Lore", "Storyline", "Hero backstories", "Brands", "Minor characters", "Magical creatures",
              "United States of America"}
TOO_GENERIC = {"ancient", "ancients", "god", "hell", "king", "map", "menu", "novel", "jar", "urn", "idol", "throne",
               "thrones", "titan", "titans", "amber", "sapphire", "bald", "demons", "announcer", "adversary", "nexus",
               "nexuses", "shopkeep", "shopkeeper", "deep", "library", "hideout", "oracle", "visual novel",
               "visual novels"}
LORE_TERMS = {}
for p in PAGES:
    if p.get("entity_type") == "other" and p["title"] not in META_PAGES and "visual novel" not in p["title"]:
        for term in [p["title"]] + as_list(p.get("aliases")):
            term = term.lower().replace("the ", "").strip()
            if len(term) > 3 and term not in TOO_GENERIC:
                LORE_TERMS[term] = p["title"]
LORE_TERMS.update({"ritual": "Ritual", "new york": "New York"})

HEROES = sorted({p["entity"] for p in PAGES if p.get("entity_type") == "hero" and p.get("role") == "base"})
HERO_NAMES = {}  # name part -> hero
for p in PAGES:
    if p.get("entity_type") == "hero" and p.get("role") == "base":
        for n in [p["entity"]] + p["entity"].split() + as_list(p.get("aliases")):
            if len(n) > 3 and n.lower() not in {"lady", "the doorman", "deadman", "nurse", "grey", "king"}:
                HERO_NAMES[n.lower()] = p["entity"]

# all words in the wiki, to find invented names
WIKI_WORDS = set()
for p in PAGES:
    WIKI_WORDS.update(re.findall(r"[a-z]+", (p["title"] + " " + p["wikitext"] + " " + (p.get("official_lore") or "")
                                              + " " + " ".join(as_list(p.get("aliases")))).lower()))

#real places, these are fine
REAL_WORLD = {"kyoto", "tokyo", "kagoshima", "bowery", "brooklyn", "manhattan", "harlem", "queens", "bronx",
              "adirondacks", "tahoe", "vermont", "navy", "river", "lake", "valley", "northern", "southern", "ninth",
              "westside", "waterfront"}

#same as banned_names in heroes.py
STOCK_NAMES = ["Elara", "Elias", "Lysandra", "Silas", "Kael", "Seraphine", "Lyra", "Aria", "Vex", "Vey", "Vale",
               "Vane", "Vance", "Voss", "Vire", "Vesper", "Thorne", "Thorn"]


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def stock_name(name):
    """Name parts that are a stock name or a small respelling of one (Virel ~ Vire, Vonn ~ Voss)."""
    hits = []
    for part in re.findall(r"[a-z]+", name.lower()):
        for s in STOCK_NAMES:
            s = s.lower()
            if part == s or (len(part) > 2 and part[:2] == s[:2] and edit_distance(part, s) <= 1 + (len(s) > 3)):
                hits.append(f"{part}~{s}")
                break
    return hits


RELATIVE = r"(son|daughter|brother|sister|cousin|niece|nephew|father|mother|wife|husband|child|grandson|" \
           r"granddaughter|grandchild|descendant|twin|sibling|heir|apprentice|protege|protégé|student)"
CLICHES = ["fiercely independent", "fiercely loyal", "stop at nothing", "soft spot", "piercing", "emerald",
           "a force to be reckoned with", "unwavering", "haunted by"]
FIELDS = ["name", "faction", "role", "appearance", "background", "personality", "abilities"]


def valid(h):
    return (isinstance(h, dict) and all(isinstance(h.get(f), str) and h[f].strip() for f in FIELDS[:-1])
            and isinstance(h.get("abilities"), list) and len(h["abilities"]) == 4
            and all(isinstance(a, dict) and a.get("name") and a.get("description") for a in h["abilities"]))


def faction_kind(faction):
    name = faction.lower().replace("the ", "").strip(" .,'")
    singular = name[:-1] if name.endswith("s") else name
    if any(has_word(f, name) or has_word(f, singular) for f in REAL_FACTIONS):
        return "real"
    if name in GENERIC or name.split("/")[0] in GENERIC:
        return "generic"
    return "invented"


def invented_names(h):
    """Capitalised words in the story (not at a sentence start) that never appear in the wiki,
    ignoring the hero's own name and ability names, which are supposed to be new."""
    own = set(re.findall(r"[a-z]+", (h["name"] + " " + " ".join(a["name"] for a in h["abilities"])).lower()))
    text = " ".join([h["background"], h["personality"], h["appearance"]])
    found = set()
    for m in re.finditer(r"\b([A-Z][a-z]{2,})\b", text):
        before = text[:m.start()].rstrip(" \"'“(")
        if not before or before[-1] in ".!?:\n":  #start of a sentence
            continue
        w = m.group(1).lower()
        if w.endswith("s") and w[:-1] in WIKI_WORDS:  # plural
            continue
        if w not in WIKI_WORDS and w not in own and w not in REAL_WORLD:
            found.add(m.group(1))
    return sorted(found)


def check(h, request):
    if not valid(h):
        return {"valid": False}
    story = " ".join([h["background"], h["personality"]])
    name_parts = [n for n in [h["name"]] + h["name"].split() if len(n) > 3]
    reused = sorted({HERO_NAMES[n.lower()] for n in name_parts if n.lower() in HERO_NAMES})
    mentioned = sorted({hero for hero in HEROES if has_word(hero, story)})
    relative = sorted({hero for hero in mentioned
                       if re.search(RELATIVE + r" of (the )?" + re.escape(hero), story, flags=re.I)
                       or re.search(re.escape(hero) + r"'s " + RELATIVE, story, flags=re.I)})
    lore = sorted({page for term, page in LORE_TERMS.items() if has_word(term, story) and not has_word(term, request)})
    bg = len(h["background"].split())
    return {
        "valid": True,
        "name": h["name"],
        "faction": h["faction"],
        "faction_kind": faction_kind(h["faction"]),
        "lore_pages": lore,
        "invented": invented_names(h),
        "name_reuse": reused,
        "relative_of": relative,  # "Yamato's son"
        "stock_name": stock_name(h["name"]),
        "heroes_mentioned": mentioned,
        "bg_words": bg,
        "bg_ok": 150 <= bg <= 250,
        "cliches": [c for c in CLICHES if c in json.dumps(h).lower()],
    }


# scores out of 100, invalid hero = 0
def hero_scores(c):
    if not c["valid"]:
        return {"format": 0, "consistency": 0, "novelty": 0}
    return {
        "format": 100 * (1 + c["bg_ok"]) / 2,
        "consistency": 100 * ((c["faction_kind"] == "real")
                              + min(len(c["lore_pages"]), 3) / 3
                              + (1 - min(len(c["invented"]), 5) / 5)) / 3,
        "novelty": 100 * ((not c["name_reuse"]) + (not c["relative_of"]) + (not c["cliches"])
                          + (not c.get("stock_name"))) / 4,
    }


def trigrams(text):
    w = re.findall(r"[a-z']+", text.lower())
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


STOP = {"the", "of", "and", "a", "an", "in", "his", "her", "their", "was", "who", "with", "from", "for", "to"}


def top_share(items):
    """(most common item, share of heroes that have it)"""
    if not items:
        return None, 0
    item, count = Counter(items).most_common(1)[0]
    return item, count


def run_scores(heroes, checks):
    ok = [(h, c) for h, c in zip(heroes, checks) if c["valid"]]
    n = len(ok)
    if n < 2:
        return {"diversity": 0}
    sims = [len(a & b) / max(1, len(a | b))
            for a, b in combinations([trigrams(h["background"]) for h, _ in ok], 2)]

    #first 4 letters of the first name (Elara Vex = Elara Vey)
    stems = [c["name"].split()[0].lower()[:4] for _, c in ok]
    name_stems = len(set(stems)) / n

    # capped at 10, there are only 10 real factions
    distinct = len({c["faction"].lower().replace("the ", "").strip() for _, c in ok})
    factions = min(1.0, distinct / min(n, 10))
    fwords = [w for _, c in ok for w in {x for x in re.findall(r"[a-z]{3,}", c["faction"].lower()) if x not in STOP}]
    faction_word, faction_count = top_share(fwords)

    # first 2 words that are not the name
    openings = []
    for h, c in ok:
        name = set(re.findall(r"[a-z]+", c["name"].lower()))
        w = [x for x in re.findall(r"[a-z']+", h["background"].lower())[:8] if x not in name]
        openings.append(" ".join(w[:2]))
    opening, opening_count = top_share(openings)

    return {
        "diversity": round(100 * (name_stems + factions + (1 - faction_count / n) + (1 - opening_count / n)) / 4, 1),
        "name_stems": f"{len(set(stems))}/{n}",
        "unique_factions": f"{distinct}/{n}",
        "faction_template": f"'{faction_word}' in {faction_count}/{n}",
        "opening_template": f"'{opening}' in {opening_count}/{n}",
        "repetition": round(sum(sims) / len(sims), 3),
    }


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    label, rescore = sys.argv[1], "--rescore" in sys.argv
    runs = HERE / "results" / "runs"
    runs.mkdir(exist_ok=True)
    path = runs / f"{label}.jsonl"

    settings = {}
    if rescore:
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        settings = rows[0].get("settings", {})
    else:
        import heroes as gen  # loads the model
        for arg in sys.argv[2:]:
            if arg.startswith("--set="):
                key, value = arg[len("--set="):].split("=", 1)
                if key not in gen.SETTINGS:
                    sys.exit(f"unknown setting {key}")
                try:
                    gen.SETTINGS[key] = json.loads(value)
                except json.JSONDecodeError:
                    gen.SETTINGS[key] = value
                print(f"setting {key} = {gen.SETTINGS[key]}")
        settings = gen.SETTINGS
        requests = REQUESTS[:4] if "--quick" in sys.argv else REQUESTS
        seeds = SEEDS
        for arg in sys.argv[2:]:
            if arg.startswith("--seeds="):
                seeds = [int(x) for x in arg[len("--seeds="):].split(",")]
        print(f"{len(requests)} requests x {len(seeds)} seeds {seeds} = {len(requests) * len(seeds)} heroes")
        rows, used = [], []
        part_path = path.with_suffix(".partial.jsonl")  #saved as we go
        if "--resume" in sys.argv and part_path.exists():
            rows = [json.loads(line) for line in open(part_path, encoding="utf-8") if line.strip()]
            used = [(str(x["hero"]["name"]), str(x["hero"].get("faction") or "")) for x in rows
                    if isinstance(x["hero"], dict) and x["hero"].get("name")]
            print(f"resuming: {len(rows)} heroes already done")
        done = {(x["request"], x["seed"]) for x in rows}
        partial = open(part_path, "a" if rows else "w", encoding="utf-8")
        for r, request in enumerate(requests):
            for seed in seeds:
                if (r, seed) in done:
                    continue
                t = time.time()
                hero, text, sources = gen.make_hero(request, seed, used)
                if isinstance(hero, dict) and hero.get("name"):
                    used.append((str(hero["name"]), str(hero.get("faction") or "")))
                rows.append({"request": r, "seed": seed, "seconds": round(time.time() - t, 1),
                             "tries": gen.LAST_TRIES,
                             "sources": sources, "hero": hero, "raw": text, "settings": settings})
                print(f"request {r} seed {seed}: "
                      f"{hero['name'] if isinstance(hero, dict) and 'name' in hero else 'INVALID'}"
                      f" ({rows[-1]['seconds']}s, {gen.LAST_TRIES} tries)", flush=True)
                partial.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
                partial.flush()
        partial.close()
        print(f"average: {sum(x['seconds'] for x in rows) / len(rows):.0f}s and "
              f"{sum(x['tries'] for x in rows) / len(rows):.2f} tries per hero")
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        settings = rows[0]["settings"]

    checks = [check(row["hero"], REQUESTS[row["request"]]) for row in rows]
    scores = [hero_scores(c) for c in checks]
    run = run_scores([row["hero"] for row in rows], checks)

    print(f"\n{'#':>2} {'name':24} {'faction':28} {'kind':8} {'lore':>4} {'inv':>3} {'bg':>4} "
          f"{'fmt':>4} {'cons':>4} {'nov':>4}  flags")
    for i, (c, s) in enumerate(zip(checks, scores)):
        if not c["valid"]:
            print(f"{i:>2} INVALID (output did not parse into a full hero)")
            continue
        flags = ([f"reuses {', '.join(c['name_reuse'])}"] if c["name_reuse"] else []) + \
                ([f"stock name {', '.join(c['stock_name'])}"] if c.get("stock_name") else []) + \
                ([f"relative of {', '.join(c['relative_of'])}"] if c["relative_of"] else []) + \
                ([f"invented: {', '.join(c['invented'][:5])}"] if c["invented"] else []) + \
                ([f"cliche: {c['cliches'][0]}"] if c["cliches"] else [])
        print(f"{i:>2} {c['name'][:24]:24} {c['faction'][:28]:28} {c['faction_kind']:8} {len(c['lore_pages']):>4} "
              f"{len(c['invented']):>3} {c['bg_words']:>4} {s['format']:>4.0f} {s['consistency']:>4.0f} "
              f"{s['novelty']:>4.0f}  {'; '.join(flags)}")

    n = len(scores)
    avg = {k: round(sum(s[k] for s in scores) / n, 1) for k in ("format", "consistency", "novelty")}
    avg["diversity"] = run["diversity"]
    total = round(sum(avg.values()) / 4, 1)
    ok = [c for c in checks if c["valid"]]
    print(f"\nRUN '{label}'  TOTAL {total} / 100")
    print(f"  format {avg['format']}  consistency {avg['consistency']}  novelty {avg['novelty']}  "
          f"diversity {avg['diversity']}")
    if ok:
        print(f"  valid {len(ok)}/{n} | real faction {sum(c['faction_kind'] == 'real' for c in ok)}/{len(ok)} | "
              f"lore pages/hero {sum(len(c['lore_pages']) for c in ok) / len(ok):.1f} | "
              f"invented names/hero {sum(len(c['invented']) for c in ok) / len(ok):.1f} | "
              f"bg 150-250 {sum(c['bg_ok'] for c in ok)}/{len(ok)} | "
              f"reused/relative {sum(bool(c['name_reuse'] or c['relative_of']) for c in ok)}/{len(ok)}")
        print(f"  name stems {run.get('name_stems')} | factions {run.get('unique_factions')} | "
              f"faction template {run.get('faction_template')} | opening {run.get('opening_template')}")
        print("  most used lore:", Counter(t for c in ok for t in c["lore_pages"]).most_common(6))
        print("  most invented:", Counter(t for c in ok for t in c["invented"]).most_common(8))
    print("""
  format      = valid hero + background 150-250 words
  consistency = real faction + uses real lore pages (up to 3) + few names the wiki never mentions
  novelty     = name is not an existing hero + not a relative of one + no stock cliches
  diversity   = across the run: different first names (first 4 letters), different factions,
                factions not sharing one word ("Order of..."), backgrounds not opening the same way""")

    log = HERE / "results" / "runs.csv"
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "label", "total", "format", "consistency", "novelty", "diversity",
                        "valid", "n", "settings"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M"), label + (" (rescore)" if rescore else ""), total,
                    avg["format"], avg["consistency"], avg["novelty"], avg["diversity"], len(ok), n,
                    json.dumps(settings)])
    print(f"\nsaved results/runs/{label}.jsonl, added a line to results/runs.csv")


if __name__ == "__main__":
    main()
