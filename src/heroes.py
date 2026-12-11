import json
import os
import random
import re
import sys
from pathlib import Path

# flash attention on AMD, has to be set before importing torch
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent.parent
#GAME=apex to use the apex wiki instead
GAME = os.environ.get("GAME", "deadlock")
DATA = HERE / "data" / GAME
GAME_TITLE = {"deadlock": "Deadlock", "apex": "Apex Legends"}.get(GAME, GAME)

SETTINGS = {
    "model": "qwen3_4b",  # folder in models/ or a HF name
    "world_sheet": True,
    "shuffle_sheet": True,
    "relation_sheet": False,
    "avoid_repeats": True,
    "banned_names": ["Elara", "Elias", "Lysandra", "Silas", "Kael", "Seraphine", "Lyra", "Aria",
                     "Vex", "Vey", "Vale", "Vane", "Vance", "Voss", "Vire", "Vesper", "Thorne", "Thorn"],
    "max_tries": 3,
    "faction_cap": 8,  # 0 = off
    "banned_openings": ["was once"],
    "opening_styles": True,
    "retrieval": "tfidf",  # or "words"
    # test heroes are hidden from the model (see loo.py)
    "test_heroes": ["Mina", "Vindicta", "Viscous", "Kelvin", "Holliday", "Calico", "Sinclair", "Wraith"]
                   if GAME == "deadlock" else [],
    "k": 6,
    "section_words": 300,
    "retrieved_words": 0,  #0 = no limit
    "temperature": 0.8,
    "top_p": 0.9,
    "repetition_penalty": 1.05,
    "max_new_tokens": 1200,
    "flash_attention": os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] == "1",
    "parallel": 3,  # best of n
    "static_cache": True,
}
SYSTEM = (f"You design new playable heroes for the video game {GAME_TITLE}. The hero must fit the lore you are given "
          "(use real factions, places and events from it), but must NOT be a copy, rename or relative of an "
          "existing hero. Answer with only a JSON object with the fields name, faction, role, appearance, "
          "background (150-250 words), personality and abilities (a list of exactly 4 objects with name and "
          "description).")
REMINDER = "Write a background of 150-250 words. Do not copy an existing hero."


def clean(text):
    text = re.sub(r"\{\{(HeroIcon|PageRef)\|(name=)?([^|}]+)[^}]*\}\}", r"\3", text)  # keep the names
    for _ in range(3):
        text = re.sub(r"\{\{[^{}]*\}\}", "", text)
    text = re.sub(r"\[\[(File|Image):[^\]]*\]\]", "", text)
    text = re.sub(r"<ref.*?</ref>", "", text, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\[\[[^\]]*\|([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"\[\[([^\]]*)\]\]", r"\1", text)
    return " ".join(text.replace("'''", "").replace("''", "").split())


PAGES = [json.loads(line) for line in open(DATA / "pages.jsonl", encoding="utf-8")]

#one chunk = one section of a page
CHUNKS = []
for page in PAGES:
    if page.get("official_lore"):
        CHUNKS.append((page["title"] + " > Official lore", clean(page["official_lore"])))
    parts = re.split(r"\n==+ *(.*?) *==+\n", page["wikitext"])
    CHUNKS.append((page["title"] + " > Intro", clean(parts[0])))
    for i in range(1, len(parts), 2):
        CHUNKS.append((page["title"] + " > " + clean(parts[i]), clean(parts[i + 1])))
CHUNKS = [c for c in CHUNKS if len(c[1].split()) >= 20]


def as_list(value):
    return value if isinstance(value, list) else re.findall(r"'([^']*)'", value or "")


def test_pattern():
    names = SETTINGS["test_heroes"]
    return re.compile(r"\b(" + "|".join(re.escape(n) for n in names) + r")\b") if names else None


def mask_test_heroes(text):
    pat = test_pattern()
    return pat.sub("someone", text) if pat else text


def held_out(chunk):
    page = chunk[0].split(" > ")[0].split("/")[0]
    pat = test_pattern()
    return page in SETTINGS["test_heroes"] or (pat is not None and pat.search(chunk[0] + " " + chunk[1]) is not None)


def world_sheet(seed=0):
    path = DATA / "world_sheet.txt"
    if not path.exists():
        raise FileNotFoundError("world_sheet.txt is missing: run  python src/make_sheet.py  first")
    text = mask_test_heroes(path.read_text(encoding="utf-8"))
    if not SETTINGS["shuffle_sheet"]:
        return text
    rng = random.Random(seed)
    blocks = []
    for block in text.split("\n\n"):  # factions, places
        header, *lines = block.split("\n")
        rng.shuffle(lines)
        blocks.append("\n".join([header] + lines))
    return "\n\n".join(blocks)


def words(text):
    return set(re.findall(r"[a-z]{4,}", text.lower()))


# tfidf retrieval like in lab 9, only on lore sections
NOT_LORE = {"Gallery", "Trivia", "References", "Navigation", "Removed Lore", "Removed character interactions",
            "Character Interactions", "Update history", "3D models", "Typography", "Weapon", "Abilities",
            "Street Brawl", "Item Draft", "Weapon Mastery"}
GAMEPLAY_PAGES = {p["title"] for p in PAGES if (p["entity_type"] == "hero" and p["role"] == "base")
                  or "Weapons" in as_list(p.get("categories"))}
OVERVIEW_PAGES = {"Lore", "Storyline", "Hero backstories", "Brands", "Minor characters", "Magical creatures",
                  "United States of America", "Hideout", "The Library"}
GAMEPLAY_SECTION = re.compile(r"\d|abilit|damage|item|stats|mechanic|upgrade|patch|tips|removed", re.I)
LORE_CHUNKS = [c for c in CHUNKS
               if c[0].split(" > ")[0] not in GAMEPLAY_PAGES | OVERVIEW_PAGES
               and "visual novel" not in c[0].split(" > ")[0]
               and c[0].split(" > ", 1)[1] not in NOT_LORE
               and not GAMEPLAY_SECTION.search(c[0].split(" > ", 1)[1])]
REQUEST_WORDS = {"hero", "heroes", "deadlock", "playable", "character", "new", "legend", "legends", "apex"}
_tfidf = None


def tfidf_search(request, k):
    global _tfidf
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    if _tfidf is None:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        pool = [c for c in LORE_CHUNKS if not held_out(c)]
        vec = TfidfVectorizer(stop_words=list(ENGLISH_STOP_WORDS | REQUEST_WORDS), sublinear_tf=True)
        _tfidf = (vec, vec.fit_transform([t + " " + x for t, x in pool]), pool)
    vec, matrix, pool = _tfidf
    scores = cosine_similarity(vec.transform([request]), matrix)[0]
    return [pool[i] for i in scores.argsort()[::-1][:k]]


def lore_for(request, seed=0):
    if SETTINGS["retrieval"] == "tfidf":
        best = tfidf_search(request, SETTINGS["k"])
    else:
        req = words(request)
        pool = [c for c in CHUNKS if not held_out(c)]
        best = sorted(pool, key=lambda c: len(req & words(c[0] + " " + c[1])), reverse=True)[:SETTINGS["k"]]
    texts, budget = [], SETTINGS.get("retrieved_words") or 10 ** 9
    for t, x in best:
        cut = x.split()[:min(SETTINGS["section_words"], budget)]
        if not cut:
            break
        texts.append(f"[{t}]\n{' '.join(cut)}")
        budget -= len(cut)
    lore = "\n\n".join(texts)
    if SETTINGS["relation_sheet"]:
        path = DATA / "relations_sheet.txt"
        if not path.exists():
            raise FileNotFoundError("relations_sheet.txt is missing: run  python src/graph_sheet.py  first")
        lore = mask_test_heroes(path.read_text(encoding="utf-8")) + ("\n\n" + lore if lore else "")
    if SETTINGS["world_sheet"]:
        lore = world_sheet(seed) + ("\n\n" + lore if lore else "")
    return lore, [t for t, _ in best]


tok = model = None


def login_to_hugging_face():
    # same as in the labs
    from dotenv import load_dotenv
    from huggingface_hub import login
    load_dotenv(HERE / ".env")
    key = os.environ.get("HUGGINGFACE_API_KEY")
    if key and not key.startswith("hf_xxx"):
        login(key)
    else:
        print("No HUGGINGFACE_API_KEY in .env: only public (non-gated) models can be downloaded.")


def load():
    global tok, model
    if model is None:
        name = SETTINGS["model"]
        local = HERE / "models" / name
        if local.exists():
            source = local
        else:
            login_to_hugging_face()
            source = name
        tok = AutoTokenizer.from_pretrained(source)
        model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16).to("cuda")


def chat_prompt(system, user):
    # gemma has no system role
    try:
        return tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                       add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except Exception:
        return tok.apply_chat_template([{"role": "user", "content": system + "\n\n" + user}],
                                       add_generation_prompt=True, tokenize=False, enable_thinking=False)


def variety_rules(used, seed=0):
    lines = []
    if SETTINGS["banned_names"]:
        lines.append("Do not use these overused names: " + ", ".join(SETTINGS["banned_names"]) + ".")
    if SETTINGS["avoid_repeats"] and used:
        names = sorted({str(n) for n, _ in used if n})
        factions = sorted({str(f) for _, f in used if f})
        lines.append("Heroes already created (do not reuse their first names or surnames, and make this one clearly "
                     "different): " + ", ".join(names) + ".")
        lines.append("Factions already used: " + ", ".join(factions)
                     + ". Prefer a different faction unless the request clearly belongs to one of these.")
    full = full_factions(used)
    if full:
        lines.append("These factions already have enough heroes, do NOT use them: " + ", ".join(full) + ".")
    if SETTINGS["banned_openings"]:
        lines.append("Do not start the background with: " + ", ".join(f'"{o}"' for o in SETTINGS["banned_openings"])
                     + ".")
    if SETTINGS.get("opening_styles"):
        lines.append(OPENINGS[(len(used) + seed) % len(OPENINGS)])
    return "\n".join(lines)


#Otherwise they all start with "In the..."
OPENINGS = [
    "Open the background with the hero's name followed by an action they took.",
    "Open the background with a year or a date.",
    "Open the background with a short line of dialogue from someone who knew the hero.",
    "Open the background with a rumor people tell about the hero.",
    "Open the background with the hero's job or trade before the Maelstrom changed things." if GAME == "deadlock"
    else "Open the background with the hero's job or trade before they became a fighter.",
    "Open the background with a sound, smell or object tied to the hero.",
    "Open the background with the thing the hero lost.",
    "Open the background with how the city sees the hero today.",
]


def faction_key(faction):
    return re.sub(r"^the ", "", str(faction or "").lower().strip())


def full_factions(used):
    if not SETTINGS["faction_cap"] or not used:
        return []
    counts = {}
    for _, f in used:
        counts[faction_key(f)] = counts.get(faction_key(f), 0) + 1
    names = {faction_key(f): str(f) for _, f in used}
    return sorted(names[k] for k, n in counts.items() if k and n >= SETTINGS["faction_cap"])


def problems(hero, used):
    from score import stock_name, valid
    if not valid(hero):
        return ["Answer with one valid JSON object with all the fields and exactly 4 abilities."]
    found = []
    words = len(hero["background"].split())
    if not 150 <= words <= 250:
        found.append(f"The background was {words} words; it must be 150-250 words.")
    stock = stock_name(hero["name"]) if SETTINGS["banned_names"] else []
    first_name = (re.findall(r"[a-z]+", re.sub(r"^(dr|mr|mrs|ms|lady|lord|father|sister)\.? ", "",
                                                hero["name"].lower())) or [""])[0]
    if first_name and first_name in {(re.findall(r"[a-z]+", str(n).lower()) or [""])[0] for n, _ in used}:
        found.append(f"The first name {first_name.title()} was already used in this run; pick a new first name.")
    if stock:
        found.append(f"The name {hero['name']} is too close to an overused name ({', '.join(stock)}); "
                     "pick a clearly different name.")
    if faction_key(hero["faction"]) in {faction_key(f) for f in full_factions(used)}:
        found.append(f"The faction {hero['faction']} is full; pick another faction.")
    first = " ".join(re.findall(r"[a-z']+", hero["background"].lower())[:8])
    name = set(re.findall(r"[a-z]+", hero["name"].lower()))
    first = " ".join(w for w in first.split() if w not in name)
    for o in SETTINGS["banned_openings"]:
        if first.startswith(o):
            found.append(f'The background starts with "{o}"; start differently.')
    return found


LAST_TRIES = 1


def sample(ids, n):
    # prefill once and copy the kv cache n times, then decode the n answers in one batch
    kw = dict(do_sample=True, max_new_tokens=SETTINGS["max_new_tokens"], temperature=SETTINGS["temperature"],
              top_p=SETTINGS["top_p"], repetition_penalty=SETTINGS["repetition_penalty"])
    static = SETTINGS.get("static_cache")
    if n == 1:
        return model.generate(ids, **kw,
                              **({"cache_implementation": "static", "disable_compile": True} if static else {}))
    from transformers import DynamicCache, StaticCache
    cache = (StaticCache(config=model.config, max_cache_len=ids.shape[1] + kw["max_new_tokens"])
             if static else DynamicCache())
    with torch.no_grad():
        model(ids[:, :-1], past_key_values=cache, use_cache=True)
    if static:  # no batch_repeat_interleave for StaticCache
        for layer in cache.layers:
            layer.keys, layer.values = layer.keys.repeat_interleave(n, 0), layer.values.repeat_interleave(n, 0)
            layer.batch_size = n
    else:
        cache.batch_repeat_interleave(n)
    return model.generate(ids.repeat(n, 1), past_key_values=cache, **kw,
                          **({"disable_compile": True} if static else {}))


def make_hero(request, seed=0, used=None):
    """returns hero, raw text, sources. used = (name, faction) of the heroes made before"""
    global LAST_TRIES
    load()
    used = used or []
    lore, sources = lore_for(request, seed)
    extra = variety_rules(used, seed)
    base = f"{GAME_TITLE} lore:\n\n{lore}\n\n---\nRequest: {request}\n{REMINDER}" + (f"\n{extra}" if extra else "")
    best, feedback = None, []
    n = max(1, SETTINGS.get("parallel", 1))
    check = SETTINGS.get("max_tries", 1) > 1 or n > 1
    for attempt in range(max(1, SETTINGS.get("max_tries", 1))):
        user = base + ("\nYour previous attempt had problems: " + " ".join(feedback) if feedback else "")
        ids = tok(chat_prompt(SYSTEM, user), return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
        torch.manual_seed(seed + 1000 * attempt)
        out = sample(ids, n)
        round_best = None
        for row in out:
            text = tok.decode(row[ids.shape[1]:], skip_special_tokens=True)
            answer = text.split("</think>")[-1]
            m = re.search(r"\{.*\}", answer, flags=re.S)
            try:
                hero = json.loads(m.group(0)) if m else None
            except json.JSONDecodeError:
                hero = None
            found = problems(hero, used) if check else []
            if round_best is None or len(found) < len(round_best[2]):  #keep the one with the fewest problems
                round_best = (hero, text, found)
        hero, text, feedback = round_best
        if best is None or len(feedback) < best[3]:
            best = (hero, text, attempt + 1, len(feedback))
        if not feedback:
            break
    LAST_TRIES = attempt + 1
    return best[0], best[1], sources


if __name__ == "__main__" and len(sys.argv) > 1:
    # python src/heroes.py "a sniper from the Underground" demo
    import time
    request, label = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "demo")
    t = time.time()
    hero, text, sources = make_hero(request, 0)
    row = {"request": 0, "seed": 0, "seconds": round(time.time() - t, 1), "tries": LAST_TRIES,
           "request_text": request, "sources": sources, "hero": hero, "raw": text, "settings": SETTINGS}
    (HERE / "results" / "runs").mkdir(exist_ok=True)
    (HERE / "results" / "runs" / f"{label}.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\n",
                                                               encoding="utf-8")
    print(json.dumps(hero, indent=2, ensure_ascii=False) if hero else text)
    print(f"\n{row['seconds']}s, {LAST_TRIES} tries -> results/runs/{label}.jsonl")
elif __name__ == "__main__":
    print(f"{len(CHUNKS)} wiki sections loaded. Describe a hero (empty line to quit).\n")
    used, seed = [], 0
    while True:
        request = input("Request: ").strip()
        if not request:
            break
        hero, text, _ = make_hero(request, seed, used)
        seed += 1
        if isinstance(hero, dict) and hero.get("name"):
            used.append((hero["name"], hero.get("faction", "")))
        print(json.dumps(hero, indent=2, ensure_ascii=False) if hero else text, "\n")
