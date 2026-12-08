import json
import os
import random
import re
import sys
from pathlib import Path

# Flash / memory-efficient attention on AMD (AOTriton) is "experimental" in PyTorch for ROCm and off by default.
# Without it SDPA uses the plain math path (memory grows with prompt length squared). On our RX 7800 XT it makes
# prefill 2x faster and best-of-3 generation 1.6x faster. Must be set before torch is imported; set it to 0 to compare.
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent.parent   # the project folder (the scripts live in src/)
# GAME=apex (environment variable) uses data/apex/pages.jsonl and data/apex/world_sheet.txt instead of the Deadlock
# files; the default is Deadlock, unchanged
GAME = os.environ.get("GAME", "deadlock")
DATA = HERE / "data" / GAME
GAME_TITLE = {"deadlock": "Deadlock", "apex": "Apex Legends"}.get(GAME, GAME)

# ---------- settings to tweak (score.py records them with every run)
SETTINGS = {
    # "model" = the local folder (Qwen3-4B-Instruct-2507), or a Hugging Face name such as "google/gemma-2-2b-it"
    # (downloaded once into the Hugging Face cache; gated models need HUGGINGFACE_API_KEY in .env)
    "model": "qwen3_4b",
    "world_sheet": True,       # put world_sheet.txt (made by make_sheet.py) at the top of the lore
    "shuffle_sheet": True,     # shuffle the order of factions / places per seed (no faction always on top)
    "relation_sheet": False,   # add relations_sheet.txt (made by graph_sheet.py): who is related to / member of whom
    "avoid_repeats": True,     # tell each hero the names and factions already used in this run
    "banned_names": ["Elara", "Elias", "Lysandra", "Silas", "Kael", "Seraphine", "Lyra", "Aria",
                     "Vex", "Vey", "Vale", "Vane", "Vance", "Voss", "Vire", "Vesper", "Thorne", "Thorn"],
    # FIXES (step 2): a hero that breaks a rule is generated again (new seed), telling the model what was wrong
    "max_tries": 3,            # 1 = old behaviour (keep the first answer)
    "faction_cap": 8,          # a faction used this many times in the run is closed for the rest of it (0 = off)
    "banned_openings": ["was once"],   # the background must not start like this
    "opening_styles": True,    # give each hero a different way to start its background (rotates through OPENINGS)
    "retrieval": "tfidf",     # "tfidf" (better search, lore sections only) or "words" (old: shared words, all sections)
    # TEST SPLIT: these heroes never reach the model. Their pages and every section that names them are left out
    # of retrieval, and their names are replaced by "someone" in the sheets. loo.py tests how close the model
    # gets to them from a short description (leave-one-out).
    "test_heroes": ["Mina", "Vindicta", "Viscous", "Kelvin", "Holliday", "Calico", "Sinclair", "Wraith"]
                   if GAME == "deadlock" else [],
    "k": 6,                    # wiki sections given to the model per request
    "section_words": 300,      # max words per section
    "retrieved_words": 0,      # max words of retrieved sections in total (0 = no limit); used to compare RAG methods fairly
    "temperature": 0.8,
    "top_p": 0.9,
    "repetition_penalty": 1.05,
    "max_new_tokens": 1200,
    "flash_attention": os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] == "1",   # record only: set by the line above
    "parallel": 3,            # best-of-n: sample n answers in one batch per try, keep the one with the fewest problems
    "static_cache": True,     # fixed-size KV cache: ~1.6x faster decoding here (no torch.compile: no Triton on ROCm/Windows)
}
SYSTEM = (f"You design new playable heroes for the video game {GAME_TITLE}. The hero must fit the lore you are given "
          "(use real factions, places and events from it), but must NOT be a copy, rename or relative of an "
          "existing hero. Answer with only a JSON object with the fields name, faction, role, appearance, "
          "background (150-250 words), personality and abilities (a list of exactly 4 objects with name and "
          "description).")
REMINDER = "Write a background of 150-250 words. Do not copy an existing hero."


def clean(text):
    text = re.sub(r"\{\{(HeroIcon|PageRef)\|(name=)?([^|}]+)[^}]*\}\}", r"\3", text)  # keep hero/page names
    for _ in range(3):
        text = re.sub(r"\{\{[^{}]*\}\}", "", text)                                   # drop other templates
    text = re.sub(r"\[\[(File|Image):[^\]]*\]\]", "", text)
    text = re.sub(r"<ref.*?</ref>", "", text, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\[\[[^\]]*\|([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"\[\[([^\]]*)\]\]", r"\1", text)
    return " ".join(text.replace("'''", "").replace("''", "").split())


PAGES = [json.loads(line) for line in open(DATA / "pages.jsonl", encoding="utf-8")]

# one chunk = one section of one wiki page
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
    """True if this wiki section belongs to, or mentions, a test hero."""
    page = chunk[0].split(" > ")[0].split("/")[0]
    pat = test_pattern()
    return page in SETTINGS["test_heroes"] or (pat is not None and pat.search(chunk[0] + " " + chunk[1]) is not None)


def world_sheet(seed=0):
    # built by make_sheet.py; read fresh for every hero, so hand edits to the file are used right away
    path = DATA / "world_sheet.txt"
    if not path.exists():
        raise FileNotFoundError("world_sheet.txt is missing: run  python src/make_sheet.py  first")
    text = mask_test_heroes(path.read_text(encoding="utf-8"))
    if not SETTINGS["shuffle_sheet"]:
        return text
    rng = random.Random(seed)
    blocks = []
    for block in text.split("\n\n"):              # factions block, places block
        header, *lines = block.split("\n")
        rng.shuffle(lines)
        blocks.append("\n".join([header] + lines))
    return "\n\n".join(blocks)


def words(text):
    return set(re.findall(r"[a-z]{4,}", text.lower()))


# ---------- improved retrieval (Lab 9 style): TF-IDF over lore sections only
# no gameplay pages (weapon, abilities...), no trivia, galleries, voice-line dumps or retconned lore
NOT_LORE = {"Gallery", "Trivia", "References", "Navigation", "Removed Lore", "Removed character interactions",
            "Character Interactions", "Update history", "3D models", "Typography", "Weapon", "Abilities",
            "Street Brawl", "Item Draft", "Weapon Mastery"}
GAMEPLAY_PAGES = {p["title"] for p in PAGES if (p["entity_type"] == "hero" and p["role"] == "base")
                  or "Weapons" in as_list(p.get("categories"))}     # weapon pages (Apex wiki): stats, not lore
OVERVIEW_PAGES = {"Lore", "Storyline", "Hero backstories", "Brands", "Minor characters", "Magical creatures",
                  "United States of America", "Hideout", "The Library"}       # menus and overviews, not facts
GAMEPLAY_SECTION = re.compile(r"\d|abilit|damage|item|stats|mechanic|upgrade|patch|tips|removed", re.I)  # "30:00"...
LORE_CHUNKS = [c for c in CHUNKS
               if c[0].split(" > ")[0] not in GAMEPLAY_PAGES | OVERVIEW_PAGES
               and "visual novel" not in c[0].split(" > ")[0]
               and c[0].split(" > ", 1)[1] not in NOT_LORE
               and not GAMEPLAY_SECTION.search(c[0].split(" > ", 1)[1])]
# words every request contains, which say nothing about which lore fits
REQUEST_WORDS = {"hero", "heroes", "deadlock", "playable", "character", "new", "legend", "legends", "apex"}
_tfidf = None


def tfidf_search(request, k):
    global _tfidf
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    if _tfidf is None:   # built once: one vector per lore section (title counts too), test heroes left out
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
    # same as the course lab: the key lives in .env (HUGGINGFACE_API_KEY=hf_...), never in the code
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
        if local.exists():                 # a folder next to this script, e.g. "model"
            source = local
        else:                              # a Hugging Face name, e.g. "google/gemma-2-2b-it"
            login_to_hugging_face()
            source = name
        tok = AutoTokenizer.from_pretrained(source)
        model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16).to("cuda")


def chat_prompt(system, user):
    # some models (e.g. Gemma) have no system role: then the rules go at the top of the user message
    # enable_thinking=False: Qwen3 hybrid models (e.g. Qwen/Qwen3-1.7B) answer directly; other templates ignore it
    try:
        return tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                       add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except Exception:
        return tok.apply_chat_template([{"role": "user", "content": system + "\n\n" + user}],
                                       add_generation_prompt=True, tokenize=False, enable_thinking=False)


def variety_rules(used, seed=0):
    """Extra lines against repetition: stock names, and names / factions already used in this run."""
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


# one is given per hero, in turn, so the backgrounds don't all open the same way ("In the...")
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
    """What is wrong with a generated hero (empty list = keep it). Uses the same name check as score.py."""
    from score import stock_name, valid    # the checker (does not load the model)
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


LAST_TRIES = 1   # how many tries the last make_hero needed (saved by score.py)


def sample(ids, n):
    """Generate n answers to one prompt. n > 1: read the prompt once (batch 1), copy its KV cache n times, then decode
    the n answers together in one batch. Sending the prompt n times instead would need n times the prefill memory
    (17 GB for n = 3 on our 16 GB card, so it spills to system RAM and gets 2.5x slower)."""
    kw = dict(do_sample=True, max_new_tokens=SETTINGS["max_new_tokens"], temperature=SETTINGS["temperature"],
              top_p=SETTINGS["top_p"], repetition_penalty=SETTINGS["repetition_penalty"])
    static = SETTINGS.get("static_cache")
    if n == 1:
        return model.generate(ids, **kw, **({"cache_implementation": "static", "disable_compile": True} if static else {}))
    from transformers import DynamicCache, StaticCache
    cache = StaticCache(config=model.config, max_cache_len=ids.shape[1] + kw["max_new_tokens"]) if static else DynamicCache()
    with torch.no_grad():
        model(ids[:, :-1], past_key_values=cache, use_cache=True)
    if static:                                    # StaticCache has no batch_repeat_interleave: copy the tensors by hand
        for layer in cache.layers:
            layer.keys, layer.values = layer.keys.repeat_interleave(n, 0), layer.values.repeat_interleave(n, 0)
            layer.batch_size = n
    else:
        cache.batch_repeat_interleave(n)
    return model.generate(ids.repeat(n, 1), past_key_values=cache, **kw, **({"disable_compile": True} if static else {}))


def make_hero(request, seed=0, used=None):
    """Returns (hero dict or None, raw text, titles of the wiki sections the model was given).
    used = list of (name, faction) of heroes made earlier in the same run."""
    global LAST_TRIES
    load()
    used = used or []
    lore, sources = lore_for(request, seed)
    extra = variety_rules(used, seed)
    base = f"{GAME_TITLE} lore:\n\n{lore}\n\n---\nRequest: {request}\n{REMINDER}" + (f"\n{extra}" if extra else "")
    best, feedback = None, []
    n = max(1, SETTINGS.get("parallel", 1))        # answers sampled at once (one batch) in each try
    check = SETTINGS.get("max_tries", 1) > 1 or n > 1
    for attempt in range(max(1, SETTINGS.get("max_tries", 1))):
        user = base + ("\nYour previous attempt had problems: " + " ".join(feedback) if feedback else "")
        # the chat template already contains the start token (e.g. Gemma's <bos>), so don't add it twice
        ids = tok(chat_prompt(SYSTEM, user), return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
        torch.manual_seed(seed + 1000 * attempt)   # attempt 0 = the same seed as before
        out = sample(ids, n)
        round_best = None
        for row in out:                            # best-of-n: keep the answer with the fewest problems
            text = tok.decode(row[ids.shape[1]:], skip_special_tokens=True)
            answer = text.split("</think>")[-1]    # reasoning models (Qwen3-4B-Thinking) think first: keep the answer
            m = re.search(r"\{.*\}", answer, flags=re.S)
            try:
                hero = json.loads(m.group(0)) if m else None
            except json.JSONDecodeError:
                hero = None
            found = problems(hero, used) if check else []
            if round_best is None or len(found) < len(round_best[2]):
                round_best = (hero, text, found)
        hero, text, feedback = round_best
        if best is None or len(feedback) < best[3]:
            best = (hero, text, attempt + 1, len(feedback))
        if not feedback:
            break
    LAST_TRIES = attempt + 1
    return best[0], best[1], sources


if __name__ == "__main__" and len(sys.argv) > 1:
    # one hero, saved like a benchmark run so portraits.py can draw it:
    #   python src/heroes.py "a sniper from the Underground" demo     -> results/runs/demo.jsonl
    #   python src/portraits.py demo                                  -> portraits/demo_llm_30_.../00.png
    import time
    request, label = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "demo")
    t = time.time()
    hero, text, sources = make_hero(request, 0)
    row = {"request": 0, "seed": 0, "seconds": round(time.time() - t, 1), "tries": LAST_TRIES, "request_text": request,
           "sources": sources, "hero": hero, "raw": text, "settings": SETTINGS}
    (HERE / "results" / "runs").mkdir(exist_ok=True)
    (HERE / "results" / "runs" / f"{label}.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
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
