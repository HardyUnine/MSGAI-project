#!/usr/bin/env python3
"""
Download every lore page of a game wiki (Deadlock or Apex Legends, see WIKIS) into a dated snapshot.

What it collects
  1. All pages in Category:Lore and its subcategories (Lore:Gods, Lore:Humans, ...).
     Lore:* categories are crawled too, even when they are not subcategories of Lore.
  2. The "<name>/Lore" subpage of every page found (e.g. "Kelvin/Lore"), probed directly.
     (--scan instead lists every title on the wiki: heavy, and triggers Cloudflare.)
  3. The "base" page of each /Lore subpage (e.g. "Kelvin"), for its categories and redirects (aliases).

Output (in --out, default: data/snapshot_<UTC date>/)
  pages.jsonl  one JSON object per page:
               title, pageid, ns, role ("lore" | "base"), entity, entity_type ("hero" | "other"),
               rev_id, timestamp, categories, lore_categories, species,
               infobox          hero infobox fields (release_date, pronouns, codenames, ...)
               aliases          other names of the entity (redirects to the page, abilities removed)
               abilities        ability names, from [[Hero#Ability|...]] links on the hero page
               section_redirects  redirects to a section: weapons ("Humble Pie" -> Bebop#...) or
                                NPCs without their own page ("Mildred" -> Baba/Lore#Mildred)
               is_construction  page marked {{Construction}} (incomplete)
               official_lore    expanded in-game lore text ({{#invoke:Lang|get_string|...}})
               wikitext         raw wikitext
  meta.json    snapshot time, MediaWiki version, counts, licence note

Usage
  pip install requests mwparserfromhell
  python scrape_lore.py                      # full run (Deadlock)
  python scrape_lore.py --wiki apex --limit 10 --contact <email-or-github-url>
  python scrape_lore.py --limit 10           # quick test on 10 lore pages
  python scrape_lore.py --contact <email-or-github-url>   # contact is needed to pass the wiki's filter

Text on the wiki is CC BY-SA 4.0: keep meta.json with the data and credit the wiki in the report.
"""
import argparse
import datetime as dt
import json
import pathlib
import re
import sys
import time
from collections import defaultdict

import mwparserfromhell as mwp
import requests

# One profile per wiki. Choose with --wiki (default: deadlock). To add a wiki, copy a profile.
WIKIS = {
    "deadlock": {
        "api": "https://deadlock.wiki/api.php",
        "source": "https://deadlock.wiki",
        "roots": ["Lore"],
        "root_prefix": True,  # also crawl every category starting with "Lore" (Lore:Gods, ...)
        "lore_suffix": "/Lore",  # hero lore lives on "<Hero>/Lore" subpages
        "hero_template": "infobox hero",
        "hero_categories": [],
        "abilities_section": None,
        "follow_links": 0,
        "species": {"Lore:Gods": "god", "Lore:Humans": "human", "Lore:Undead": "undead",
                    "Lore:Vampires": "vampire", "Lore:Animated objects": "animated_object"},
        "licence": "Text: CC BY-SA 4.0, The Deadlock Wiki contributors. "
                   "Deadlock is a trademark of Valve Corporation.",
    },
    "apex": {
        "api": "https://apexlegends.wiki.gg/api.php",
        "source": "https://apexlegends.wiki.gg",
        "roots": ["Legend lore", "Characters"],
        "root_prefix": False,
        "lore_suffix": " (character)",  # "Pathfinder (character)" = lore, "Pathfinder" = gameplay page
        "hero_template": None,
        "hero_categories": ["Legend lore", "Legends"],  # some legends lack "Legend lore"
        "abilities_section": "Abilities",  # abilities = headings under "== Abilities ==" on the base page
        "follow_links": 2,  # also fetch pages linked from >= 2 lore pages (places, organisations...)
        "species": {},
        "licence": "Text: CC BY-SA, Apex Legends Wiki (wiki.gg) contributors. "
                   "Apex Legends is a trademark of Electronic Arts.",
    },
}
PROFILE = WIKIS["deadlock"]
API = PROFILE["api"]
USER_AGENT = "LoreSnapshot/1.0 (university course project; python-requests)"
ROOT_CATEGORY = PROFILE["roots"][0]
SPECIES = PROFILE["species"]
SKIP_NS = {2, 3, 6, 14}  # user, user talk, file, category: never content pages


class Wiki:
    def __init__(self, sleep: float, contact: str | None = None):
        self.s = requests.Session()
        self.s.headers["User-Agent"] = (USER_AGENT.replace("python-requests", contact)
                                        if contact else USER_AGENT)
        self.s.headers["Accept"] = "application/json"
        self.sleep = sleep

    def get(self, **params) -> dict:
        params = {"format": "json", "formatversion": "2", "maxlag": "5", **params}
        for attempt in range(8):
            try:
                r = self.s.get(API, params=params, timeout=60)
                if r.status_code == 403:
                    server = r.headers.get("server", "?")
                    cf = "cf-ray" in r.headers or "cloudflare" in server.lower()
                    print(f"\n403 Forbidden (server: {server})\n"
                          f"User-Agent sent: {self.s.headers['User-Agent']}\n"
                          f"Body starts with: {r.text[:300]!r}\n", file=sys.stderr)
                    if cf:
                        print("Cloudflare challenge: too many/heavy requests. Wait ~15 min, then rerun\n"
                              "with a larger --sleep (e.g. 3). If it persists, use Special:Export\n"
                              "in your browser or ask the wiki admins for a dump.", file=sys.stderr)
                    else:
                        print("Probably the User-Agent: rerun with --contact <your email or GitHub URL>.",
                              file=sys.stderr)
                    sys.exit(1)
                if r.status_code in (429, 502, 503, 504):
                    raise requests.RequestException(f"HTTP {r.status_code}")
                r.raise_for_status()
                data = r.json()
            except (requests.RequestException, ValueError) as e:
                wait = min(60, 2 ** attempt)
                print(f"  ! {e} -> retry in {wait}s", file=sys.stderr)
                time.sleep(wait)
                continue
            if "error" in data:
                if data["error"].get("code") == "maxlag":
                    time.sleep(int(r.headers.get("Retry-After", 5)))
                    continue
                raise RuntimeError(f"API error: {data['error']}")
            time.sleep(self.sleep)
            return data
        raise RuntimeError("Too many failed requests, giving up.")

    def query(self, **params):
        """Yield every response of a query, following 'continue'."""
        cont = {}
        while True:
            data = self.get(action="query", **params, **cont)
            yield data
            if "continue" not in data:
                return
            cont = data["continue"]


def site_info(w: Wiki) -> dict:
    d = w.get(action="query", meta="siteinfo", siprop="general|namespaces")
    return d["query"]


def crawl_category(w: Wiki, root: str):
    """BFS over a category tree. Returns {page title: set of categories it was found in}."""
    page_cats, seen, queue = defaultdict(set), set(), [root]
    while queue:
        cat = queue.pop(0)
        if cat in seen:
            continue
        seen.add(cat)
        print(f"  category: {cat}")
        for d in w.query(list="categorymembers", cmtitle=f"Category:{cat}",
                         cmlimit="max", cmprop="title|ns"):
            for m in d["query"]["categorymembers"]:
                if m["ns"] == 14:
                    queue.append(m["title"].removeprefix("Category:"))
                elif m["ns"] not in SKIP_NS:
                    page_cats[m["title"]].add(cat)
    return page_cats, seen


def lore_root_categories(w: Wiki) -> list:
    """The profile's root categories, plus (if root_prefix) every category starting with the first one."""
    cats = list(PROFILE["roots"])
    if PROFILE["root_prefix"]:
        for d in w.query(list="allcategories", acprefix=ROOT_CATEGORY, aclimit="max"):
            cats += [c["category"] for c in d["query"]["allcategories"]]
    return sorted(set(cats))


def scan_lore_titles(w: Wiki, namespaces: dict) -> set:
    """All '/Lore' subpages in the main namespace + every page of a namespace named like 'Lore'."""
    lore_ns = [int(k) for k, v in namespaces.items()
               if "lore" in v.get("name", "").lower() and int(k) not in SKIP_NS]
    found, n_scanned = set(), 0
    for ns in [0] + lore_ns:
        print(f"  scanning namespace {ns} ...")
        for d in w.query(list="allpages", apnamespace=ns, aplimit="max",
                         apfilterredir="nonredirects"):
            for p in d["query"]["allpages"]:
                n_scanned += 1
                if ns != 0 or p["title"].endswith("/Lore"):
                    found.add(p["title"])
            print(f"    {n_scanned} titles scanned, {len(found)} lore pages", end="\r")
        print()
    return found


def fetch(w: Wiki, titles: list, content: bool = True) -> dict:
    """Wikitext + revision + categories + redirects (aliases) for titles, 50 per request."""
    out = {}
    for i in range(0, len(titles), 50):
        batch = titles[i:i + 50]
        print(f"  fetching {i + len(batch)}/{len(titles)}", end="\r")
        for d in w.query(titles="|".join(batch), redirects="1",
                         **({"prop": "revisions|categories|redirects",
                             "rvprop": "ids|timestamp|content", "rvslots": "main",
                             "cllimit": "max", "rdlimit": "max", "rdprop": "title|fragment"}
                         if content else {})):
            q = d["query"]
            for p in q.get("pages", []):
                if p.get("missing") or p.get("invalid"):
                    continue
                rec = out.setdefault(p["title"], {
                    "title": p["title"], "pageid": p["pageid"], "ns": p["ns"],
                    "categories": set(), "aliases": set(), "section_redirects": set()})
                if p.get("revisions"):
                    rev = p["revisions"][0]
                    rec["rev_id"] = rev["revid"]
                    rec["timestamp"] = rev["timestamp"]
                    rec["wikitext"] = rev["slots"]["main"]["content"]
                rec["categories"].update(c["title"].removeprefix("Category:")
                                         for c in p.get("categories", []))
                for r in p.get("redirects", []):
                    # a redirect to a section is not another name of the page's entity:
                    # e.g. "Humble Pie" -> "Bebop#..." (weapon), "Mildred" -> "Baba/Lore#Mildred" (NPC)
                    if r.get("fragment"):
                        rec["section_redirects"].add((r["title"], f'{p["title"]}#{r["fragment"]}'))
                    else:
                        rec["aliases"].add(r["title"])
            # a requested title that was itself a redirect is also an alias of its target
            for r in q.get("redirects", []):
                if r["to"] in out:
                    if r.get("tofragment"):
                        out[r["to"]]["section_redirects"].add((r["from"], f'{r["to"]}#{r["tofragment"]}'))
                    else:
                        out[r["to"]]["aliases"].add(r["from"])
    print()
    return out


INVOKE_RE = re.compile(r"\{\{#invoke:Lang\|get_string\|[^{}]*\}\}")


def expand_invokes(w: Wiki, calls: set) -> dict:
    """Expand {{#invoke:Lang|get_string|...}} calls (official in-game texts), 20 per request."""
    calls, out = sorted(calls), {}
    for i in range(0, len(calls), 20):
        batch = calls[i:i + 20]
        print(f"  expanding {i + len(batch)}/{len(calls)}", end="\r")
        text = "".join(f"\n@@@{j}@@@\n{c}" for j, c in enumerate(batch)) + "\n@@@END@@@"
        d = w.get(action="expandtemplates", text=text, prop="wikitext", title="Lore")
        parts = re.split(r"@@@(\d+|END)@@@", d["expandtemplates"]["wikitext"])
        for k in range(1, len(parts) - 1, 2):
            if parts[k] != "END":
                out[batch[int(parts[k])]] = parts[k + 1].strip()
    print()
    return out


def ability_names(entity: str, wikitext: str) -> set:
    """Abilities are linked from the hero page as [[Bebop#Grapple Arm|...]]: collect those anchors."""
    frags = re.findall(r"\[\[\s*" + re.escape(entity) + r"\s*#([^|\]]+)", wikitext)
    return {re.sub(r"^\(\d+\)\s*", "", f).strip() for f in frags} - {""}


def ability_headings(wikitext: str, section: str) -> set:
    """Headings one level below '== <section> ==' (Apex: '=== Void Passage ===' under '== Abilities ==')."""
    out, inside, level = set(), False, 2
    for m in re.finditer(r"^(={2,6})\s*(.*?)\s*\1\s*$", wikitext, re.M):
        lv, name = len(m.group(1)), re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", m.group(2)).strip()
        if inside and lv <= level:
            inside = False
        if not inside and name.lower() == section.lower():
            inside, level = True, lv
        elif inside and lv == level + 1 and name.lower() not in {"perks", "upgrades", "passive", "tactical",
                                                                 "ultimate", "notes", "tips"}:
            out.add(name)
    return out


def clean_value(v) -> str:
    v = re.sub(r"(?i)<br\s*/?>|\n+", "; ", str(v).strip())  # list items: "A (husband); B (daughter)"
    code = mwp.parse(v)
    for tag in code.filter_tags(recursive=False):
        if str(tag.tag).strip().lower() == "ref":
            code.remove(tag)
    out = re.sub(r"\s+", " ", code.strip_code()).strip()
    return re.sub(r"(\s*;\s*)+", "; ", out).strip("; ")


def parse_infobox(wikitext: str) -> dict:
    """Fields of {{Infobox hero}} (release_date, pronouns, codenames, ...), refs removed."""
    for t in mwp.parse(wikitext).filter_templates(recursive=True):
        if "infobox" in t.name.strip().lower():
            info = {str(p.name).strip(): clean_value(p.value) for p in t.params}
            info["_template"] = t.name.strip()
            return {k: v for k, v in info.items() if v}
    return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wiki", choices=sorted(WIKIS), default="deadlock")
    ap.add_argument("--root", action="append", default=None,
                    help="category to crawl (repeatable); replaces the profile's roots")
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--sleep", type=float, default=1.5, help="pause between requests (s)")
    ap.add_argument("--limit", type=int, default=None, help="only fetch N lore pages (testing)")
    ap.add_argument("--scan", action="store_true",
                    help="also scan ALL page titles for /Lore subpages (heavy, may trigger Cloudflare)")
    ap.add_argument("--contact", default=None,
                    help="email or URL put in the User-Agent (many wikis require one)")
    args = ap.parse_args()

    global PROFILE, API, ROOT_CATEGORY, SPECIES
    PROFILE = dict(WIKIS[args.wiki])
    if args.root:
        PROFILE["roots"] = args.root
    API, ROOT_CATEGORY, SPECIES = PROFILE["api"], PROFILE["roots"][0], PROFILE["species"]
    SUF = PROFILE["lore_suffix"]

    now = dt.datetime.now(dt.timezone.utc)
    out_dir = args.out or pathlib.Path("data") / f"{args.wiki}_snapshot_{now:%Y%m%d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    w = Wiki(args.sleep, args.contact)

    print("1/4 site info")
    info = site_info(w)
    print(f"  {info['general']['sitename']} - {info['general']['generator']}")

    print("2/4 crawling lore categories")
    page_cats, all_cats = defaultdict(set), set()
    for root in lore_root_categories(w):
        pc, seen = crawl_category(w, root)
        for t, c in pc.items():
            page_cats[t] |= c
        all_cats |= seen
    print(f"  {len(page_cats)} pages in {len(all_cats)} categories")

    lore_titles = set(page_cats)
    if args.scan:
        print("3/4 scanning all titles for /Lore subpages (many requests!)")
        lore_titles |= scan_lore_titles(w, info["namespaces"])
    else:
        # cheap: guess '<name>/Lore' for every page found; titles that don't exist are skipped
        print(f"3/4 probing '<name>{SUF}' lore pages")
        guesses = sorted({f"{t}{SUF}" for t in lore_titles if not t.endswith(SUF)})
        found = fetch(w, guesses, content=False)
        lore_titles |= set(found)
        print(f"  {len(found)} '{SUF}' pages found")
    lore_titles = sorted(lore_titles)
    if args.limit:
        lore_titles = lore_titles[:args.limit]
    base_titles = sorted({t[:-len(SUF)] for t in lore_titles if t.endswith(SUF)} - set(lore_titles))
    print(f"  {len(lore_titles)} lore pages, {len(base_titles)} base pages")

    print("4/4 downloading")
    pages = fetch(w, lore_titles + base_titles)
    linked_titles = set()
    if PROFILE["follow_links"]:
        # pages the lore text links to from several lore pages: places, organisations, events...
        skip_sec = re.compile(r"(?ms)^==\s*(appearances|references|see also|gallery|trivia)\s*==.*?(?=^==[^=]|\Z)",
                              re.I)
        votes = defaultdict(set)
        for t in lore_titles:
            wt = skip_sec.sub("", pages.get(t, {}).get("wikitext", ""))
            for m in re.finditer(r"\[\[([^\[\]|#]+)(?:#[^\[\]|]*)?(?:\|[^\[\]]*)?\]\]", wt):
                tgt = m.group(1).strip().replace("_", " ")
                if ":" in tgt or not tgt:
                    continue
                votes[tgt[0].upper() + tgt[1:]].add(t)
        known = set(pages) | {a for p in pages.values() for a in p["aliases"]}
        wanted = sorted(x for x, v in votes.items() if len(v) >= PROFILE["follow_links"] and x not in known
                        and f"{x}{SUF}" not in known)
        print(f"  following links: {len(wanted)} pages linked from >= {PROFILE['follow_links']} lore pages")
        extra = fetch(w, wanted) if wanted else {}
        for t, p in extra.items():
            if t not in pages and t + SUF not in pages:
                pages[t] = p
                linked_titles.add(t)

    print("  expanding official lore texts")
    calls = {c for p in pages.values() for c in INVOKE_RE.findall(p.get("wikitext", ""))}
    expanded = expand_invokes(w, calls) if calls else {}

    # entity = what the page is about ("Kelvin/Lore" -> "Kelvin"); merge info from base pages
    def entity(t):
        return t[:-len(SUF)] if t.endswith(SUF) else t

    by_entity = defaultdict(lambda: {"categories": set(), "aliases": set(), "abilities": set(),
                                     "section_redirects": set(), "infobox": {}})
    # lore pages first, so the entity keeps the lore page's infobox (e.g. Relatives, Homeworld)
    for p in sorted(pages.values(), key=lambda p: p["title"] in base_titles):
        e = by_entity[entity(p["title"])]
        e["categories"] |= p["categories"] | page_cats.get(p["title"], set())
        e["aliases"] |= {entity(a) for a in p["aliases"]}
        e["section_redirects"] |= p["section_redirects"]
        e["infobox"] = e["infobox"] or parse_infobox(p.get("wikitext", ""))
        if p["title"] == entity(p["title"]):  # base page lists the abilities
            e["abilities"] |= ability_names(p["title"], p.get("wikitext", ""))
            if PROFILE["abilities_section"] and p["title"] in base_titles:
                e["abilities"] |= ability_headings(p.get("wikitext", ""), PROFILE["abilities_section"])

    # Some heroes link abilities via a redirect ([[Life Drain]] instead of [[Lady Geist#Life Drain]]).
    # An alias that the hero page itself links to, or that appears as {{AbilityIcon|...}} anywhere,
    # is an ability, not a name: real names of the page's subject are never linked from that page.
    icon_names = {m.split("|")[0].strip() for p in pages.values()
                  for m in re.findall(r"\{\{AbilityIcon\|([^}]*)\}\}", p.get("wikitext", ""))}
    for ent, e in by_entity.items():
        base_wt = pages.get(ent, {}).get("wikitext", "")
        for a in e["aliases"]:
            if a in icon_names or re.search(r"\[\[\s*" + re.escape(a) + r"\s*[|\]]", base_wt):
                e["abilities"].add(a)

    n_lore = 0
    with open(out_dir / "pages.jsonl", "w", encoding="utf-8") as f:
        for title in sorted(pages):
            p = pages[title]
            ent = entity(title)
            cats = by_entity[ent]["categories"]
            role = "base" if title in base_titles else ("linked" if title in linked_titles else "lore")
            n_lore += role == "lore"
            rec = {
                "title": title, "pageid": p["pageid"], "ns": p["ns"], "role": role,
                "entity": ent, "rev_id": p.get("rev_id"), "timestamp": p.get("timestamp"),
                "categories": sorted(p["categories"]),
                "lore_categories": sorted(c for c in cats if c in PROFILE["roots"]
                                          or c.startswith(ROOT_CATEGORY + ":")),
                "species": sorted({SPECIES[c] for c in cats if c in SPECIES}),
                "entity_type": ("hero" if (PROFILE["hero_template"] and
                                           by_entity[ent]["infobox"].get("_template", "").lower()
                                           == PROFILE["hero_template"])
                                          or cats & set(PROFILE["hero_categories"]) else "other"),
                "infobox": by_entity[ent]["infobox"],
                "aliases": sorted(by_entity[ent]["aliases"] - by_entity[ent]["abilities"] - {ent}),
                "abilities": sorted(by_entity[ent]["abilities"]),
                "section_redirects": [{"name": n, "target": t}
                                      for n, t in sorted(by_entity[ent]["section_redirects"])],
                "is_construction": "{{construction" in p.get("wikitext", "").lower(),
                "official_lore": "\n\n".join(expanded[c] for c in
                                             INVOKE_RE.findall(p.get("wikitext", "")) if c in expanded),
                "wikitext": p.get("wikitext", ""),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    meta = {
        "wiki": args.wiki,
        "source": PROFILE["source"],
        "api": API,
        "snapshot_utc": now.isoformat(timespec="seconds"),
        "generator": info["general"]["generator"],
        "root_categories": PROFILE["roots"],
        "categories_crawled": sorted(all_cats),
        "n_lore_pages": n_lore,
        "n_linked_pages": len(linked_titles),
        "n_base_pages": len(pages) - n_lore - len(linked_titles),
        "licence": PROFILE["licence"],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"done: {n_lore} lore + {len(linked_titles)} linked + {len(base_titles)} base pages -> {out_dir}")


if __name__ == "__main__":
    main()
