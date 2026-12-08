#!/usr/bin/env python3
"""
Build a game lore graph (Deadlock or Apex Legends, --wiki) from a scrape_lore.py snapshot (pages.jsonl).

Steps
  1. Classify pages: hero lore pages, entity pages (places, organisations, gods, NPCs...),
     collection pages (one entity per section: Minor characters, Magical creatures),
     documents (visual novels, newspaper, timeline) and pages to skip.
  2. Split every page into sections, drop non-lore sections (Removed Lore, References, Gallery,
     gameplay, voice-line dumps...), clean the wikitext and split it into sentences.
  3. Tag speculative sentences (theory, possibly, rumoured, ...): they are evidence, never facts.
  4. Create nodes (heroes, NPCs, places, ...) with aliases, and resolve every link to a node.
  5. Create edges:
       relationship  hero -> character from a "Character Relationships" subsection (to be typed)
       mentions      entity -> linked entity, with the evidence chunks and a sentence count
  6. Write LLM typing candidates: (src, dst, evidence sentences) for the next step.
  7. Optional time split (--cutoff): heroes released after the date are held out; their pages,
     nodes only they introduced, edges to them and every sentence mentioning them are removed.

Output (in --out, default graph/ next to the snapshot)
  nodes.jsonl       id, type, aliases, abilities, release_date, official_lore, sources, ...
  edges.jsonl       src, dst, rel, source, count, evidence (chunk ids), speculative
  chunks.jsonl      chunk id, entity, page, section path, kind, sentences [{text, speculative, links}]
  candidates.jsonl  relation-typing inputs for the LLM step
  heldout.jsonl     held-out heroes (only with --cutoff)
  graph.graphml     if networkx is installed
  report.txt        counts, node types, unresolved links (check this!)

Usage
  python build_graph.py data/snapshot_20261104/pages.jsonl
  python build_graph.py data/snapshot_20261104/pages.jsonl --cutoff 2025-12-31 --out graph_split2025
"""
import argparse
import collections
import datetime as dt
import html
import json
import pathlib
import re

# --------------------------------------------------------------------------------------
# Page classification (checked by hand on the 2026-11-04 snapshot; extend when pages appear)
# --------------------------------------------------------------------------------------
SKIP_PAGES = {"Lore", "Hero backstories", "Hideout", "The Library"}  # index / menu / cut feature
COLLECTION_PAGES = {"Minor characters": "npc", "Magical creatures": "creature"}
PAGE_TYPES = {
    "Archmother": "god", "Hidden King": "god", "Patron": "god",
    "Astral Gates": "phenomenon", "Maelstrom": "event",
    "Baroness Hotel": "place", "Bear Pit": "place", "Black Château": "place",
    "Blackmore Academy": "place", "Cursed Apple": "place", "Ixia": "place", "Jezebel's": "place",
    "Lost Whisper": "place", "Outer Planes": "place", "Paradox Museum": "place",
    "The Deep": "place", "United States of America": "place",
    "Fairfax Industries": "organization", "Friends of Humanity": "organization",
    "Municipal Coven": "organization", "Occult Security and Investigation Commission": "organization",
    "Paradox Organization": "organization", "The Baxter Society": "organization",
    "The Mendoza Syndicate": "organization", "The New York Oracle": "organization",
    "Curiosity Dealer": "npc", "Johann Geist Jr.": "npc", "Maximilian Fairfax": "npc",
    "Shelly Fisher": "npc", "The Troubadour": "npc",
    "Oathkeeper": "creature", "Soul Urn": "object",
    "Brands": "document", "Storyline": "document", "The Binding of Oathkeeper": "document",
    "Holliday's visual novel": "document", "Infernus' visual novel": "document",
    "Ivy's visual novel": "document",
}
TYPE_KEYWORDS = [  # fallback for pages not listed above: first keyword after " is a/an/the ..."
    ("place", r"location|place|city|country|neighbou?rhood|district|hotel|bar|club|arena|museum|"
              r"academy|school|building|island|realm|plane|prison|restaurant|tunnel"),
    ("organization", r"organi[sz]ation|society|syndicate|commission|company|corporation|coven|gang|"
                     r"group|cult|agency|newspaper|faction|family|crew"),
    ("god", r"\bgods?\b|deity|patron"),
    ("creature", r"creature|beast|monster|demon|spirit"),
    ("event", r"event|phenomenon|war|incident|ritual"),
    ("object", r"artifact|artefact|item|object|weapon|book|relic"),
    ("npc", r"\bman\b|woman|character|person|killer|scientist|detective|ceo|leader"),
]

# Gameplay-heavy pages: only these top-level sections are lore
KEEP_ONLY = {
    "Cursed Apple": r"^(lead|districts|lore|trivia)$",
    "Soul Urn": r"^(lead|lore|trivia)$",
    "Patron": r"^(lead|lore|trivia)$",
}
# Single-word names that are also ordinary words: not matched by name at the start of a sentence
AMBIGUOUS_NAMES = {"Seven", "Pocket", "Silver", "Haze", "Warden", "Mirage", "Paradox", "Lash", "Victor",
                   "Violet", "Ivy", "Rem", "Shiv", "Dynamo", "Wraith", "Vindicta", "Calico", "Drifter"}

# Sections that are not lore (matched on every heading of the section's path)
DROP_SECTION = re.compile(
    r"removed|reference|navigation|gallery|3d model|typograph|update history|gameplay|voice line|"
    r"development|see also|external link|structures|troopers|health scaling|ability damage|weakened|"
    r"effigies|shrines|purchasing items|winter event|\bappearances\b", re.I)
SECTION_KINDS = {
    "lead": "lead", "overview": "overview", "biography": "biography", "personality": "personality",
    "appearance": "appearance", "information": "information", "lore": "lore", "summary": "summary",
    "character relationships": "relationship", "character interactions": "interaction",
    "trivia": "trivia", "infobox": "infobox",
}
SPECULATIVE = re.compile(
    r"\b(theor(y|ies|i[sz]ed?)|speculat\w*|possibl[ey]|possibility|perhaps|maybe|might|may (be|have)|"
    r"likely|unlikely|unconfirmed|unclear|unknown whether|rumou?r\w*|suggest\w*|impl(y|ies|ied)|"
    r"seem(s|ingly)?|appears? to|could (be|have)|presumabl[ey]|allegedly|hint\w*)\b", re.I)

# --------------------------------------------------------------------------------------
# Per-wiki settings (--wiki). The tables above are the Deadlock ones.
# --------------------------------------------------------------------------------------
WIKI_PROFILES = {
    "deadlock": {
        "lore_suffix": "/Lore", "skip_pages": SKIP_PAGES, "collection_pages": COLLECTION_PAGES,
        "page_types": PAGE_TYPES, "category_types": {}, "keep_only": KEEP_ONLY,
        "ambiguous_names": AMBIGUOUS_NAMES, "infobox_fields": [], "alias_fields": [],
        "unwrap_tabber": False, "fix_abbreviations": False,
        "collection_levels": {}, "type_keywords": [], "skip_title_re": None, "extra_nodes": {},
    },
    "apex": {
        "lore_suffix": " (character)",
        "skip_pages": {"Lore", "Legends", "Characters", "Minor characters (Mobile)", "Apex Legends",
                       "Battle Royale", "Legend", "Non-player characters", "Online media", "Transition",
                       "Comics", "Motion Comics", "Teasers", "Quest", "Extra Stories", "Kill Code",
                       "Stories from the Outlands", "Apex Legends Mobile", "Firing Range", "Heirloom",
                       "Mozambique Shotgun"},
        # list pages: one entity per section (minimum heading level)
        "collection_pages": {"Minor characters": "npc", "Factions": "organization",
                             "Creatures": "creature", "Planets and systems": "place"},
        "collection_levels": {"Planets and systems": 2},
        # entities that are only a section of a skipped page ("Apex Games" -> Battle Royale#Lore)
        "extra_nodes": {"Apex Games": "event"},
        # checked by hand on the 2026-12-08 snapshot; other pages are typed from their first sentence
        "page_types": {
            "Mercenary Syndicate": "organization", "Interstellar Manufacturing Corporation": "organization",
            "Chevrex": "organization", "Apex Predators": "organization", "Hammond Robotics": "organization",
            "Project Iris": "organization", "S.A.R.A.S.": "organization",
            "Silva Pharmaceuticals": "organization",
            "Phase Runner accident": "event", "Frontier War": "event",
            "Simulacrum": "creature", "Spectre": "creature", "Carthage Spider": "creature",
        },
        # extra first-sentence keywords: media become documents (appears_in edges, no LLM labelling);
        # gameplay pages (weapons, modes, cosmetics, vehicles) are dropped
        "type_keywords": [
            ("document", r"animated short|short story|comic|\bquest\b|apex chronicle|lore book|"
                         r"lore plotline|featurette|trailer"),
            ("skip", r"assault rifle|shotgun|railgun|sniper rifle|pistol|submachine|machine gun|"
                     r"marksman|game mode|limited time mode|map feature|cosmetic|vehicle|"
                     r"shrinking circular zone|town takeover|custom\s+map"),
        ],
        "skip_title_re": r"^Season \d+$",
        "category_types": {"Characters": "npc"},  # default type of a page by its category
        "keep_only": {},
        "ambiguous_names": {"Wraith", "Mirage", "Octane", "Crypto", "Revenant", "Horizon", "Fuse",
                            "Valkyrie", "Seer", "Ash", "Catalyst", "Ballistic", "Conduit", "Alter",
                            "Sparrow", "Lifeline", "Pathfinder", "Bloodhound", "Caustic", "Rampart",
                            "Vantage", "Newcastle", "Bangalore", "Gibraltar", "Loba", "Wattson"},
        # infobox fields turned into sentences ("Pathfinder's relatives: ...") so their names
        # become edges and LLM candidates; real names become aliases
        "infobox_fields": ["family", "relatives", "homeworld", "occupation", "affiliation", "status"],
        "alias_fields": ["real name", "realname", "real_name"],
        "unwrap_tabber": True,  # Apex puts content inside <tabber>; keep it
        "split_groups": True,  # "Felicia and Ronald Williams" -> aliases for each name
        "fix_abbreviations": True,  # do not split sentences after "Dr.", "Jr.", ...
    },
}
LORE_SUFFIX = "/Lore"
LINKED_KEEP = r"^(lead|lore|history|background|overview|story|biography|description)$"
UNWRAP_TABBER = False
FIX_ABBREVIATIONS = False
INFOBOX_FIELDS, ALIAS_FIELDS, CATEGORY_TYPES = [], [], {}
COLLECTION_LEVELS, TYPE_KEYWORDS_EXTRA, SKIP_TITLE_RE, EXTRA_NODES = {}, [], None, {}
SPLIT_GROUPS = False
PLACEHOLDER_ALIAS = re.compile(r"^(unknown|unnamed|none|n/?a|various|classified|redacted)\b", re.I)
ABBREV = re.compile(r"\b(Dr|Mr|Mrs|Ms|St|Jr|Sr|Prof|Capt|Lt|Gen|Col|Sgt|Cpl|Mt|vs|No)\.$")

# --------------------------------------------------------------------------------------
# Wikitext cleaning
# --------------------------------------------------------------------------------------
HEADING = re.compile(r"^(={2,6})\s*(.*?)\s*\1\s*$", re.M)
LINK = re.compile(r"\[\[([^\[\]]+)\]\]")
TEMPLATE = re.compile(r"\{\{([^{}]*)\}\}")
INVOKE_LANG = re.compile(r"\{\{#invoke:Lang\|get_string\|[^{}]*\}\}")
MARK = re.compile(r"\x01(\d+)\x02(.*?)\x03", re.S)  # link marker kept in text until sentence split


class Cleaner:
    """Turns wikitext into plain text; links become markers so each sentence knows its links."""

    def __init__(self):
        self.links = []  # (target, fragment)

    def _placeholder(self, target, label, entity=True):
        if not entity:
            return label
        target = target.strip().replace("_", " ")
        frag = ""
        if "#" in target:
            target, frag = (s.strip() for s in target.split("#", 1))
        self.links.append((target, frag))
        return f"\x01{len(self.links) - 1}\x02{label}\x03"

    def _link(self, m):
        inner = m.group(1)
        target, _, label = inner.partition("|")
        low = target.strip().lower()
        if low.startswith(("file:", "image:", "category:", "media:")):
            return ""
        if ":" in low and low.split(":", 1)[0] in {"wikipedia", "wp", "w", "wiktionary", "tf", "titanfall"}:
            return label or target.split(":", 1)[1]
        label = label or target
        if low.startswith("#"):  # link to a section of the same page
            return label
        return self._placeholder(target, label)

    def _template(self, m):
        parts = [p.strip() for p in m.group(1).split("|")]
        name = parts[0].lower()
        pos = [p for p in parts[1:] if not re.match(r"^[\w ]+=", p)]
        named = dict(re.match(r"^([\w ]+?)\s*=\s*(.*)$", p, re.S).groups()
                     for p in parts[1:] if re.match(r"^[\w ]+=", p))
        if name == "heroicon" and pos:
            return self._placeholder(pos[0], pos[0])
        if name == "pageref":
            t = named.get("name") or (pos[0] if pos else "")
            return self._placeholder(t, t) if t else ""
        if name in {"abilityicon", "itemicon", "tooltip", "nowrap", "small"} and pos:
            return pos[0]
        if name == "quotation":
            quote = named.get("2") or (pos[1] if len(pos) > 1 else "")
            speaker = named.get("1") or (pos[0] if pos else "")
            if not quote:
                return ""
            return f'"{quote}" ({speaker})' if speaker else f'"{quote}"'
        return ""  # every other template (infoboxes, data, navigation, formatting) is dropped

    def clean(self, wt: str) -> str:
        wt = re.sub(r"(?s)<!--.*?-->", "", wt)
        if UNWRAP_TABBER:  # <tabber>Tab A=...|-|Tab B=...</tabber>: keep the content of every tab
            wt = re.sub(r"(?is)<gallery[^>]*>.*?</gallery>", "", wt)
            wt = re.sub(r"(?i)<tabber[^>]*>\s*(?:[^=<>\n{}|\[\]]{1,60}=)?", "\n", wt)  # first tab label
            wt = re.sub(r"\|-\|\s*[^=\n]{1,60}=", "\n", wt)  # other tab labels
            wt = re.sub(r"(?i)</tabber>", "\n", wt)
        else:
            wt = re.sub(r"(?is)<(gallery|tabber)[^>]*>.*?</\1>", "", wt)
        wt = re.sub(r"(?is)<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", wt)
        for _ in range(10):  # innermost links first (captions of files can contain links)
            wt, n = LINK.subn(self._link, wt)
            if not n:
                break
        for _ in range(20):  # innermost templates first
            wt, n = TEMPLATE.subn(self._template, wt)
            if not n:
                break
        wt = re.sub(r"\[https?://\S+\s*([^\]]*)\]", r"\1", wt)  # [http://url label] -> label
        wt = re.sub(r"(?i)<br\s*/?>", "\n", wt)
        wt = re.sub(r"<[^>]+>", "", wt)
        lines = []
        for line in wt.split("\n"):
            s = line.strip()
            if s.startswith(("{|", "|}", "|-", "|+")) or s.startswith("__"):
                continue
            s = re.sub(r"^[|!]\s*", "", s)
            s = re.sub(r'^(?:\w+="[^"]*"\s*)+\|\s*', "", s)  # rowspan="3" | cell
            s = s.replace("||", " | ").replace("!!", " | ")
            s = re.sub(r"^[*#:;]+\s*", "", s)
            lines.append(s)
        wt = "\n".join(lines)
        wt = re.sub(r"'{2,}", "", wt)
        wt = html.unescape(wt).replace("\xa0", " ")
        wt = re.sub(r"[ \t]+", " ", wt)
        return re.sub(r"\n{2,}", "\n", wt).strip()


def sentences_with_links(text: str, links: list):
    """Split cleaned text (with link markers) into sentences: [{text, links:[(target,frag)], speculative}]."""
    out = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        raw = [p for p in re.split(r'(?<=[.!?])\s+(?=["“\x01(A-Z])|(?<=[.!?]["”])\s+', line) if p]
        parts = []
        for p in raw:  # re-join a quote split in the middle, and a "(Speaker)" after a quote
            if parts and (parts[-1].count('"') % 2 == 1 or p.startswith("(")
                          or (FIX_ABBREVIATIONS and ABBREV.search(parts[-1]))):
                parts[-1] += " " + p
            else:
                parts.append(p)
        for p in parts:
            ls = [links[int(i)] for i, _ in MARK.findall(p)]
            plain = MARK.sub(lambda m: m.group(2), p)
            plain = re.sub(r"[\x01-\x03]", "", plain).strip()
            if len(plain) < 3:
                continue
            quoted = plain.startswith(('"', "“"))
            spec = bool(SPECULATIVE.search(plain)) or ("?" in plain and not quoted)
            out.append({"text": plain, "links": ls, "speculative": spec})
    return out


def split_sections(wt: str):
    """[(level, raw_heading, raw_body)] with the lead as level 1."""
    out, last, last_level, last_head = [], 0, 1, "Lead"
    for m in HEADING.finditer(wt):
        out.append((last_level, last_head, wt[last:m.start()]))
        last, last_level, last_head = m.end(), len(m.group(1)), m.group(2)
    out.append((last_level, last_head, wt[last:]))
    return out


# --------------------------------------------------------------------------------------
# Names
# --------------------------------------------------------------------------------------
def norm(name: str) -> str:
    n = html.unescape(name).replace("_", " ").strip().lower()
    n = re.sub(r"^the\s+", "", n)
    n = re.sub(r"[’`]", "'", n)
    n = re.sub(r"\(\s*the\s+", "(", n)
    return re.sub(r"\s+", " ", n)


# Aliases that are ordinary words or descriptions (redirects to a hero page on the wiki).
# They are NOT used to mask held-out heroes, otherwise e.g. every sentence about unicorns or rats
# would be deleted. Extend this list after reading report.txt.
GENERIC_ALIASES = {
    "unicorn", "ghoul", "grave", "necro", "necromancer", "nurse", "rat", "familiar", "werewolf",
    "father", "padre", "priest", "artist", "chessmaster", "deadman", "lady", "ghost", "spectre",
    "grandma", "grandpa", "bull", "astro", "traveler", "traveller",
}


def is_name_alias(a: str) -> bool:
    return (len(a) >= 3 and a.lower() not in GENERIC_ALIASES and len(a.split()) <= 3
            and "(" not in a)


def parse_date(s: str):
    s = re.sub(r"\s+", " ", (s or "")).strip()
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    return None


def guess_type(first_text: str) -> str:
    m = re.search(r"\b(?:is|are|was|were)\s+(?:an?|the)?\s*(.{0,140})", first_text, re.I)
    clause = m.group(1).lower() if m else ""
    best = ("other", 10 ** 9)
    for t, pat in TYPE_KEYWORDS_EXTRA + TYPE_KEYWORDS:
        k = re.search(pat, clause)
        if k and k.start() < best[1]:
            best = (t, k.start())
    return best[0]


# --------------------------------------------------------------------------------------
# Graph
# --------------------------------------------------------------------------------------
class Graph:
    def __init__(self):
        self.nodes = {}
        self.index = {}  # normalised name -> node id
        self.edges = {}  # (src, dst, rel) -> edge

    def add_node(self, nid, ntype, source, **attrs):
        n = self.nodes.get(nid)
        if n is None:
            n = self.nodes[nid] = {"id": nid, "type": ntype, "aliases": [], "sources": []}
        elif n["type"] in ("other", "npc") and ntype not in ("other", "npc"):
            n["type"] = ntype
        if source and source not in n["sources"]:
            n["sources"].append(source)
        for k, v in attrs.items():
            if v not in (None, "", [], {}):
                n[k] = v
        self.register(nid, nid)
        return n

    def register(self, name, nid, alias=False):
        key = norm(name)
        if not key or (alias and PLACEHOLDER_ALIAS.match(key)):
            return
        if key not in self.index:
            self.index[key] = nid
        if alias and name != nid and name not in self.nodes[nid]["aliases"]:
            self.nodes[nid]["aliases"].append(name)

    def resolve(self, target, frag="", label=""):
        if target.endswith(LORE_SUFFIX):
            target = target[:-len(LORE_SUFFIX)]
        if frag and norm(target) in {norm(p) for p in COLLECTION_PAGES} and norm(frag) in self.index:
            return self.index[norm(frag)]
        if frag and not target.endswith(LORE_SUFFIX) and norm(frag) in self.index \
                and norm(target) not in self.index:
            return self.index[norm(frag)]
        for cand in (target, label):
            if cand and norm(cand) in self.index:
                return self.index[norm(cand)]
        return None

    def add_edge(self, src, dst, rel, source, chunk, speculative):
        if src == dst or src is None or dst is None:
            return
        e = self.edges.setdefault((src, dst, rel), {
            "src": src, "dst": dst, "rel": rel, "sources": [], "count": 0,
            "evidence": [], "n_speculative": 0})
        if source not in e["sources"]:
            e["sources"].append(source)
        e["count"] += 1
        e["n_speculative"] += int(speculative)
        if chunk not in e["evidence"]:
            e["evidence"].append(chunk)


def build_name_matcher(g: Graph):
    """Regex for plain-text mentions of known names (the wiki links a name only once per section)."""
    name_of, clash = {}, set()
    for n in g.nodes.values():
        if n["type"] in ("document", "creature"):  # creature kinds ("Vampires") are common nouns
            continue
        for a in [n["id"], *n["aliases"]]:
            a = re.sub(r"\s*\([^)]*\)$", "", a).strip()
            if len(a) < 4 or not is_name_alias(a):
                continue
            if name_of.get(a, n["id"]) != n["id"]:
                clash.add(a)
            name_of.setdefault(a, n["id"])
    for a in clash:
        del name_of[a]
    alts = "|".join(sorted(map(re.escape, name_of), key=len, reverse=True))
    return re.compile(r"(?<![\w'])(" + alts + r")(?!\w)"), name_of


def group_names(label: str) -> list:
    """'Felicia and Ronald Williams' -> ['Felicia Williams', 'Ronald Williams'] (names of a group entry)."""
    if not re.search(r",| and ", label) or "(" in label:
        return []
    parts = [p.strip() for p in re.split(r",\s*|\s+and\s+", label) if p.strip()]
    last = parts[-1].split()
    surname = last[-1] if len(last) >= 2 else None
    return [p if (len(p.split()) > 1 or not surname) else f"{p} {surname}" for p in parts]


def collection_entity_name(label: str, g: Graph) -> tuple:
    """'Mikhail (Apollo's Father)' -> 'Mikhail' unless that clashes with an existing node."""
    m = re.match(r"^(.*?)\s*\(([^)]*)\)\s*$", label)
    if not m:
        return label, []
    base, paren = m.group(1).strip(), m.group(2).strip()
    joined = f"{base} {paren}"
    if norm(joined) in g.index:  # "Johann Geist (Jr.)" -> existing "Johann Geist Jr."
        return g.index[norm(joined)], [label]
    if base and norm(base) not in g.index:  # "Mikhail (Apollo's Father)" -> "Mikhail"
        return base, [label]
    return label, []  # "Yamato (The Brother)": base is a hero, keep label


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pages", type=pathlib.Path)
    ap.add_argument("--wiki", choices=sorted(WIKI_PROFILES), default="deadlock")
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--cutoff", default=None,
                    help="YYYY-MM-DD: hold out heroes released after this date (time split)")
    args = ap.parse_args()
    global SKIP_PAGES, COLLECTION_PAGES, PAGE_TYPES, KEEP_ONLY, AMBIGUOUS_NAMES, LORE_SUFFIX
    global UNWRAP_TABBER, FIX_ABBREVIATIONS, INFOBOX_FIELDS, ALIAS_FIELDS, CATEGORY_TYPES
    P = WIKI_PROFILES[args.wiki]
    SKIP_PAGES, COLLECTION_PAGES, PAGE_TYPES = P["skip_pages"], P["collection_pages"], P["page_types"]
    KEEP_ONLY, AMBIGUOUS_NAMES, LORE_SUFFIX = P["keep_only"], P["ambiguous_names"], P["lore_suffix"]
    UNWRAP_TABBER, FIX_ABBREVIATIONS = P["unwrap_tabber"], P["fix_abbreviations"]
    INFOBOX_FIELDS, ALIAS_FIELDS, CATEGORY_TYPES = P["infobox_fields"], P["alias_fields"], P["category_types"]
    global COLLECTION_LEVELS, TYPE_KEYWORDS_EXTRA, SKIP_TITLE_RE, EXTRA_NODES
    COLLECTION_LEVELS, TYPE_KEYWORDS_EXTRA = P.get("collection_levels", {}), P.get("type_keywords", [])
    SKIP_TITLE_RE = re.compile(P["skip_title_re"]) if P.get("skip_title_re") else None
    EXTRA_NODES = P.get("extra_nodes", {})
    global SPLIT_GROUPS
    SPLIT_GROUPS = P.get("split_groups", False)
    out = args.out or args.pages.parent / ("graph" + (f"_cutoff{args.cutoff}" if args.cutoff else ""))
    out.mkdir(parents=True, exist_ok=True)

    recs = [json.loads(l) for l in open(args.pages, encoding="utf-8")]
    by_title = {r["title"]: r for r in recs}
    lore_pages = [r for r in recs if r["role"] in ("lore", "linked") and r["title"] not in SKIP_PAGES
                  and not (not r["title"].endswith(LORE_SUFFIX) and r["title"] + LORE_SUFFIX in by_title)
                  and not (SKIP_TITLE_RE and SKIP_TITLE_RE.search(r["title"]))]

    def ibox_get(info, names):
        low = {k.strip().lower().replace("_", " "): v for k, v in info.items()}
        return [(n, low[n.replace("_", " ")]) for n in names if n.replace("_", " ") in low]

    g = Graph()

    # ---------------- pass 1: nodes ----------------
    def is_hero_page(r):
        return r["title"].endswith(LORE_SUFFIX) or r["entity_type"] == "hero"

    hero_ids = set()
    for r in lore_pages:
        if not is_hero_page(r):
            continue
        ent = r["entity"]
        base = by_title.get(ent, {})
        info = r.get("infobox") or base.get("infobox") or {}
        hero_ids.add(ent)
        g.add_node(ent, "hero", r["title"],
                   release_date=info.get("release_date"), pronouns=info.get("pronouns"),
                   codenames=info.get("codenames"), abilities=r.get("abilities", []),
                   species=r.get("species", []), is_construction=r.get("is_construction", False),
                   official_lore=re.sub(r"\s*<br\s*/?>\s*", "\n", r.get("official_lore", "")).strip())
        for a in r.get("aliases", []):
            g.register(a, ent, alias=True)
        for _, v in ibox_get(info, ALIAS_FIELDS):  # "Real Name: Kaleb Cross" -> alias
            for a in re.split(r"\s*[;,/]\s*|\s{2,}", re.sub(r"\([^)]*\)", "", v)):
                if len(a.strip()) >= 3:
                    g.register(a.strip(), ent, alias=True)

    first_texts, skipped = {}, set()
    for r in lore_pages:
        t = r["title"]
        if is_hero_page(r) or t in COLLECTION_PAGES:
            continue
        lead = Cleaner().clean(split_sections(r["wikitext"])[0][2])
        first_texts[t] = MARK.sub(lambda m: m.group(2), lead)
        by_cat = next((CATEGORY_TYPES[c] for c in r.get("categories", []) + r.get("lore_categories", [])
                       if c in CATEGORY_TYPES), None)
        ntype = PAGE_TYPES.get(t) or by_cat or guess_type(first_texts[t])
        if ntype == "skip":  # gameplay page reached by following links: not lore
            skipped.add(t)
            continue
        g.add_node(t, ntype, t, species=r.get("species", []),
                   page_type_guessed=t not in PAGE_TYPES and by_cat is None)
        info = r.get("infobox") or {}
        for _, v in ibox_get(info, ALIAS_FIELDS):
            for a in re.split(r"\s*[;,/]\s*|\s{2,}", re.sub(r"\([^)]*\)", "", v)):
                if len(a.strip()) >= 3:
                    g.register(a.strip(), t, alias=True)
        for a in r.get("aliases", []):
            g.register(a, t, alias=True)

    for t, ctype in COLLECTION_PAGES.items():  # one node per level >= 3 heading
        r = by_title.get(t)
        if not r:
            continue
        path = []
        for level, head, _ in split_sections(r["wikitext"]):
            path = path[:max(0, level - 2)] + [head]
            if level < COLLECTION_LEVELS.get(t, 3) or any(DROP_SECTION.search(h) for h in path):
                continue
            label = MARK.sub(lambda m: m.group(2), Cleaner().clean(head))
            label = re.sub(r"\s*&\s*", " and ", label)
            if norm(label) in {"trivia", "notes", "gallery", "references", "see also"}:
                continue
            if SPLIT_GROUPS and label.endswith("s") and norm(label[:-1]) in g.index:  # "Flyers" -> "Flyer"
                g.register(label, g.index[norm(label[:-1])], alias=True)
                continue
            name, extra = collection_entity_name(label, g)
            if norm(name) in g.index and g.index[norm(name)] in hero_ids:
                name = label  # never merge a minor character into a hero ("Yamato (The Brother)")
            g.add_node(name, ctype, f"{t}#{label}")
            for a in extra + (group_names(label) if SPLIT_GROUPS else []):
                g.register(a, name, alias=True)

    for name, ntype in EXTRA_NODES.items():
        if norm(name) not in g.index:
            g.add_node(name, ntype, "profile")
    lore_pages = [r for r in lore_pages if r["title"] not in skipped]

    for r in recs:  # NPCs only reachable through a redirect into a hero lore section
        for d in r.get("section_redirects", []):
            if f"{LORE_SUFFIX}#" in d["target"] and norm(d["name"]) not in g.index:
                page, frag = d["target"].split("#", 1)
                if norm(frag) in g.index:  # "Litch" -> Kelvin/Lore#The Lich -> "The Lich"
                    g.register(d["name"], g.index[norm(frag)], alias=True)
                else:
                    g.add_node(d["name"], "npc", page)

    # ---------------- time split ----------------
    held = set()
    if args.cutoff:
        cut = dt.date.fromisoformat(args.cutoff)
        held = {h for h in hero_ids if (parse_date(g.nodes[h].get("release_date")) or dt.date.min) > cut}
    held_names = set()
    for h in held:  # mask the name and name-like aliases, not descriptions ("Unicorn", "Nurse")
        held_names |= {h, *[a for a in g.nodes[h]["aliases"] if is_name_alias(a)]}
    held_re = (re.compile(r"\b(" + "|".join(sorted(map(re.escape, held_names), key=len, reverse=True))
                          + r")\b") if held_names else None)
    held_pages = {f"{h}{LORE_SUFFIX}" for h in held} | held

    def mentions_held(sent, resolved):
        return bool(held) and (any(x in held for x in resolved) or bool(held_re.search(sent["text"])))

    # ---------------- pass 2: chunks + edges ----------------
    name_pat, name_of = build_name_matcher(g)
    chunks, unresolved = [], collections.Counter()
    candidates = []
    n_sent = n_spec = n_dropped_held = 0
    for r in lore_pages:
        t = r["title"]
        if t in held_pages:
            continue
        hero = is_hero_page(r)
        page_ent = r["entity"] if hero else (None if t in COLLECTION_PAGES else t)
        doc = g.nodes.get(page_ent, {}).get("type") == "document"
        wt = r["wikitext"]
        if r.get("official_lore"):  # put the official in-game text where the wiki shows it
            wt = INVOKE_LANG.sub(lambda m, txt=r["official_lore"]: txt, wt, count=1)
        fields = ibox_get(r.get("infobox") or {}, INFOBOX_FIELDS) if page_ent else []
        if fields:  # structured facts as sentences: "Pathfinder's relatives: Dr. Fizz (creator)."
            ib = "\n".join(f"{page_ent}'s {n.replace('_', ' ')}: {v.rstrip('.')}." for n, v in fields)
            wt = re.sub(r"(?m)^(?===)", f"== Infobox ==\n{ib}\n", wt, count=1) \
                if re.search(r"(?m)^==", wt) else f"{wt}\n== Infobox ==\n{ib}\n"
        path = []
        for level, head_raw, body in split_sections(wt):
            hc = Cleaner()
            head = MARK.sub(lambda m: m.group(2), hc.clean(head_raw)) if level > 1 else "Lead"
            path = path[:max(0, level - 2)] + [head]
            if any(DROP_SECTION.search(h) for h in path):
                continue
            if t in KEEP_ONLY and not re.match(KEEP_ONLY[t], norm(path[0]) if level > 1 else "lead"):
                continue
            if r["role"] == "linked" and t not in COLLECTION_PAGES and not re.match(LINKED_KEEP, norm(
                    path[0]) if level > 1 else "lead"):
                continue  # pages reached by following links (maps, factions): lead + lore sections only
            known = [SECTION_KINDS[norm(h)] for h in reversed(path) if norm(h) in SECTION_KINDS]
            kind = "document" if doc else ("lead" if level == 1 else (known[0] if known else "other"))
            ent = page_ent
            rel_target = None
            if t in COLLECTION_PAGES:
                if level < COLLECTION_LEVELS.get(t, 3):
                    continue
                head = re.sub(r"\s*&\s*", " and ", head)
                name, _ = collection_entity_name(head, g)
                ent = g.resolve(name) or g.resolve(head)
                kind = "description"
            elif hero and kind == "relationship" and level >= 3:
                tgt, frag = hc.links[0] if hc.links else (head, "")
                rel_target = g.resolve(tgt, frag, head)
                if rel_target is None:
                    rel_target = g.add_node(head, "npc", t)["id"]
                if rel_target in held:
                    continue
            if ent is None:
                continue
            c = Cleaner()
            sents = sentences_with_links(c.clean(body), c.links)
            kept = []
            for s in sents:
                res = [g.resolve(tg, fr) for tg, fr in s["links"]]
                for (tg, fr), x in zip(s["links"], res):
                    if x is None:
                        unresolved[tg + (f"#{fr}" if fr else "")] += 1
                if mentions_held(s, res):
                    n_dropped_held += 1
                    continue
                s["links"] = sorted({x for x in res if x and x != ent})
                found = set()
                for m in name_pat.finditer(s["text"]):
                    if m.start() == 0 and m.group(1) in AMBIGUOUS_NAMES:
                        continue
                    x = name_of[m.group(1)]
                    if x != ent and x not in s["links"] and x not in held:
                        found.add(x)
                s["name_mentions"] = sorted(found)
                kept.append(s)
            if not kept:
                continue
            cid = f"{t}#{'/'.join(path)}"
            chunks.append({"id": cid, "entity": ent, "page": t, "path": path, "kind": kind,
                           "relationship_with": rel_target, "sentences": kept})
            n_sent += len(kept)
            n_spec += sum(s["speculative"] for s in kept)
            if rel_target:
                g.add_edge(ent, rel_target, "relationship", "relationship_heading", cid,
                           all(s["speculative"] for s in kept))
                candidates.append({"src": ent, "dst": rel_target, "kind": "relationship", "chunk": cid,
                                   "evidence": [s["text"] for s in kept if not s["speculative"]][:8]})
            for s in kept:
                for dst, how in [(d, "link") for d in s["links"]] + [(d, "name_match") for d in s["name_mentions"]]:
                    if doc:  # a document is not an actor: X appears_in the visual novel / newspaper
                        g.add_edge(dst, ent, "appears_in", how, cid, s["speculative"])
                        continue
                    g.add_edge(ent, dst, "mentions", how, cid, s["speculative"])
                    if (not s["speculative"] and kind not in ("trivia", "interaction")
                            and (len(s["text"].split()) >= 5 or kind == "infobox")):
                        candidates.append({"src": ent, "dst": dst, "kind": "sentence", "chunk": cid,
                                           "evidence": [s["text"]]})

    # held-out heroes: remove nodes they alone introduced, and mentions in official lore
    if held:
        for nid in list(g.nodes):
            srcs = g.nodes[nid]["sources"]
            if nid in held or (srcs and all(s.split("#")[0] in held_pages for s in srcs)):
                del g.nodes[nid]
        g.edges = {k: e for k, e in g.edges.items() if e["src"] in g.nodes and e["dst"] in g.nodes}
        for n in g.nodes.values():
            if n.get("official_lore"):
                ss = re.split(r"(?<=[.!?])\s+", n["official_lore"])
                n["official_lore"] = " ".join(s for s in ss if not held_re.search(s))
        chunks = [c for c in chunks if c["entity"] in g.nodes]
        mask = lambda x: held_re.sub("[held-out]", x)
        for n in g.nodes.values():  # e.g. alias "Mikhail (Apollo's Father)"
            n["aliases"] = [a for a in n["aliases"] if not held_re.search(a)]
            n["sources"] = [mask(x) for x in n["sources"]]
        for c in chunks:
            c["id"], c["path"] = mask(c["id"]), [mask(x) for x in c["path"]]
        for c in candidates:
            c["chunk"] = mask(c["chunk"])
        for e in g.edges.values():
            e["evidence"] = [mask(x) for x in e["evidence"]]
        candidates = [c for c in candidates if c["src"] in g.nodes and c["dst"] in g.nodes]

    # ---------------- write ----------------
    def dump(name, rows):
        with open(out / name, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    for e in g.edges.values():
        e["speculative"] = e["n_speculative"] == e["count"]
    dump("nodes.jsonl", sorted(g.nodes.values(), key=lambda n: (n["type"], n["id"])))
    dump("edges.jsonl", sorted(g.edges.values(), key=lambda e: (e["src"], e["rel"], -e["count"])))
    dump("chunks.jsonl", chunks)
    dump("candidates.jsonl", candidates)
    if held:
        rows = []
        for h in sorted(held):
            r = by_title.get(f"{h}{LORE_SUFFIX}", {})
            base = by_title.get(h, {})
            rows.append({"id": h, "release_date": (r.get("infobox") or base.get("infobox") or {}).get("release_date"),
                         "official_lore": r.get("official_lore", ""), "aliases": r.get("aliases", []),
                         "abilities": r.get("abilities", []), "lore_page": r.get("title"),
                         "wikitext": r.get("wikitext", "")})
        dump("heldout.jsonl", rows)

    try:
        import networkx as nx
        G = nx.MultiDiGraph()
        for n in g.nodes.values():
            G.add_node(n["id"], type=n["type"], aliases="; ".join(n["aliases"]))
        for e in g.edges.values():
            G.add_edge(e["src"], e["dst"], rel=e["rel"], count=e["count"], speculative=e["speculative"])
        nx.write_graphml(G, out / "graph.graphml")
    except ImportError:
        pass

    types = collections.Counter(n["type"] for n in g.nodes.values())
    rels = collections.Counter(e["rel"] for e in g.edges.values())
    by_src = collections.Counter("+".join(e["sources"]) for e in g.edges.values())
    lines = [
        f"snapshot: {args.pages}",
        f"cutoff: {args.cutoff or '-'}   held-out heroes ({len(held)}): {', '.join(sorted(held)) or '-'}",
        f"nodes: {len(g.nodes)}  {dict(types.most_common())}",
        f"edges: {len(g.edges)}  {dict(rels)}   by source: {dict(by_src)}",
        f"chunks: {len(chunks)}   sentences: {n_sent}   speculative: {n_spec} ({n_spec / max(1, n_sent):.0%})",
        f"sentences dropped because they mention held-out heroes: {n_dropped_held}",
        f"names masked for the split: {', '.join(sorted(held_names)) or '-'}",
        f"typing candidates: {len(candidates)}",
        "",
        "Page types guessed from the first sentence (check, then add to PAGE_TYPES):",
        *[f"  {n['id']}: {n['type']}" for n in g.nodes.values() if n.get("page_type_guessed")],
        "",
        "Most frequent unresolved link targets (not lore entities, or missing aliases):",
        *[f"  {k}: {v}" for k, v in unresolved.most_common(40)],
    ]
    (out / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:8]))
    print(f"-> {out}  (see report.txt)")


if __name__ == "__main__":
    main()
