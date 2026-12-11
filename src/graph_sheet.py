"""Tim's graph -> relations_sheet.txt
relations with a test hero are dropped, and acquainted_with (too many)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
TEST_HEROES = {"Mina", "Vindicta", "Viscous", "Kelvin", "Holliday", "Calico", "Sinclair", "Wraith"}
SKIP = {"acquainted_with"}
WORDS = {"friend_of": "friend of", "enemy_of": "enemy of", "family_of": "family of", "works_for": "works for",
         "participated_in": "took part in", "rival_of": "rival of", "mentor_of": "mentor of", "member_of": "member of",
         "ally_of": "ally of", "created": "created", "romantic_with": "romantic partner of", "located_in": "located in",
         "origin_from": "comes from", "lives_in": "lives in", "serves": "serves", "leader_of": "leader of",
         "owns": "owns", "killed": "killed"}
SYMMETRIC = {"friend_of", "enemy_of", "family_of", "rival_of", "ally_of", "romantic_with"}

rels = [json.loads(line) for line in open(HERE / "data" / "deadlock" / "graph" / "relations.jsonl",
                                          encoding="utf-8")]
kept = [r for r in rels if r["subject"] not in TEST_HEROES and r["object"] not in TEST_HEROES
        and r["relation"] not in SKIP and r["relation"] in WORDS]
lines = defaultdict(set)
for r in kept:
    lines[r["subject"]].add(f"{WORDS[r['relation']]} {r['object']}")
    if r["relation"] in SYMMETRIC:
        lines[r["object"]].add(f"{WORDS[r['relation']]} {r['subject']}")
sheet = "Known relationships (from the wiki):\n" + "\n".join(
    f"- {name}: " + "; ".join(sorted(links)) for name, links in sorted(lines.items()))
(HERE / "data" / "deadlock" / "relations_sheet.txt").write_text(sheet, encoding="utf-8")
print(f"{len(rels)} relations in the graph, {len(kept)} kept "
      f"({sum(r['subject'] in TEST_HEROES or r['object'] in TEST_HEROES for r in rels)} touch a test hero), "
      f"{len(lines)} entities, {len(sheet.split())} words")
