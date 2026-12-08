"""Turn Tim's Deadlock knowledge graph (graph_deadlock/relations.jsonl) into relations_sheet.txt for heroes.py.

    python src/graph_sheet.py            -> relations_sheet.txt (then: python src/score.py rel60 --set=relation_sheet=true)

The graph was built by Tim from the wiki snapshot of 4 Nov: candidate links between entities, relations proposed by a
local Qwen 9B model, then each relation checked again against its evidence sentences (306 kept, 264 rejected).
The graph has no held-out split, so every relation that involves one of our 8 test heroes is DROPPED here (masking
the name alone would still leak "someone is a friend of X" into the leave-one-out test). "acquainted_with" (the
weakest relation, 128 of 306) is left out to keep the prompt short.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent   # the project folder (the scripts live in src/)
TEST_HEROES = {"Mina", "Vindicta", "Viscous", "Kelvin", "Holliday", "Calico", "Sinclair", "Wraith"}  # as in heroes.py
SKIP = {"acquainted_with"}
WORDS = {"friend_of": "friend of", "enemy_of": "enemy of", "family_of": "family of", "works_for": "works for",
         "participated_in": "took part in", "rival_of": "rival of", "mentor_of": "mentor of", "member_of": "member of",
         "ally_of": "ally of", "created": "created", "romantic_with": "romantic partner of", "located_in": "located in",
         "origin_from": "comes from", "lives_in": "lives in", "serves": "serves", "leader_of": "leader of",
         "owns": "owns", "killed": "killed"}
SYMMETRIC = {"friend_of", "enemy_of", "family_of", "rival_of", "ally_of", "romantic_with"}

rels = [json.loads(line) for line in open(HERE / "data" / "deadlock" / "graph" / "relations.jsonl", encoding="utf-8")]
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
