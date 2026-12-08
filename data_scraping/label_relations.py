#!/usr/bin/env python3
"""
Type the edges of the lore graph with a local LLM served by Ollama.

Input   the graph folder written by build_graph.py (nodes.jsonl, candidates.jsonl)
Output  in the same folder:
          relations.jsonl   one typed relation per line:
                            subject, relation, object, confidence, evidence (sentences), chunks, model
          rejected.jsonl    relations dropped by the type checks (e.g. "located_in" a person)
          label_cache.jsonl raw model answer per pair (lets you stop and resume at any time)

How it works
  1. Candidates are grouped by unordered pair {A, B}: one model call per pair, with all its
     evidence sentences numbered [1]..[n] (relationship-section sentences first, at most --max-evidence).
  2. The model answers in JSON constrained by a schema: subject/object can only be A or B, the
     relation only one of RELATIONS, and it must cite evidence numbers. "No relation" = empty list.
  3. Type checks drop impossible answers (a person "located_in" a person, "member_of" a place...).

Usage
  ollama pull qwen3.5:9b
  python label_relations.py data/snapshot_20261104/graph --limit 20      # test on 20 pairs
  python label_relations.py data/snapshot_20261104/graph                 # all pairs (resumable)
"""
import argparse
import collections
import hashlib
import re
import json
import pathlib
import sys
import time

import requests

RELATIONS = {
    # directed: subject -> object
    "member_of": "subject belongs to the object organization, group, family or team",
    "leader_of": "subject leads, runs or founded the object organization or group",
    "works_for": "subject is employed by, hired by or an agent of the object person/organization, "
                 "or works at the object place (not for heirs or owners)",
    "owns": "subject owns, runs as a business or is the heir of the object place, organization or item",
    "mentor_of": "subject taught, trained, raised or guided the object",
    "created": "subject made, built, summoned or brought the object into existence",
    "killed": "subject killed the object",
    "serves": "subject worships, serves or made a pact with the object (often a god or spirit)",
    "lives_in": "subject currently lives in or is based in the object place (not a workplace, "
                "not a place they left)",
    "origin_from": "subject was born in or comes from the object place",
    "located_in": "subject (a place or organization) is located inside the object place",
    "participated_in": "subject took part in the object event or ritual",
    # symmetric
    "family_of": "subject and object are relatives (parent, child, sibling, spouse, cousin...)",
    "romantic_with": "subject and object are or were romantically involved",
    "friend_of": "subject and object are friends",
    "ally_of": "subject and object work together or are on the same side, without being friends",
    "rival_of": "subject and object compete with, dislike or look down on each other",
    "enemy_of": "subject and object are hostile: fought, hunted, betrayed or tried to harm each other",
    "acquainted_with": "subject and object know each other, but no clearer relation is stated",
}
PHRASES = {  # used to verify a relation as a plain statement: "{subject} {phrase} {object}"
    "member_of": "is a member of", "leader_of": "leads or founded",
    "works_for": "has a job at, is employed by or is an agent of",
    "owns": "owns or is the heir of", "mentor_of": "is the mentor or teacher of", "created": "created",
    "killed": "killed", "serves": "serves, worships or made a pact with",
    "lives_in": "currently lives in", "origin_from": "was born in or comes from",
    "located_in": "is located in", "participated_in": "took part in",
    "family_of": "is a blood relative, spouse or adoptive relative of (not a doctor, pet, familiar, colleague or type)",
    "romantic_with": "is or was romantically involved with",
    "friend_of": "is a friend of", "ally_of": "is an ally of", "rival_of": "is a rival of",
    "enemy_of": "is actively hostile to (fought, hunts, wants to destroy or tried to harm)",
    "acquainted_with": "knows",
}
VERIFY_SYSTEM = """You check statements about the {universe} video game lore.
Answer ONLY from the numbered evidence. Pay close attention to who does what to whom:
"A is B's boss" means B works for A, not the reverse.
Staying at, visiting or buying from a place or person is NOT working there.
Being a kind of something ("X is a Patron") is NOT being its relative.
Answer "yes" if the evidence states or clearly implies the statement, "no" if it does not or
states the opposite, "unclear" if the evidence is not enough."""
VERIFY_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string", "enum": ["yes", "no", "unclear"]}},
                 "required": ["answer"]}
# Only relations where the 9B often swaps who-does-what may be flipped by the reverse question;
# for others ("X serves the Patron") a reversed "yes" is noise, so the relation is just dropped.
FLIPPABLE = {"works_for", "mentor_of", "created", "killed", "leader_of", "owns"}
ALWAYS_VERIFY = {"family_of", "romantic_with", "enemy_of"}  # frequent and costly when wrong
SYMMETRIC = {"family_of", "romantic_with", "friend_of", "ally_of", "rival_of", "enemy_of", "acquainted_with"}
PERSON = {"hero", "npc"}
AGENT = PERSON | {"god", "creature", "organization"}
TYPE_RULES = {  # relation -> (allowed subject types, allowed object types); None = any
    "member_of": (AGENT, {"organization", "npc"}),  # npc: groups like "The Geists"
    "leader_of": (AGENT, {"organization", "npc"}),
    "works_for": (AGENT, AGENT | {"place"}),
    "owns": (AGENT, {"place", "organization", "object"}),
    "mentor_of": (AGENT, AGENT),
    "killed": (AGENT, AGENT),
    "serves": (AGENT, AGENT | {"object"}),
    "lives_in": (AGENT, {"place"}),
    "origin_from": (AGENT, {"place"}),
    "located_in": ({"place", "organization", "object", "phenomenon"}, {"place"}),
    "participated_in": (AGENT, {"event", "phenomenon"}),
    "family_of": (PERSON | {"god", "creature"}, PERSON | {"god", "creature"}),
    "romantic_with": (PERSON, PERSON),
    "friend_of": (AGENT, AGENT),
    "ally_of": (AGENT, AGENT),
    "rival_of": (AGENT, AGENT),
    "enemy_of": (AGENT, AGENT),
    "acquainted_with": (AGENT, AGENT),
    "created": (AGENT | {"event", "phenomenon"}, None),
}

SYSTEM = """You extract relations between two entities of the {universe} video game lore.
Use ONLY the numbered evidence sentences. Do not use outside knowledge.
Rules:
- Return every relation that the evidence clearly states between the two entities, usually 0 to 2.
- Each relation must cite the evidence numbers that state it.
- If the evidence only mentions both entities without stating how they are related, return an empty list.
- Pick the most specific relation: family_of over acquainted_with, enemy_of over rival_of when they fight.
- For directed relations, the subject is the one that does the action (A leader_of B means A leads B).
- confidence: "high" if stated explicitly, "medium" if clearly implied, "low" otherwise.
Direction examples:
- "The Lich is Graves' mentor" -> subject "The Lich", mentor_of, object "Graves".
- "Hank is Infernus' boss" -> subject "Infernus", works_for, object "Hank".
- "X founded the Society" -> subject "X", leader_of, object "the Society".
- "Bebop was created by Shelly" -> subject "Shelly", created, object "Bebop"."""

SYSTEM_T, VERIFY_SYSTEM_T = SYSTEM, VERIFY_SYSTEM
UNIVERSE = "Deadlock"


def set_universe(name):
    """Fill the game name into both prompts (for Deadlock the prompts, and so the caches, are unchanged)."""
    global SYSTEM, VERIFY_SYSTEM, UNIVERSE
    UNIVERSE = name
    SYSTEM, VERIFY_SYSTEM = SYSTEM_T.replace("{universe}", name), VERIFY_SYSTEM_T.replace("{universe}", name)


def prompt_version():
    """Version of the labelling prompt (labels are re-done only when this changes)."""
    return hashlib.sha1((SYSTEM + json.dumps(RELATIONS, sort_keys=True)).encode()).hexdigest()[:8]


def verify_version():
    """Version of the verification prompt (only verification is re-done when this changes)."""
    return hashlib.sha1((VERIFY_SYSTEM + json.dumps(PHRASES, sort_keys=True)).encode()).hexdigest()[:8]


# label caches written before labelling and verification had separate versions (same labelling prompt)
LEGACY_LABEL_VERSIONS = {"68fe25af"}


def relation_list():
    return "\n".join(f"- {k}: {v}" for k, v in RELATIONS.items())


ROMANTIC_ROLE = re.compile(r"\b(wife|husband|spouse|fianc[ée]e?|boyfriend|girlfriend|partner|lover|ex)\b", re.I)
CREATION_ROLE = re.compile(r"\b(creation|creator)\b", re.I)


def infobox_role(a, b, evidence, nodes):
    """If an evidence sentence is an infobox line "A's family: ...; B (role); ..." (or the reverse),
    return (owner, other, role). Names are matched with the aliases ("Jackson Williams" = Newcastle)."""
    for sent in evidence:
        m = re.match(r"^(.+?)'s family: (.*?)\.?$", sent)
        if not m or m.group(1) not in (a, b):
            continue
        owner = m.group(1)
        other = b if owner == a else a
        names = sorted({other, *nodes.get(other, {}).get("aliases", [])}, key=len, reverse=True)
        items = m.group(2).split("; ")
        for n in names:  # longest name first: "Elliott Witt" before "Witt"
            for item in items:
                if len(n) >= 3 and re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", item):
                    role = re.search(r"\(([^)]*)\)", item)
                    return owner, other, (role.group(1) if role else "")
    return None


def build_prompt(a, b, nodes, evidence):
    def desc(x):
        n = nodes.get(x, {})
        al = ", ".join(n.get("aliases", [])[:5])
        return f'"{x}" ({n.get("type", "?")}{"; also called " + al if al else ""})'

    ev = "\n".join(f"[{i + 1}] {s}" for i, s in enumerate(evidence))
    return (f"Entity A: {desc(a)}\nEntity B: {desc(b)}\n\n"
            f"Allowed relations:\n{relation_list()}\n\n"
            f"Evidence:\n{ev}\n\n"
            f"Which relations between A and B does the evidence state? Use the exact entity names.")


def schema_for(a, b):
    return {
        "type": "object",
        "properties": {"relations": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "subject": {"type": "string", "enum": [a, b]},
                "relation": {"type": "string", "enum": list(RELATIONS)},
                "object": {"type": "string", "enum": [a, b]},
                "evidence": {"type": "array", "items": {"type": "integer"}},
                "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
            },
            "required": ["subject", "relation", "object", "evidence", "confidence"],
        }}},
        "required": ["relations"],
    }


def group_candidates(cands, max_evidence):
    """{frozenset(A,B): {"pair": (A,B), "evidence": [...], "chunks": [...]}} with dedup + priority."""
    groups = {}
    for c in cands:
        key = frozenset((c["src"], c["dst"]))
        g = groups.setdefault(key, {"pair": tuple(sorted(key)), "items": []})
        prio = 0 if c["kind"] == "relationship" else 1
        for s in c["evidence"]:
            g["items"].append((prio, s, c["chunk"]))
    for g in groups.values():
        seen, ev, ch = set(), [], []
        for _, s, chunk in sorted(g["items"], key=lambda x: x[0]):
            if s in seen:
                continue
            seen.add(s)
            ev.append(s)
            ch.append(chunk)
        g["evidence"], g["chunks"] = ev[:max_evidence], ch[:max_evidence]
        del g["items"]
    return groups


def ask(session, url, model, prompt, schema, num_ctx, retries=3, system=None):
    body = {
        "model": model, "stream": False, "think": False, "format": schema,
        "options": {"temperature": 0, "num_ctx": num_ctx},
        "messages": [{"role": "system", "content": system or SYSTEM}, {"role": "user", "content": prompt}],
    }
    for attempt in range(retries):
        try:
            r = session.post(f"{url}/api/chat", json=body, timeout=600)
            r.raise_for_status()
            return json.loads(r.json()["message"]["content"])
        except (requests.RequestException, ValueError, KeyError) as e:
            print(f"  ! {e} (attempt {attempt + 1})", file=sys.stderr)
            time.sleep(5)
    return None


def check(rel, nodes):
    """Return None if fine, else the reason for rejecting."""
    s, o, r = rel["subject"], rel["object"], rel["relation"]
    if s == o:
        return "subject == object"
    if not rel.get("evidence"):
        return "no evidence cited"
    st, ot = nodes.get(s, {}).get("type"), nodes.get(o, {}).get("type")
    allowed_s, allowed_o = TYPE_RULES.get(r, (None, None))
    if allowed_s and st not in allowed_s:
        return f"subject type {st} not allowed for {r}"
    if allowed_o and ot not in allowed_o:
        return f"object type {ot} not allowed for {r}"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("graph_dir", type=pathlib.Path)
    ap.add_argument("--model", default="qwen3.5:9b")
    ap.add_argument("--universe", default="Deadlock", help='game name used in the prompts, e.g. "Apex Legends"')
    ap.add_argument("--url", default="http://localhost:11434")
    ap.add_argument("--limit", type=int, default=None, help="only label N pairs (testing)")
    ap.add_argument("--max-evidence", type=int, default=12)
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--no-verify-names", action="store_true",
                    help="do not tell the verifier the other names (aliases) of the two entities")
    ap.add_argument("--no-verify", action="store_true",
                    help="skip the yes/no verification of directed and medium/low relations")
    args = ap.parse_args()
    set_universe(args.universe)
    d = args.graph_dir

    nodes = {n["id"]: n for n in map(json.loads, open(d / "nodes.jsonl", encoding="utf-8"))}
    cands = [json.loads(l) for l in open(d / "candidates.jsonl", encoding="utf-8")]
    groups = group_candidates(cands, args.max_evidence)
    order = sorted(groups.values(), key=lambda g: (-len(g["evidence"]), g["pair"]))
    if args.limit:
        order = order[:args.limit]
    print(f"{len(cands)} candidates -> {len(groups)} pairs; labelling {len(order)} with {args.model}")

    cache_path = d / "label_cache.jsonl"
    cache = {}
    if cache_path.exists():
        for l in open(cache_path, encoding="utf-8"):
            x = json.loads(l)
            if x.get("model") == args.model and x.get("prompt") in {prompt_version(), *LEGACY_LABEL_VERSIONS}:
                cache[tuple(x["pair"])] = x
    todo = [g for g in order if g["pair"] not in cache]
    print(f"{len(order) - len(todo)} pairs already in cache, {len(todo)} to go")

    session = requests.Session()
    t0 = time.time()
    with open(cache_path, "a", encoding="utf-8") as cf:
        for i, g in enumerate(todo, 1):
            a, b = g["pair"]
            ans = ask(session, args.url, args.model, build_prompt(a, b, nodes, g["evidence"]),
                      schema_for(a, b), args.num_ctx)
            rec = {"pair": [a, b], "model": args.model, "prompt": prompt_version(), "answer": ans,
                   "evidence": g["evidence"], "chunks": g["chunks"]}
            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            cf.flush()
            cache[(a, b)] = rec
            el = time.time() - t0
            print(f"  [{i}/{len(todo)}] {a} - {b}: "
                  f"{[r['relation'] for r in (ans or {}).get('relations', [])] if ans else 'FAILED'}"
                  f"   ({el / i:.1f}s/pair, ~{el / i * (len(todo) - i) / 60:.0f} min left)")

    # ---------------- assemble + verify ----------------
    vcache_path = d / "verify_cache.jsonl"
    vcache = {}
    if vcache_path.exists():
        for l in open(vcache_path, encoding="utf-8"):
            x = json.loads(l)
            vcache[(x["model"], x["prompt"], x["statement"], x["evidence_key"])] = x["answer"]
    vf = open(vcache_path, "a", encoding="utf-8")
    n_calls = 0

    def verify(subj, rel, obj, evidence):
        nonlocal n_calls
        statement = f"{subj} {PHRASES[rel]} {obj}."
        ekey = hashlib.sha1("\n".join(evidence).encode()).hexdigest()[:10]
        vver = verify_version() + ("" if args.no_verify_names else "+names")
        key = (args.model, vver, statement, ekey)
        if key not in vcache:
            ev = "\n".join(f"[{i + 1}] {x}" for i, x in enumerate(evidence))
            names = ""
            if not args.no_verify_names:  # the evidence often uses real names ("Jackson" = Newcastle)
                lines = [f"- {x} is also called: {', '.join(nodes[x]['aliases'][:8])}"
                         for x in (subj, obj) if nodes.get(x, {}).get("aliases")]
                names = ("Names:\n" + "\n".join(lines) + "\n\n") if lines else ""
            ans = ask(session, args.url, args.model, f"{names}Evidence:\n{ev}\n\nStatement: {statement}",
                      VERIFY_SCHEMA, args.num_ctx, system=VERIFY_SYSTEM)
            vcache[key] = (ans or {}).get("answer", "unclear")
            vf.write(json.dumps({"model": key[0], "prompt": key[1], "statement": statement,
                                 "evidence_key": ekey, "answer": vcache[key]}, ensure_ascii=False) + "\n")
            vf.flush()
            n_calls += 1
        return vcache[key]

    kept, rejected, seen = [], [], set()
    stats = collections.Counter()
    for g in order:
        rec = cache.get(g["pair"])
        if not rec or not rec["answer"]:
            continue
        for r in rec["answer"].get("relations", []):
            ev_idx = [i for i in r.get("evidence", []) if 1 <= i <= len(rec["evidence"])]
            row = {"subject": r["subject"], "relation": r["relation"], "object": r["object"],
                   "confidence": r.get("confidence"), "symmetric": r["relation"] in SYMMETRIC,
                   "evidence": [rec["evidence"][i - 1] for i in ev_idx],
                   "chunks": sorted({rec["chunks"][i - 1] for i in ev_idx}), "model": rec["model"],
                   "verified": None}
            reason = check({**r, "evidence": ev_idx}, nodes)
            if reason:
                rejected.append({**row, "reason": reason})
                continue
            # family infobox lines are structured facts: trust them, and use the role to pick the relation
            ib = (infobox_role(row["subject"], row["object"], rec["evidence"], nodes)
                  if row["relation"] in ("family_of", "romantic_with", "created") else None)
            if ib:
                owner, other, role = ib
                if CREATION_ROLE.search(role):  # "Pathfinder (creation)" / "X (creator)"
                    creator, made = (owner, other) if "creation" in role.lower() else (other, owner)
                    row.update(subject=creator, relation="created", object=made, symmetric=False)
                elif ROMANTIC_ROLE.search(role):  # "Walter Fitzroy Jr. (fiance)"
                    row.update(relation="romantic_with", symmetric=True)
                else:  # "Jackson Williams (brother)"
                    row.update(relation="family_of", symmetric=True)
                row["verified"] = f"infobox ({role})" if role else "infobox"
                stats["from infobox"] += 1
            needs = (not args.no_verify and not ib
                     and (not row["symmetric"] or row["confidence"] != "high"
                          or row["relation"] in ALWAYS_VERIFY))
            if needs:
                ev = rec["evidence"]  # all evidence of the pair: the cited subset can miss context
                a = verify(row["subject"], row["relation"], row["object"], ev)
                if a == "yes":
                    row["verified"] = "yes"
                    stats["verified"] += 1
                elif not row["symmetric"] and row["relation"] in FLIPPABLE and not check(
                        {"subject": row["object"], "object": row["subject"], "relation": row["relation"],
                         "evidence": ev_idx}, nodes) and verify(row["object"], row["relation"],
                                                                row["subject"], ev) == "yes":
                    row["subject"], row["object"] = row["object"], row["subject"]
                    row["verified"] = "yes (direction flipped)"
                    stats["flipped"] += 1
                else:
                    rejected.append({**row, "reason": f"verification: {a}"})
                    stats["dropped by verification"] += 1
                    continue
            key = ((frozenset((row["subject"], row["object"])) if row["symmetric"]
                    else (row["subject"], row["object"])), row["relation"])
            if key not in seen:
                seen.add(key)
                kept.append(row)
    vf.close()
    print(f"verification: {dict(stats)}  ({n_calls} new model calls)")

    with open(d / "relations.jsonl", "w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(d / "rejected.jsonl", "w", encoding="utf-8") as f:
        for row in rejected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    rc = collections.Counter(r["relation"] for r in kept)
    cc = collections.Counter(r["confidence"] for r in kept)
    n_none = sum(1 for g in order if cache.get(g["pair"], {}).get("answer") == {"relations": []})
    print(f"\nrelations: {len(kept)}  rejected: {len(rejected)}  pairs with no relation: {n_none}")
    print(f"by type: {dict(rc.most_common())}")
    print(f"by confidence: {dict(cc)}")
    print(f"-> {d / 'relations.jsonl'}")


if __name__ == "__main__":
    main()
