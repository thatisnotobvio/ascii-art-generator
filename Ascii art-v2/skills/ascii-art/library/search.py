#!/usr/bin/env python3
"""Find library pieces for a prompt.  search.py "neon city street at night" [-n 8]"""
import argparse
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
STOP = set("a an the of in on at with and or to for by from is are my me some art ascii scene".split())
SYN = {"city": ["cities", "skyline", "street", "urban"], "night": ["neon", "moon", "stars"], "sea": ["ocean", "coast", "beach"],
       "mountain": ["peaks", "himalaya", "alpine"], "forest": ["trees", "jungle", "woods"], "sunset": ["dusk", "evening"],
       "sunrise": ["dawn", "morning"], "snow": ["winter", "snowfall"], "space": ["cosmos", "planet", "galaxy", "stars"]}


def words(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("-n", type=int, default=8)
    a = ap.parse_args()
    pieces = json.load(open(os.path.join(HERE, "pieces.json")))
    q = words(a.query)
    qx = set(q) | {s for w in q for s in SYN.get(w, [])}
    scored = []
    for p in pieces:
        name, tags, note = words(p["name"] + " " + p["slug"]), set(words(" ".join(p["tags"]))), words(p["note"])
        s = sum(3 for w in q if w in name) + sum(2 for w in qx if w in tags) + sum(1 for w in qx if w in note) + (2 if p["category"] in qx else 0)
        if s:
            scored.append((s, p))
    scored.sort(key=lambda x: -x[0])
    for s, p in scored[: a.n]:
        grid = f'{p["cols"]}x{p["rows"]} {p["cell"]}'
        print(f'{s:>2}  {p["slug"]:<28} {grid:<16} {p["note"][:90]}')
    if not scored:
        print("no match: write a custom piece (references/writing-pieces.md)")


if __name__ == "__main__":
    main()
