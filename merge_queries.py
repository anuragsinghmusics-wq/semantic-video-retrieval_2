"""Combine the two local JSON arrays without repeating shared IDs."""
import json
import sys
from pathlib import Path

items = {}
for path in sys.argv[1:]:
    for q in json.loads(Path(path).read_text(encoding="utf-8-sig")):
        if q["id"] in items and items[q["id"]]["text"] != q["text"]:
            raise ValueError("Conflicting duplicate ID")
        items[q["id"]] = q
Path("queries.json").write_text(json.dumps(list(items.values()), indent=2), encoding="utf8")
