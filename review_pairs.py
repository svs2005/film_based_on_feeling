import json
import random

pairs = [json.loads(line) for line in open("data/pairs.jsonl", encoding="utf-8")]
films = {p["id"] for p in pairs}
print(f"{len(pairs)} requests for {len(films)} films ({len(pairs) / len(films):.1f} per film)\n")

random.seed(7)
for i, p in enumerate(random.sample(pairs, min(20, len(pairs))), 1):
    print(f'{i:2}. "{p["request"]}"\n    -> {p["title"]}\n')