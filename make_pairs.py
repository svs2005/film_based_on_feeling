import argparse
import json
import os
import re
import time
import unicodedata

import requests
from dotenv import load_dotenv

CATALOG = "data/catalog.jsonl"
OUT = "data/pairs.jsonl"

PROMPT = """You are helping build a film discovery app as people don't type movie titles.
They describe a feeling, a mood, a situation they are in, or the kind of story they want.

For each film below, write 4 different requests a real person might type, where this
film would be a great answer.

Rules:
- 5 to 25 words each, casual, like real search text (lowercase is okay)
- Make the 4 different: one about a feeling, one about a situation the person is in, one about the vibe/atmosphere, and one about the kind of story
- NEVER mention the film's title, character names, actors, director, or certain specific plot details that would give it away
- Use the plot below with what you know about the film

Return only JSON in this exact shape:
[{{"id": "<film id>", "requests": ["...", "...", "...", "..."]}}]

Films:
{films}"""


def simplify(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return text.lower()


def gives_away(title, request):
    return re.search(r"\b" + re.escape(simplify(title)) + r"\b", simplify(request)) is not None


def describe(film):
    genres = ", ".join(film["genres"]) or "unknown"
    return f'[id: {film["id"]}] {film["title"]} ({film["year"]}). Genres: {genres}.\nPlot: {film["plot"][:1200]}'


def ask_gemini(prompt, model, api_key):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.9},
    }
    for attempt in range(6):
        wait = 2 ** attempt * 10          # 10s, 20s, 40s, 80s, 160s, 320s
        try:
            r = requests.post(url, headers={"x-goog-api-key": api_key}, json=body, timeout=180)
        except (requests.Timeout, requests.ConnectionError):
            print(f"  Gemini took too long or the connection dropped, waiting {wait}s...")
            time.sleep(wait)
            continue
        if r.status_code in (429, 500, 503):    # too many requests / server busy
            print(f"  Gemini busy ({r.status_code}), waiting {wait}s...")
            time.sleep(wait)
            continue
        if not r.ok:
            print("  Gemini said:", r.text[:500])
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    raise RuntimeError("Gemini is still busy after several tries. Wait a while (or try another model) and rerun.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only do this many films")
    parser.add_argument("--batch", type=int, default=5, help="films per Gemini request")
    parser.add_argument("--delay", type=float, default=5, help="seconds to wait between requests")
    parser.add_argument("--model", default="gemini-3.5-flash")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("No GEMINI_API_KEY found. Put it in your .env file.")

    films = [json.loads(line) for line in open(CATALOG, encoding="utf-8")]
    if args.limit:
        films = films[: args.limit]

    # Pick up where we left off: skip films that already have requests
    done = set()
    if os.path.exists(OUT):
        done = {json.loads(line)["id"] for line in open(OUT, encoding="utf-8")}
    todo = [f for f in films if f["id"] not in done]
    print(f"{len(done)} films already done, {len(todo)} to go")

    by_id = {f["id"]: f for f in todo}
    for start in range(0, len(todo), args.batch):
        batch = todo[start : start + args.batch]
        prompt = PROMPT.format(films="\n\n".join(describe(f) for f in batch))
        try:
            results = json.loads(ask_gemini(prompt, args.model, api_key))
        except (json.JSONDecodeError, KeyError, IndexError):
            # broken JSON, or Gemini refused to answer (e.g. a violent plot tripped its safety filter)
            print("  Gemini's answer was unusable, skipping this batch (rerun later to retry)")
            continue

        kept = dropped = 0
        with open(OUT, "a", encoding="utf-8") as f:
            for item in results:
                film = by_id.get(str(item.get("id")))
                if film is None:
                    continue
                for request in item.get("requests", []):
                    if gives_away(film["title"], request):
                        dropped += 1
                        continue
                    f.write(json.dumps({"id": film["id"], "title": film["title"], "request": request}) + "\n")
                    kept += 1

        print(f"films {start + 1}-{start + len(batch)} of {len(todo)}: kept {kept}, dropped {dropped}")
        time.sleep(args.delay)


if __name__ == "__main__":
    main()