import json
import re
import unicodedata

PLOTS = "data/MovieSummaries/plot_summaries.txt"
METADATA = "data/MovieSummaries/movie.metadata.tsv"
TEST_QUERIES = "eval/test_queries.md"
OUT = "data/catalog.jsonl"
MIN_PLOT_CHARS = 400 


def simplify(title):
    title = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    return title.lower().strip()


def clean(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return " ".join(s.split())


# 1. Load every plot
plots = {}
with open(PLOTS, encoding="utf-8") as f:
    for line in f:
        wiki_id, plot = line.rstrip("\n").split("\t", 1)
        plots[wiki_id] = plot

# every film from my test file must be in the catalog
answer_pattern = re.compile(r"(.+?) \((\d{4})([^)]*)\)(?:,\s*|$)")
must_have = set()
with open(TEST_QUERIES, encoding="utf-8") as f:
    for line in f:
        if "Good answers:" in line:
            answers = line.split("Good answers:", 1)[1].strip()
            for m in answer_pattern.finditer(answers):
                if "not in dataset" not in m.group(3):
                    must_have.add((simplify(m.group(1)), int(m.group(2))))

# pick films that are known ones like they have box office numbers + my test answers
catalog = []
found_test_films = set()
with open(METADATA, encoding="utf-8") as f:
    for line in f:
        cols = line.rstrip("\n").split("\t")
        wiki_id, title, date, box_office, genres = cols[0], cols[2], cols[3], cols[4], cols[8]
        if wiki_id not in plots:
            continue
        year = int(date[:4]) if date[:4].isdigit() else None

        in_test = any(simplify(title) == t and year is not None and abs(year - y) <= 1 for t, y in must_have)
        well_known = box_office != "" and len(plots[wiki_id]) >= MIN_PLOT_CHARS
        if not (in_test or well_known):
            continue

        if in_test:
            found_test_films.add((simplify(title), year))
        catalog.append({
            "id": wiki_id,
            "title": clean(title),
            "year": year,
            "genres": sorted(json.loads(genres).values()) if genres.startswith("{") else [],
            "plot": clean(plots[wiki_id]),
        })

# saving one film per line 
with open(OUT, "w", encoding="utf-8") as f:
    for film in catalog:
        f.write(json.dumps(film) + "\n")

print(f"{len(catalog)} films saved to {OUT}")
missing = [t for t, y in must_have if not any(t == ft and abs(y - fy) <= 1 for ft, fy in found_test_films)]
print(f"test answers in catalog: {len(must_have) - len(missing)} / {len(must_have)}")
for t in missing:
    print("  missing:", t)