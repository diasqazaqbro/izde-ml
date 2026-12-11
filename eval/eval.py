"""Quality of the search on eval/questions.json: Recall@1, Recall@5 and MRR for the three modes of GET /search.

Measures what users get: signs in to the running backend as the IITU admin from .env and asks the API. First it
checks the set against the database: every quote must be in its document word for word and inside one fragment.
A result counts as the answer when it is a fragment of the right document that contains the quote; Doc@k only asks
for any fragment of the right document.

    cd ml && uv run --env-file ../.env eval/eval.py            # the table
    cd ml && uv run --env-file ../.env eval/eval.py --misses   # and the questions semantic and hybrid miss at 1
"""

import json
import os
import re
import sys
import urllib.parse
import urllib.request
from http.cookiejar import CookieJar
from pathlib import Path

import psycopg

API = f"http://127.0.0.1:{os.environ.get('BACKEND_PORT', '4000')}"
MODES = ["keyword", "semantic", "hybrid"]
CAP = 3  # fragments of one document in the results, as users see them (PER_DOC in backend/src/documents.ts)
NO_CAP = 20  # every fragment the API returns


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def check(questions: list[dict]) -> None:
    env = os.environ
    with psycopg.connect(
        host=env.get("POSTGRES_HOST", "localhost"),
        port=env.get("POSTGRES_PORT", "5433"),
        user=env["POSTGRES_USER"],
        password=env["POSTGRES_PASSWORD"],
        dbname=env["POSTGRES_DB"],
    ) as db:
        bad = []
        for q in questions:
            rows = db.execute(
                """SELECT d.text, array_agg(c.text) FROM document d
                   JOIN university u ON u.id = d."universityId" AND u.slug = 'iitu'
                   LEFT JOIN document_chunk c ON c."documentId" = d.id
                   WHERE d.title = %s GROUP BY d.id""",
                (q["doc"],),
            ).fetchall()
            if len(rows) != 1:
                bad.append(f"{q['id']}: {len(rows)} documents titled {q['doc']!r}")
            elif norm(q["quote"]) not in norm(rows[0][0] or ""):
                bad.append(f"{q['id']}: the quote is not in the document")
            elif not any(c and norm(q["quote"]) in norm(c) for c in rows[0][1]):
                bad.append(f"{q['id']}: the quote is split between fragments, shorten it")
    if bad:
        sys.exit("The set does not match the database:\n" + "\n".join(bad))


def session() -> urllib.request.OpenerDirector:
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))
    body = json.dumps({"email": os.environ["IITU_ADMIN_EMAIL"], "password": os.environ["IITU_ADMIN_PASSWORD"]})
    req = urllib.request.Request(f"{API}/auth/login", body.encode(), {"Content-Type": "application/json"})
    opener.open(req)
    return opener


Rank = tuple[int | None, int | None]  # 1-based places of the answer and of the first fragment of the right document


def rank(opener, q: dict, mode: str, per_doc: int) -> Rank:
    query = urllib.parse.urlencode({"q": q["question"], "mode": mode, "perDoc": per_doc})
    hits = json.load(opener.open(f"{API}/search?{query}"))["hits"]
    doc = [i for i, h in enumerate(hits, 1) if h["doc"]["title"] == q["doc"]]
    answer = [i for i in doc if norm(q["quote"]) in norm("".join(hits[i - 1]["snippet"]))]
    return (answer[0] if answer else None, doc[0] if doc else None)


def metrics(ranks: list[Rank]) -> tuple[int, float, float, float, float, float]:
    n = len(ranks)
    at = lambda k, j: sum(r[j] is not None and r[j] <= k for r in ranks) / n
    mrr = sum(1 / r[0] for r in ranks if r[0]) / n  # over the 20 results the API returns
    return n, at(1, 0), at(5, 0), mrr, at(1, 1), at(5, 1)


def table(questions: list[dict], ranks: dict[str, list[Rank]]) -> str:
    groups = {
        "all": lambda q: True,
        "cross-language": lambda q: q["lang"] != q["doc_lang"],
        "question ru": lambda q: q["lang"] == "ru",
        "question en": lambda q: q["lang"] == "en",
        "question kk": lambda q: q["lang"] == "kk",
    }
    lines = ["| Mode | Questions | n | Recall@1 | Recall@5 | MRR | Doc@1 | Doc@5 |", "|---|---|---|---|---|---|---|---|"]
    for mode in MODES:
        for name, keep in groups.items():
            picked = [r for q, r in zip(questions, ranks[mode]) if keep(q)]
            if picked:
                n, r1, r5, mrr, d1, d5 = metrics(picked)
                lines.append(f"| {mode} | {name} | {n} | {r1:.2f} | {r5:.2f} | {mrr:.2f} | {d1:.2f} | {d5:.2f} |")
    return "\n".join(lines)


def main() -> None:
    questions = json.loads((Path(__file__).parent / "questions.json").read_text())["questions"]
    check(questions)
    opener = session()
    results = {
        per_doc: {mode: [rank(opener, q, mode, per_doc) for q in questions] for mode in MODES} for per_doc in (CAP, NO_CAP)
    }
    print(f"{len(questions)} questions, {sum(q['lang'] != q['doc_lang'] for q in questions)} in another language than the document\n")
    print(f"At most {CAP} fragments of one document (what users see):\n")
    print(table(questions, results[CAP]))
    if results[NO_CAP] != results[CAP]:
        print("\nWithout the cap:\n")
        print(table(questions, results[NO_CAP]))
    else:
        print("\nWithout the cap: the same.")
    if "--misses" in sys.argv:
        for mode in ("semantic", "hybrid"):
            print(f"\n{mode}, the answer is not the first result (place of the answer / of the document):\n")
            for q, (r, d) in zip(questions, results[CAP][mode]):
                if r != 1:
                    print(f"- {q['id']} [{q['lang']}→{q['doc_lang']}] {r or '—'} / {d or '—'}: {q['question']} → {q['doc']}")


if __name__ == "__main__":
    main()
