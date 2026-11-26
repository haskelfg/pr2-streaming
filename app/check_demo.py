import json
import os
import statistics
from pathlib import Path
from time import perf_counter

import httpx

from indexing import database

URL = os.environ.get("RAG_URL", "http://127.0.0.1:8000")
QUESTIONS = json.loads(Path(__file__).with_name("questions.json").read_text())


def post(client, route, question, **options):
    response = client.post(route, json={"question": question, **options})
    response.raise_for_status()
    return response.json()


def evaluate(client):
    results = {}
    for mode in ("fts", "vector", "hybrid"):
        recalls, reciprocal_ranks, timings = [], [], []
        misses = []
        post(client, "/search", QUESTIONS[0]["query"], mode=mode, top_k=3)
        for item in QUESTIONS:
            start = perf_counter()
            hits = post(client, "/search", item["query"], mode=mode, top_k=3)["results"]
            timings.append((perf_counter() - start) * 1000)
            relevant = set(item["relevant"])
            found = [hit["source_path"] for hit in hits]
            missing = sorted(relevant.difference(found))
            recalls.append(1 - len(missing) / len(relevant))
            reciprocal_ranks.append(next((1 / i for i, doc in enumerate(found, 1) if doc in relevant), 0))
            if missing:
                misses.append({"query": item["query"], "expected_missing": missing, "found": found})
        results[mode] = {
            "recall_at_3": round(statistics.mean(recalls), 3),
            "mrr_at_3": round(statistics.mean(reciprocal_ranks), 3),
            "p50_ms": round(statistics.median(timings), 1),
            "misses": misses,
        }
    return results


def check_answers(client):
    answer_cases = [
        ("Куда переместить груз при температуре +9 °C, которая держится 20 минут?", "cold-alarm.pdf", "РК-2", "#page=1"),
        ("Кто и до какого времени подаёт заявку на гостевой пропуск?", "badge-pass.docx", "16:00", ""),
    ]
    answers = []
    for query, expected, token, fragment in answer_cases:
        answer = post(client, "/ask", query)
        source = answer["source"]
        assert answer["status"] == "answered", (query, answer)
        assert source["source_path"] == expected and token in answer["answer"], (query, answer)
        assert answer["answer"] in source["body"], (query, answer)
        assert source["source_url"].endswith(fragment)
        original = client.get(source["source_url"])
        original.raise_for_status()
        if expected.endswith(".pdf"):
            assert original.content.startswith(b"%PDF-")
        else:
            assert original.content.startswith(b"PK")
        outdated = source["source_url"].split("?", 1)[0] + "?revision=absent"
        assert client.get(outdated).status_code == 404
        answers.append({
            "query": query, "answer": answer["answer"], "file": expected,
            "locator": source["locator"], "status": answer["status"],
        })

    query = "Как оплачивается служебная поездка на поезде?"
    answer = post(client, "/ask", query)
    assert answer["status"] == "insufficient_context" and answer["source"] is None, answer
    answers.append({"query": query, "answer": answer["answer"], "status": answer["status"]})
    return answers


def index_details():
    with database() as conn:
        sizes = conn.execute(
            "SELECT (SELECT count(*) FROM documents) AS documents, (SELECT count(*) FROM chunks) AS chunks"
        ).fetchone()
        conn.execute("SET LOCAL enable_seqscan = off")
        vector = conn.execute("SELECT embedding::text AS embedding FROM chunks LIMIT 1").fetchone()["embedding"]
        plan = [
            row["QUERY PLAN"] for row in conn.execute(
                "EXPLAIN (COSTS OFF) SELECT id FROM chunks ORDER BY embedding <=> %s::vector LIMIT 3",
                (vector,),
            )
        ]
        assert any("chunks_embedding_hnsw" in line for line in plan), plan
        fulltext_plan = [
            row["QUERY PLAN"] for row in conn.execute(
                "EXPLAIN (COSTS OFF) SELECT id FROM chunks WHERE terms @@ plainto_tsquery('russian', 'камеры')"
            )
        ]
        assert any("chunks_terms_gin" in line for line in fulltext_plan), fulltext_plan
    return {
        **sizes,
        "hnsw_plan": [line for line in plan if "Order By:" not in line],
        "gin_plan": fulltext_plan,
    }


if __name__ == "__main__":
    with httpx.Client(base_url=URL, timeout=120) as client:
        client.get("/health").raise_for_status()
        print(json.dumps({
            "index": index_details(), "questions": len(QUESTIONS),
            "retrieval": evaluate(client), "answers": check_answers(client),
        }, ensure_ascii=False, indent=2))
