import json
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import quote

import httpx
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field, field_validator

from indexing import Encoder, database, normalize, synchronize

Mode = Literal["vector", "fts", "hybrid"]
SEARCH = Path(__file__).with_name("search.sql").read_text()
MIN_SENTENCE_SIMILARITY = 0.82
NO_ANSWER = "В найденных документах нет подтверждённого ответа."


class Query(BaseModel):
    question: str = Field(max_length=500)
    mode: Mode = "hybrid"
    top_k: int = Field(default=3, ge=1, le=5)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value):
        cleaned = normalize(value)
        if not cleaned:
            raise ValueError("Напишите вопрос")
        return cleaned


def retrieve(encoder, question, mode, top_k):
    embedding = encoder.embed([question], kind="query")[0] if mode != "fts" else None
    with database() as conn:
        matches = conn.execute(
            SEARCH,
            {"embedding": embedding, "question": question, "mode": mode, "candidates": 20},
        ).fetchall()
    unique_documents = {}
    for item in matches:
        unique_documents.setdefault(item["document_id"], item)
    results = list(unique_documents.values())[:top_k]
    for item in results:
        page_anchor = f'#page={item["page"]}' if item["page"] is not None else ""
        item["source_url"] = f'/documents/{item["document_id"]}?revision={item["revision"]}{page_anchor}'
    return results


def generate(encoder, question, hits):
    sentences = [
        (hit, sentence)
        for hit in hits
        for sentence in re.split(r"(?<=[.!?])\s+", hit["body"])
        if len(sentence) >= 12
    ]
    if not sentences:
        return None

    query = encoder.vectors([question], kind="query")[0]
    embeddings = encoder.vectors([sentence for _, sentence in sentences], kind="passage")
    scores = embeddings @ query
    ranked = sorted(range(len(sentences)), key=lambda index: -scores[index])
    choices = [
        sentences[index] for index in ranked[:3]
        if scores[index] >= MIN_SENTENCE_SIMILARITY
    ]
    if not choices:
        return None

    schema = {
        "type": "object",
        "properties": {"choice": {"type": "integer", "enum": list(range(len(choices) + 1))}},
        "required": ["choice"],
        "additionalProperties": False,
    }
    instructions = (
        "Выбери фразу, которая точно отвечает на вопрос. Верни её номер в choice. "
        "Если ответа нет, верни 0. Используй только приведённые фразы."
    )
    prompt = (
        f"Вопрос: {question}\nФразы:\n"
        + "\n".join(f"{index}. {sentence}" for index, (_, sentence) in enumerate(choices, 1))
    )
    try:
        response = httpx.post(
            os.environ["LLM_URL"] + "/v1/chat/completions",
            timeout=90,
            json={
                "messages": [
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0,
                "max_tokens": 42,
                "response_format": {"type": "json_schema", "json_schema": {"schema": schema}},
            },
        )
        response.raise_for_status()
        choice = json.loads(response.json()["choices"][0]["message"]["content"])["choice"]
    except httpx.HTTPError as exc:
        raise HTTPException(502, "Генератор недоступен") from exc
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None

    if type(choice) is not int or not 1 <= choice <= len(choices):
        return None
    source, citation = choices[choice - 1]
    if citation in source["body"]:
        return {"answer": citation, "status": "answered", "source": source}
    return None


@asynccontextmanager
async def lifespan(application):
    application.state.encoder = Encoder()
    print(f"Index sync: {synchronize(application.state.encoder)}", flush=True)
    yield


app = FastAPI(title="Поиск по регламентам", version="1.0", lifespan=lifespan)


@app.get("/health")
def health():
    try:
        with database() as conn:
            conn.execute("SELECT 1 FROM documents LIMIT 1")
    except Exception as exc:
        raise HTTPException(503, "Индекс недоступен") from exc
    return {"status": "ok"}


@app.post("/search")
def search(query: Query):
    return {"results": retrieve(app.state.encoder, query.question, query.mode, query.top_k)}


@app.post("/ask")
def ask(query: Query):
    hits = retrieve(app.state.encoder, query.question, query.mode, query.top_k)
    return generate(app.state.encoder, query.question, hits) or {
        "answer": NO_ANSWER,
        "status": "insufficient_context",
        "source": None,
    }


@app.get("/documents/{document_id}")
def document(document_id: str, revision: str):
    with database() as conn:
        row = conn.execute(
            "SELECT source_path, media_type, payload FROM documents WHERE id = %s AND revision = %s",
            (document_id, revision),
        ).fetchone()
    if not row:
        raise HTTPException(404, "Документ или версия отсутствует")
    filename = quote(Path(row["source_path"]).name)
    return Response(
        content=bytes(row["payload"]),
        media_type=row["media_type"],
        headers={"Content-Disposition": f"inline; filename*=UTF-8''{filename}"},
    )
