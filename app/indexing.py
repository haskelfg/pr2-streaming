import hashlib
import io
import os
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psycopg
from docx import Document
from docx.table import Table
from psycopg.rows import dict_row
from pypdf import PdfReader
from tokenizers import Tokenizer

CORPUS = Path("/corpus")
MODELS = Path("/models")
PIPELINE = "e5-small-int8-v1-240t-40overlap"
MEDIA = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


def database():
    return psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row)


def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


class Encoder:
    def __init__(self):
        self.tokenizer = Tokenizer.from_file(str(MODELS / "tokenizer.json"))
        self.model_tokenizer = Tokenizer.from_file(str(MODELS / "tokenizer.json"))
        self.model_tokenizer.enable_truncation(512)
        self.model_tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(
            str(MODELS / "model_quantized.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def chunks(self, text):
        offsets = self.tokenizer.encode(text, add_special_tokens=False).offsets
        start = 0
        while start < len(offsets):
            end = min(start + 240, len(offsets))
            yield text[offsets[start][0]:offsets[end - 1][1]]
            if end == len(offsets):
                break
            start = end - 40

    def vectors(self, texts, *, kind):
        batch = self.model_tokenizer.encode_batch([f"{kind}: {text}" for text in texts])
        ids = np.array([item.ids for item in batch], dtype=np.int64)
        mask = np.array([item.attention_mask for item in batch], dtype=np.int64)
        types = np.array([item.type_ids for item in batch], dtype=np.int64)
        hidden = self.model.run(
            None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": types}
        )[0]
        weights = mask.astype(np.float32)[:, :, None]
        pooled = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
        return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)

    def embed(self, texts, *, kind):
        return [
            "[" + ",".join(map(str, vector.tolist())) + "]"
            for vector in self.vectors(texts, kind=kind)
        ]


def extract(path, payload):
    if path.suffix.lower() == ".pdf":
        pdf = PdfReader(io.BytesIO(payload))
        title = (pdf.metadata.title if pdf.metadata else None) or path.stem
        sections = []
        for index, page in enumerate(pdf.pages, 1):
            text = normalize(page.extract_text() or "")
            if not text:
                raise ValueError(f"{path.name}: страница {index} без текстового слоя")
            sections.append((index, "Страница " + str(index), text))
        return normalize(title), sections

    document = Document(io.BytesIO(payload))
    title = document.core_properties.title or path.stem
    sections = []
    locator = "Введение"
    paragraphs = []
    for item in document.iter_inner_content():
        if isinstance(item, Table):
            for row in item.rows:
                paragraphs.append(" | ".join(normalize(cell.text) for cell in row.cells))
            continue
        text = normalize(item.text)
        if item.style and item.style.name.startswith("Heading") and text:
            if paragraphs:
                sections.append((None, locator, " ".join(paragraphs)))
            locator, paragraphs = text, []
        elif text:
            paragraphs.append(text)
    if paragraphs:
        sections.append((None, locator, " ".join(paragraphs)))
    return normalize(title), sections


def synchronize(encoder):
    paths = sorted(path for path in CORPUS.rglob("*") if path.is_file() and path.suffix.lower() in MEDIA)
    if not paths:
        raise ValueError("В /corpus нет PDF или DOCX")
    changed = 0
    with database() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(5930427)")
        conn.execute(Path(__file__).with_name("schema.sql").read_text(), prepare=False)
        revisions = {
            row["source_path"]: (row["revision"], row["pipeline"])
            for row in conn.execute("SELECT source_path, revision, pipeline FROM documents")
        }
        current_paths = []
        for path in paths:
            source_path = path.relative_to(CORPUS).as_posix()
            current_paths.append(source_path)
            if path.stat().st_size > 20 * 1024 * 1024:
                raise ValueError(f"{source_path}: файл больше 20 МиБ")
            payload = path.read_bytes()
            revision = hashlib.sha256(payload).hexdigest()
            if revisions.get(source_path) == (revision, PIPELINE):
                continue
            title, sections = extract(path, payload)
            fragments = [
                (page, locator, body)
                for page, locator, text in sections
                for body in encoder.chunks(text)
            ]
            if not fragments:
                raise ValueError(f"{source_path}: извлечён пустой текст")
            doc_id = hashlib.sha256(source_path.encode()).hexdigest()[:32]
            conn.execute(
                """
                INSERT INTO documents (id, source_path, title, revision, pipeline, media_type, payload)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    title = excluded.title, revision = excluded.revision, pipeline = excluded.pipeline,
                    media_type = excluded.media_type, payload = excluded.payload
                """,
                (doc_id, source_path, title, revision, PIPELINE, MEDIA[path.suffix.lower()], payload),
            )
            conn.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))
            with conn.cursor() as cursor:
                for start in range(0, len(fragments), 16):
                    batch = fragments[start:start + 16]
                    vectors = encoder.embed([body for _, _, body in batch], kind="passage")
                    cursor.executemany(
                        """
                        INSERT INTO chunks (document_id, ordinal, page, locator, title, body, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s::vector)
                        """,
                        [
                            (doc_id, ordinal, page, locator, title, body, vector)
                            for ordinal, ((page, locator, body), vector) in enumerate(
                                zip(batch, vectors, strict=True), start + 1
                            )
                        ],
                    )
            changed += 1
        removed = conn.execute(
            "DELETE FROM documents WHERE NOT (source_path = ANY(%s))", (current_paths,)
        ).rowcount
        counts = conn.execute(
            "SELECT (SELECT count(*) FROM documents) AS documents, (SELECT count(*) FROM chunks) AS chunks"
        ).fetchone()
    return {**counts, "changed": changed, "removed": removed}


if __name__ == "__main__":
    print(synchronize(Encoder()))
