WITH input AS (
    SELECT %(embedding)s::vector AS embedding,
           to_tsquery(
               'simple',
               coalesce((
                   SELECT string_agg(quote_literal(term), ' | ')
                   FROM unnest(tsvector_to_array(to_tsvector('russian', %(question)s))) AS term
               ), '')
           ) AS keywords
),
dense_candidates AS (
    SELECT id, embedding <=> (SELECT embedding FROM input) AS distance
    FROM chunks
    WHERE %(mode)s IN ('vector', 'hybrid')
    ORDER BY distance
    LIMIT %(candidates)s
),
dense AS (
    SELECT id, distance, row_number() OVER (ORDER BY distance, id) AS rank
    FROM dense_candidates
),
lexical_candidates AS (
    SELECT id, ts_rank_cd(terms, (SELECT keywords FROM input), 32) AS score
    FROM chunks
    WHERE %(mode)s IN ('fts', 'hybrid') AND terms @@ (SELECT keywords FROM input)
    ORDER BY score DESC, id
    LIMIT %(candidates)s
),
lexical AS (
    SELECT id, row_number() OVER (ORDER BY score DESC, id) AS rank
    FROM lexical_candidates
)
SELECT c.id AS chunk_id, c.body, c.page, c.locator,
       d.id AS document_id, d.title, d.source_path, d.revision,
       dense.distance, dense.rank AS vector_rank, lexical.rank AS fts_rank,
       coalesce(1.0 / (60 + dense.rank), 0) + coalesce(1.0 / (60 + lexical.rank), 0) AS score
FROM dense FULL JOIN lexical USING (id)
JOIN chunks c ON c.id = coalesce(dense.id, lexical.id)
JOIN documents d ON d.id = c.document_id
ORDER BY score DESC, dense.rank NULLS LAST, c.id;
