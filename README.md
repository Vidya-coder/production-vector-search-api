# Production Vector Search API

Two-stage enterprise retrieval API with metadata filtering, cosine similarity, and pre-computed reranking scores.

## Pipeline

1. Apply metadata filters.
2. Calculate cosine similarity.
3. Retrieve top-K candidates.
4. Rerank only those candidates.
5. Return the top-N document IDs.

## Endpoint

### `POST /vector-search`

```json
{
  "query_id": "Q001",
  "query_vector": [0.1, 0.2],
  "top_k": 10,
  "rerank_top_n": 3,
  "filter": {
    "department": "finance",
    "year": {"gte": 2023},
    "region": {
      "in": ["north_america", "europe"]
    }
  }
}
```

The real query vector must contain exactly 100 values.

Response:

```json
{
  "matches": ["D043", "D434", "D362"]
}
```

## Supported filters

- Exact match
- `gte`
- `lte`
- `in`
- Multiple filters combined using AND

## Local run

```bash
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8010
```

## Render

Build command:

```text
pip install -r requirements.txt
```

Start command:

```text
uvicorn main:app --host 0.0.0.0 --port $PORT
```

Health-check path:

```text
/healthz
```