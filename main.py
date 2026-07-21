import csv
import json
import math
from pathlib import Path
from typing import Any, Annotated

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

DOCUMENTS_PATH = DATA_DIR / "documents.csv"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.json"
RERANKER_PATH = DATA_DIR / "reranker_scores.json"

EXPECTED_DIMENSIONS = 100

FILTERABLE_FIELDS = {
    "doc_id",
    "title",
    "department",
    "year",
    "region",
}

ALLOWED_OPERATORS = {
    "gte",
    "lte",
    "in",
}


def load_documents() -> list[dict[str, Any]]:
    if not DOCUMENTS_PATH.exists():
        raise RuntimeError(
            f"Missing dataset file: {DOCUMENTS_PATH}"
        )

    with DOCUMENTS_PATH.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    if not rows:
        raise RuntimeError("documents.csv is empty")

    documents = []

    for row in rows:
        try:
            year = int(row["year"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Invalid year for document: {row}"
            ) from exc

        document = {
            "doc_id": row["doc_id"].strip(),
            "title": row["title"].strip(),
            "department": row["department"].strip(),
            "year": year,
            "region": row["region"].strip(),
            "text": row["text"].strip(),
        }

        if not document["doc_id"]:
            raise RuntimeError(
                "A document has an empty doc_id"
            )

        documents.append(document)

    document_ids = [
        document["doc_id"]
        for document in documents
    ]

    if len(document_ids) != len(set(document_ids)):
        raise RuntimeError(
            "documents.csv contains duplicate doc IDs"
        )

    return documents


def load_embeddings() -> dict[str, list[float]]:
    if not EMBEDDINGS_PATH.exists():
        raise RuntimeError(
            f"Missing dataset file: {EMBEDDINGS_PATH}"
        )

    with EMBEDDINGS_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        raw_embeddings = json.load(file)

    if not isinstance(raw_embeddings, dict):
        raise RuntimeError(
            "embeddings.json must contain an object"
        )

    embeddings = {}

    for doc_id, vector in raw_embeddings.items():
        if (
            not isinstance(vector, list)
            or len(vector) != EXPECTED_DIMENSIONS
        ):
            raise RuntimeError(
                f"Embedding for {doc_id} must have "
                f"{EXPECTED_DIMENSIONS} dimensions"
            )

        converted_vector = []

        for value in vector:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise RuntimeError(
                    f"Embedding for {doc_id} "
                    "contains an invalid value"
                )

            converted_vector.append(float(value))

        embeddings[doc_id] = converted_vector

    return embeddings


def load_reranker_scores() -> dict[
    str,
    dict[str, float],
]:
    if not RERANKER_PATH.exists():
        raise RuntimeError(
            f"Missing dataset file: {RERANKER_PATH}"
        )

    with RERANKER_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        raw_scores = json.load(file)

    if not isinstance(raw_scores, dict):
        raise RuntimeError(
            "reranker_scores.json must contain an object"
        )

    reranker_scores = {}

    for query_id, document_scores in raw_scores.items():
        if not isinstance(document_scores, dict):
            raise RuntimeError(
                f"Reranker entry {query_id} "
                "must contain an object"
            )

        converted_scores = {}

        for doc_id, score in document_scores.items():
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(float(score))
            ):
                raise RuntimeError(
                    f"Invalid reranker score for "
                    f"{query_id}/{doc_id}"
                )

            converted_scores[doc_id] = float(score)

        reranker_scores[query_id] = converted_scores

    return reranker_scores


DOCUMENTS = load_documents()
EMBEDDINGS = load_embeddings()
RERANKER_SCORES = load_reranker_scores()

DOCUMENT_BY_ID = {
    document["doc_id"]: document
    for document in DOCUMENTS
}

DOCUMENT_IDS = set(DOCUMENT_BY_ID)

if DOCUMENT_IDS != set(EMBEDDINGS):
    raise RuntimeError(
        "Document IDs and embedding IDs do not match"
    )

for query_id, scores in RERANKER_SCORES.items():
    if DOCUMENT_IDS != set(scores):
        raise RuntimeError(
            f"Reranker score coverage is incomplete "
            f"for {query_id}"
        )


EMBEDDING_NORMS = {
    doc_id: math.sqrt(
        sum(value * value for value in vector)
    )
    for doc_id, vector in EMBEDDINGS.items()
}

for doc_id, norm in EMBEDDING_NORMS.items():
    if norm == 0:
        raise RuntimeError(
            f"Embedding for {doc_id} has zero magnitude"
        )


class VectorSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query_id: Annotated[
        str,
        Field(min_length=1, max_length=200),
    ]

    query_vector: Annotated[
        list[float],
        Field(
            min_length=EXPECTED_DIMENSIONS,
            max_length=EXPECTED_DIMENSIONS,
        ),
    ]

    top_k: Annotated[
        int,
        Field(ge=1, le=500),
    ]

    rerank_top_n: Annotated[
        int,
        Field(ge=1, le=500),
    ]

    filter: dict[str, Any] = Field(
        default_factory=dict
    )

    @field_validator("query_id")
    @classmethod
    def validate_query_id(cls, value: str) -> str:
        cleaned = value.strip()

        if not cleaned:
            raise ValueError(
                "query_id must not be blank"
            )

        return cleaned

    @field_validator("query_vector")
    @classmethod
    def validate_query_vector(
        cls,
        vector: list[float],
    ) -> list[float]:
        converted = []

        for value in vector:
            if not math.isfinite(float(value)):
                raise ValueError(
                    "query_vector values must be finite"
                )

            converted.append(float(value))

        return converted

    @field_validator("filter")
    @classmethod
    def validate_filter(
        cls,
        metadata_filter: dict[str, Any],
    ) -> dict[str, Any]:
        for field_name, condition in metadata_filter.items():
            if field_name not in FILTERABLE_FIELDS:
                raise ValueError(
                    f"Unsupported filter field: {field_name}"
                )

            if isinstance(condition, dict):
                if not condition:
                    raise ValueError(
                        f"Filter for {field_name} "
                        "must not be empty"
                    )

                unsupported = (
                    set(condition)
                    - ALLOWED_OPERATORS
                )

                if unsupported:
                    raise ValueError(
                        f"Unsupported filter operator(s): "
                        f"{sorted(unsupported)}"
                    )

                if "in" in condition:
                    values = condition["in"]

                    if not isinstance(values, list):
                        raise ValueError(
                            "'in' operator requires a list"
                        )

                for operator in ("gte", "lte"):
                    if operator in condition:
                        operand = condition[operator]

                        if (
                            isinstance(operand, bool)
                            or not isinstance(
                                operand,
                                (int, float, str),
                            )
                        ):
                            raise ValueError(
                                f"'{operator}' requires "
                                "a scalar value"
                            )

            elif (
                isinstance(condition, bool)
                or not isinstance(
                    condition,
                    (str, int, float),
                )
            ):
                raise ValueError(
                    f"Invalid exact-match value "
                    f"for {field_name}"
                )

        return metadata_filter

    @model_validator(mode="after")
    def validate_request_consistency(self):
        magnitude = math.sqrt(
            sum(
                value * value
                for value in self.query_vector
            )
        )

        if magnitude == 0:
            raise ValueError(
                "query_vector must not be a zero vector"
            )

        return self


class VectorSearchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    matches: list[str]


def coerce_filter_value(
    raw_value: Any,
    document_value: Any,
) -> Any:
    if isinstance(document_value, int):
        if isinstance(raw_value, bool):
            raise ValueError(
                "Boolean is not valid for numeric filter"
            )

        return int(raw_value)

    if isinstance(document_value, float):
        if isinstance(raw_value, bool):
            raise ValueError(
                "Boolean is not valid for numeric filter"
            )

        return float(raw_value)

    return str(raw_value)


def matches_condition(
    document_value: Any,
    condition: Any,
) -> bool:
    if not isinstance(condition, dict):
        try:
            expected = coerce_filter_value(
                condition,
                document_value,
            )
        except (TypeError, ValueError):
            return False

        return document_value == expected

    for operator, raw_operand in condition.items():
        if operator == "in":
            converted_values = []

            for raw_value in raw_operand:
                try:
                    converted_values.append(
                        coerce_filter_value(
                            raw_value,
                            document_value,
                        )
                    )
                except (TypeError, ValueError):
                    continue

            if document_value not in converted_values:
                return False

        elif operator == "gte":
            try:
                operand = coerce_filter_value(
                    raw_operand,
                    document_value,
                )
            except (TypeError, ValueError):
                return False

            if document_value < operand:
                return False

        elif operator == "lte":
            try:
                operand = coerce_filter_value(
                    raw_operand,
                    document_value,
                )
            except (TypeError, ValueError):
                return False

            if document_value > operand:
                return False

        else:
            return False

    return True


def matches_filter(
    document: dict[str, Any],
    metadata_filter: dict[str, Any],
) -> bool:
    for field_name, condition in metadata_filter.items():
        if field_name not in document:
            return False

        if not matches_condition(
            document[field_name],
            condition,
        ):
            return False

    return True


def cosine_similarity(
    query_vector: list[float],
    query_norm: float,
    document_vector: list[float],
    document_norm: float,
) -> float:
    dot_product = sum(
        query_value * document_value
        for query_value, document_value in zip(
            query_vector,
            document_vector,
        )
    )

    return dot_product / (
        query_norm * document_norm
    )


def stage_one_retrieval(
    query_vector: list[float],
    top_k: int,
    metadata_filter: dict[str, Any],
) -> list[str]:
    query_norm = math.sqrt(
        sum(
            value * value
            for value in query_vector
        )
    )

    scored_documents = []

    for document in DOCUMENTS:
        if not matches_filter(
            document,
            metadata_filter,
        ):
            continue

        doc_id = document["doc_id"]

        similarity = cosine_similarity(
            query_vector=query_vector,
            query_norm=query_norm,
            document_vector=EMBEDDINGS[doc_id],
            document_norm=EMBEDDING_NORMS[doc_id],
        )

        scored_documents.append(
            (doc_id, similarity)
        )

    scored_documents.sort(
        key=lambda item: (
            -item[1],
            item[0],
        )
    )

    return [
        doc_id
        for doc_id, _ in scored_documents[:top_k]
    ]


def stage_two_reranking(
    query_id: str,
    candidate_ids: list[str],
    rerank_top_n: int,
) -> list[str]:
    query_scores = RERANKER_SCORES[query_id]

    reranked = sorted(
        candidate_ids,
        key=lambda doc_id: (
            -query_scores[doc_id],
            doc_id,
        ),
    )

    return reranked[:rerank_top_n]


app = FastAPI(
    title="Production Vector Search API",
    version="1.0.0",
    description=(
        "Two-stage vector retrieval with metadata "
        "filtering and deterministic reranking."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "service": "Production Vector Search API",
        "status": "ok",
        "endpoint": "/vector-search",
        "documents": len(DOCUMENTS),
        "queries": len(RERANKER_SCORES),
    }


@app.get("/healthz")
def healthz():
    return {
        "status": "ok",
        "documents": len(DOCUMENTS),
    }


@app.post(
    "/vector-search",
    response_model=VectorSearchResponse,
)
def vector_search(
    request: VectorSearchRequest,
) -> VectorSearchResponse:
    if request.query_id not in RERANKER_SCORES:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Unknown query_id: "
                f"{request.query_id}"
            ),
        )

    candidate_ids = stage_one_retrieval(
        query_vector=request.query_vector,
        top_k=request.top_k,
        metadata_filter=request.filter,
    )

    if not candidate_ids:
        return VectorSearchResponse(
            matches=[]
        )

    matches = stage_two_reranking(
        query_id=request.query_id,
        candidate_ids=candidate_ids,
        rerank_top_n=request.rerank_top_n,
    )

    return VectorSearchResponse(
        matches=matches
    )