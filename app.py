"""Izde embeddings: POST /embed and GET /health. Runs locally on CPU, the model is loaded once at start."""

import os
from contextlib import asynccontextmanager
from typing import Annotated, Literal
from urllib.parse import urlparse

from fastapi import FastAPI
from pydantic import BaseModel, Field, StringConstraints
from sentence_transformers import SentenceTransformer

MODEL = os.environ.get("EMBED_MODEL", "intfloat/multilingual-e5-small")
# e5 model card: every input starts with "query: " or "passage: ", even for non-English text. Other models get none.
PREFIX = {"query": "query: ", "passage": "passage: "} if "e5-" in MODEL.lower() else {"query": "", "passage": ""}

model: SentenceTransformer


@asynccontextmanager
async def lifespan(_: FastAPI):
    global model
    model = SentenceTransformer(MODEL, device="cpu")
    yield


app = FastAPI(title="Izde ML", lifespan=lifespan)


class EmbedRequest(BaseModel):
    texts: list[Annotated[str, StringConstraints(min_length=1, max_length=20_000)]] = Field(min_length=1, max_length=512)
    type: Literal["query", "passage"]


@app.get("/health")
def health():
    return {"model": MODEL, "dim": model.get_embedding_dimension()}


# A plain def: FastAPI runs it in a thread, so /health answers while a batch is being encoded.
@app.post("/embed")
def embed(req: EmbedRequest):
    vectors = model.encode(req.texts, prompt=PREFIX[req.type], normalize_embeddings=True)
    return {"model": MODEL, "vectors": vectors.tolist()}


if __name__ == "__main__":
    import uvicorn

    # The backend calls ML_URL; the service listens on the same address.
    url = urlparse(os.environ.get("ML_URL", "http://127.0.0.1:8000"))
    uvicorn.run(app, host=url.hostname or "127.0.0.1", port=url.port or 8000)
