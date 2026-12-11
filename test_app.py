import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import MODEL, app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs the lifespan: loads the model
        yield c


def embed(client, texts, type):
    r = client.post("/embed", json={"texts": texts, "type": type})
    assert r.status_code == 200, r.text
    return np.array(r.json()["vectors"])


def test_health(client):
    assert client.get("/health").json() == {"model": MODEL, "dim": 384}


def test_vectors_are_normalized(client):
    v = embed(client, ["первый текст", "second text", "үшінші мәтін"], "passage")
    assert v.shape == (3, 384)
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-4)


def test_query_and_passage_get_different_prefixes(client):
    q, p = embed(client, ["академический отпуск"], "query")[0], embed(client, ["академический отпуск"], "passage")[0]
    assert not np.allclose(q, p)


def test_russian_question_finds_the_english_passage(client):
    # quotes from Academic Policy, docs/05-data.md
    passages = embed(
        client,
        [
            'Upon receipt of the "FX" "unsatisfactory" grade, it is allowed to retake the final exam.',
            "The total volume of research scientific training is 10 credits in accordance with the SCSE.",
        ],
        "passage",
    )
    q = embed(client, ["что будет, если я завалил итоговый экзамен"], "query")[0]
    assert q @ passages[0] > q @ passages[1]


@pytest.mark.parametrize(
    "body",
    [{"texts": [], "type": "query"}, {"texts": ["x"], "type": "document"}, {"texts": [""], "type": "query"}, {"texts": "x", "type": "query"}],
)
def test_bad_requests(client, body):
    assert client.post("/embed", json=body).status_code == 422
