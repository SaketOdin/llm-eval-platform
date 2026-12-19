from __future__ import annotations

import time
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from evalp.config import Settings
from evalp.container import build_container
from evalp.main import create_app


def _client(settings: Settings) -> TestClient:
    container = build_container(settings)
    return TestClient(create_app(settings, container))


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with _client(settings) as c:
        yield c


def _wait(client: TestClient, run_id: str, timeout: float = 10.0) -> dict[str, object]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        r = client.get(f"/v1/runs/{run_id}")
        if r.status_code == 200 and r.json()["status"] != "running":
            body: dict[str, object] = r.json()
            return body
        time.sleep(0.02)
    raise AssertionError("run did not finish")


def test_ops_endpoints(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json()["ready"] is True
    assert "evalp_http_requests_total" in client.get("/metrics").text


def test_list_suites(client: TestClient) -> None:
    names = {s["suite"] for s in client.get("/v1/suites").json()}
    assert {"rag_ci", "invoice_ci", "rag_claude", "rag_http"} <= names


def test_start_run_fetch_results_compare_and_report(client: TestClient) -> None:
    r = client.post("/v1/runs", json={"suite": "rag_ci", "tags": ["t"]})
    assert r.status_code == 202
    base_id = r.json()["run_id"]
    base = _wait(client, base_id)
    assert base["status"] == "completed" and "api" in base["tags"]  # type: ignore[operator]

    r2 = client.post("/v1/runs", json={"suite": "rag_ci", "overrides": {"target.degrade": 0.3}})
    cand_id = r2.json()["run_id"]
    assert _wait(client, cand_id)["status"] == "completed"

    items = client.get(f"/v1/runs/{cand_id}/items").json()
    assert len(items) == 30 and {"token_f1", "judge", "hit@1"} <= set(items[0]["grades"])
    assert len(client.get("/v1/runs", params={"suite": "rag-ci"}).json()) == 2

    cmp = client.get("/v1/compare", params={"baseline": base_id, "candidate": cand_id, "suite": "rag_ci"}).json()
    assert cmp["gate_passed"] is False
    assert {m["metric"]: m["verdict"] for m in cmp["metrics"]}["token_f1"] == "regression"

    assert client.put(f"/v1/suites/rag-ci/baseline/{base_id}").status_code == 200
    html = client.get(f"/v1/runs/{cand_id}/report")
    assert html.status_code == 200 and "GATE FAILED" in html.text and "Demo data" in html.text


def test_run_request_validation(client: TestClient) -> None:
    assert client.post("/v1/runs", json={"suite": "nope"}).status_code == 404
    assert client.post("/v1/runs", json={"suite": "../etc/passwd"}).status_code == 400
    # SSRF / dataset swaps are not allowed through the API.
    r = client.post("/v1/runs", json={"suite": "rag_http", "overrides": {"target.url": "http://169.254.169.254/"}})
    assert r.status_code == 400 and "not allowed" in r.json()["detail"]
    assert client.post("/v1/runs", json={"suite": "rag_ci", "overrides": {"dataset": "/x"}}).status_code == 400
    assert client.get("/v1/runs/missing").status_code == 404
    assert client.get("/v1/runs/missing/items").status_code == 404


def test_api_key_auth(settings: Settings) -> None:
    secured = settings.model_copy(update={"api_keys": "k1,k2"})
    with _client(secured) as c:
        assert c.get("/v1/runs").status_code == 401
        assert c.get("/v1/runs", headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.get("/v1/runs", headers={"X-API-Key": "k2"}).status_code == 200
        assert c.get("/healthz").status_code == 200  # probes stay open


def test_prompts_are_recorded(settings: Settings, tmp_path: object) -> None:
    # A run of a prompt-backed target records the prompt version; use the fake target with a prompt.
    with _client(settings) as c:
        r = c.post("/v1/runs", json={"suite": "rag_ci", "overrides": {"target.prompt": "rag_answer@v2"}})
        run = _wait(c, r.json()["run_id"])
        assert run["prompt"]["version"] == "v2"  # type: ignore[index]
        prompts = c.get("/v1/prompts", params={"name": "rag_answer"}).json()
        assert [p["version"] for p in prompts] == ["v2"]
