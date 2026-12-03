"""FastAPI endpoint integration tests using direct ASGI invocation (zero extra HTTP client deps)."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent.planner import AgenticInvestigationPlanner
from src.agent.tools import InvestigationToolkit
from src.api.app import create_app
from src.config import ChunkingConfig, ModelConfig, PlatformConfig, RetrievalConfig
from src.entities.resolver import EntityResolver
from src.guardrails.verifier import AuditLogger, GuardrailVerifier
from src.indexing.chunker import build_multi_granularity_chunks
from src.indexing.store import HybridInvestigationStore
from src.ingestion.pipeline import run_multi_source_ingestion
from src.investigation.synthesizer import InvestigationService
from src.retrieval.embedder import HashingFallbackEmbedder
from src.retrieval.llm_client import MockLLMClient
from src.retrieval.reranker import HybridRetriever, PassthroughReranker
from src.runtime import PlatformRuntime
from src.structured.sql_engine import StructuredSQLEngine


async def _call_asgi(app, method: str, path: str, query_string: str = "", body: dict | None = None):
    payload = json.dumps(body).encode("utf-8") if body is not None else b""
    headers = [(b"content-type", b"application/json")] if body is not None else []
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": query_string.encode("utf-8"),
        "headers": headers,
        "server": ("testserver", 80),
    }
    sent_body = False
    status_code = 500
    resp_chunks: list[bytes] = []

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": payload, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
        elif message["type"] == "http.response.body":
            resp_chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    raw = b"".join(resp_chunks).decode("utf-8")
    return status_code, raw


class TestFastAPIEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.TemporaryDirectory()
        artifacts = Path(cls.tmpdir.name)
        cfg = PlatformConfig(
            artifacts_dir=artifacts,
            models=ModelConfig(embedding_provider="hashing-fallback", reranker_provider="passthrough", llm_provider="mock"),
        )
        bundle = run_multi_source_ingestion(cfg)
        resolver = EntityResolver()
        resolver.build_from_ingestion(bundle, artifacts_dir=artifacts)
        sql_engine = StructuredSQLEngine(artifacts / "analytical_mwi.db")
        sql_engine.build_analytical_db(cfg.dataset_dir / "database" / "mwi_enterprise.db", bundle.parsed_logs)
        chunks = build_multi_granularity_chunks(bundle, ChunkingConfig())
        embedder = HashingFallbackEmbedder()
        embs = embedder.embed_documents([c.text for c in chunks])
        store = HybridInvestigationStore(artifacts)
        store.set_corpus(bundle.all_evidence_records, chunks, embs, bundle.email_threads, bundle.slack_threads, bundle.slack_channels, bundle.slack_users)
        reranker = PassthroughReranker()
        retriever = HybridRetriever(store, embedder, reranker, RetrievalConfig(), swap_gpu_models=False)
        llm = MockLLMClient()
        toolkit = InvestigationToolkit(store, retriever, sql_engine, resolver, llm)
        planner = AgenticInvestigationPlanner(toolkit, llm)
        verifier = GuardrailVerifier(store, sql_engine.db_path)
        service = InvestigationService(planner, verifier, llm, AuditLogger(artifacts / "audit.jsonl"))
        rt = PlatformRuntime(cfg, store, sql_engine, resolver, embedder, reranker, retriever, llm, toolkit, planner, verifier, service)
        cls.app = create_app(runtime=rt)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmpdir.cleanup()

    def test_all_required_endpoints(self) -> None:
        code, body = asyncio.run(_call_asgi(self.app, "GET", "/"))
        self.assertEqual(code, 200)
        self.assertIn("MWI Enterprise Investigation Platform", body)

        code, body = asyncio.run(_call_asgi(self.app, "GET", "/health"))
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["status"], "ok")

        code, body = asyncio.run(_call_asgi(self.app, "GET", "/docs"))
        self.assertEqual(code, 200)

        code, body = asyncio.run(_call_asgi(self.app, "GET", "/search", "q=INC-2026-019&top_k=5"))
        self.assertEqual(code, 200)
        self.assertGreater(json.loads(body)["returned_count"], 0)

        code, body = asyncio.run(_call_asgi(self.app, "GET", "/timeline", "entity_id=INC-2026-019"))
        self.assertEqual(code, 200)
        self.assertGreater(json.loads(body)["count"], 0)

        code, body = asyncio.run(_call_asgi(self.app, "GET", "/entities/CR-208"))
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["entity"]["canonical_name"], "AetherStream")

        code, body = asyncio.run(_call_asgi(self.app, "GET", "/evidence", "citation=%5BLOG%3A%20cloud_acl_audit.json%3A7108%5D"))
        self.assertEqual(code, 200)
        self.assertIn("mwi-staging-webrtc-sdk-01", body)

        for ep in ("/query", "/investigate"):
            code, body = asyncio.run(
                _call_asgi(self.app, "POST", ep, body={"query": "Investigate PAY-8801 and CR-208 KYC", "user_role": "investigator"})
            )
            self.assertEqual(code, 200)
            data = json.loads(body)
            self.assertIn("verification", data)
            self.assertIn("tool_traces", data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
