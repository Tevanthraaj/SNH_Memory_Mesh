"""Tests for API documentation specs and Manual/API selectors in dashboard."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from app.schemas.memory import IngestRequest, RetrieveRequest
from frontend.api_docs_view import build_ingest_api_spec, build_retrieve_api_spec


def test_ingest_api_spec_matches_pydantic_schema() -> None:
    spec = build_ingest_api_spec("http://127.0.0.1:8000")
    assert spec["method"] == "POST"
    assert spec["endpoint"] == "/api/ingest"
    assert spec["url"] == "http://127.0.0.1:8000/api/ingest"

    validated = IngestRequest(**spec["example_payload"])
    assert validated.text == spec["example_payload"]["text"]
    assert validated.source_type == "user_input"
    assert validated.reliability_weight == 0.85

    documented_fields = {item["field"] for item in spec["schema_fields"]}
    assert documented_fields == set(IngestRequest.model_fields.keys())
    assert "curl -X POST" in spec["curl"]
    assert "requests.post" in spec["python"]


def test_retrieve_api_spec_matches_pydantic_schema() -> None:
    spec = build_retrieve_api_spec("http://127.0.0.1:8000")
    assert spec["method"] == "POST"
    assert spec["endpoint"] == "/api/retrieve"
    assert spec["stream_endpoint"] == "/api/retrieve/stream"
    assert spec["url"] == "http://127.0.0.1:8000/api/retrieve"

    validated = RetrieveRequest(**spec["example_payload"])
    assert validated.query == spec["example_payload"]["query"]
    assert validated.top_k == 8
    assert validated.use_graph_expansion is True

    documented_fields = {item["field"] for item in spec["schema_fields"]}
    assert documented_fields == set(RetrieveRequest.model_fields.keys())
    assert "curl -X POST" in spec["curl"]
    assert "requests.post" in spec["python"]


def test_dashboard_manual_and_api_modes_render_cleanly() -> None:
    def _fake_api_get(path: str, params=None):
        if path == "/health":
            return {"status": "ok", "database_connected": True, "graph_nodes": 3, "graph_edges": 2}
        if path == "/api/stats":
            return {
                "total_sources": 1,
                "total_memories": 2,
                "active_memories": 2,
                "superseded_versions": 1,
                "pending_reviews": 0,
                "graph_nodes": 3,
                "graph_edges": 2,
            }
        return {}

    with patch("frontend.api_client.api_get", side_effect=_fake_api_get):
        dashboard_path = Path(__file__).resolve().parent.parent / "frontend" / "dashboard.py"
        at = AppTest.from_file(dashboard_path, default_timeout=15)
        at.run()
        assert not at.exception

        # Switch sidebar navigation to Ask Memory
        at.sidebar.radio[0].set_value("Ask Memory").run()
        assert not at.exception

        # Retrieval Manual mode is active by default (chat input visible)
        assert len(at.chat_input) == 1

        # Seed unrelated session state to confirm mode switching preserves it
        at.session_state["chat_history"] = [{"query": "Test?", "answer": "Preserved.", "items": [], "graph_paths": []}]

        # Switch Retrieval secondary segmented control to API mode
        at.segmented_control(key="retrieval_interaction_mode_segmented").set_value("API").run()
        assert not at.exception
        assert at.session_state["retrieval_interaction_mode"] == "API"
        assert any("/api/retrieve" in md.value for md in at.markdown)
        assert len(at.session_state["chat_history"]) == 1

        # Switch Primary selector to Ingest Knowledge (Ingestion remains Manual independently)
        at.button(key="primary_mode_ingest_btn").click().run()
        assert not at.exception
        assert at.session_state["ask_memory_primary_mode"] == "Ingest New Knowledge"
        assert at.session_state["ingest_interaction_mode"] == "Manual"
        assert at.session_state["retrieval_interaction_mode"] == "API"
        assert any("Natural-language statement" == ta.label for ta in at.text_area)

        # Switch Ingestion secondary segmented control to API mode
        at.segmented_control(key="ingest_interaction_mode_segmented").set_value("API").run()
        assert not at.exception
        assert at.session_state["ingest_interaction_mode"] == "API"
        assert any("/api/ingest" in md.value for md in at.markdown)

        # Switch back to Ask Memory and verify API mode was preserved independently
        at.button(key="primary_mode_chat_btn").click().run()
        assert not at.exception
        assert at.session_state["retrieval_interaction_mode"] == "API"
        assert len(at.session_state["chat_history"]) == 1
