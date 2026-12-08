"""API mode documentation, code snippets, and live request testers for MemoryMesh."""

from __future__ import annotations

import json
from typing import Any, Callable

import streamlit as st

try:
    from frontend.api_client import get_api_base_url
except ImportError:
    from api_client import get_api_base_url


def _format_curl(method: str, url: str, payload: dict[str, Any]) -> str:
    body = json.dumps(payload, indent=2)
    return (
        f"curl -X {method} \"{url}\" \\\n"
        f"  -H \"Content-Type: application/json\" \\\n"
        f"  -d '{body}'"
    )


def _format_python_requests(method: str, url: str, payload: dict[str, Any]) -> str:
    body = json.dumps(payload, indent=4)
    return (
        "import requests\n\n"
        f"url = \"{url}\"\n"
        f"payload = {body}\n\n"
        f"response = requests.{method.lower()}(url, json=payload, timeout=30)\n"
        "response.raise_for_status()\n"
        "print(response.json())"
    )


def build_ingest_api_spec(base_url: str | None = None) -> dict[str, Any]:
    """Return accurate endpoint metadata, schema, and examples for POST /api/ingest."""
    resolved_base = (base_url or get_api_base_url()).rstrip("/")
    endpoint = "/api/ingest"
    url = f"{resolved_base}{endpoint}"
    example_payload: dict[str, Any] = {
        "text": "Alex migrated the backend from Java to Node.js on 2025-09-20.",
        "source_type": "user_input",
        "source_label": "api-client",
        "reliability_weight": 0.85,
        "metadata": {"channel": "api-docs"},
    }
    example_response: dict[str, Any] = {
        "source_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
        "raw_input": example_payload["text"],
        "results": [
            {
                "observation_id": "8b7d4e21-2c11-4f42-9c2d-1a9e9101a001",
                "memory_id": "5c2e9a10-4b88-4c1a-8f01-7d8e12345678",
                "version_id": "a1b2c3d4-1111-4222-8333-444455556666",
                "outcome": "updated",
                "explanation": "Superseded existing version because a newer valid_from date was observed.",
                "fact": {
                    "subject": "alex",
                    "predicate": "programming_language",
                    "value": "node.js",
                    "context": "backend",
                    "valid_from": "2025-09-20T00:00:00Z",
                    "valid_to": None,
                    "confidence": 0.95,
                    "is_historical": False,
                },
                "comparison_details": {
                    "previous_version_id": "99998888-7777-4666-8555-444433332222",
                    "previous_value": "java",
                },
            }
        ],
    }
    schema_fields = [
        {"field": "text", "type": "string", "required": "Yes", "default": "—", "description": "Natural-language statement to extract and ingest (min_length=1)."},
        {"field": "source_type", "type": "string", "required": "No", "default": "\"user_input\"", "description": "Origin type, e.g. user_input, document, agent_observation, api_event."},
        {"field": "source_label", "type": "string", "required": "No", "default": "\"manual\"", "description": "Human-readable source identifier recorded for provenance."},
        {"field": "reliability_weight", "type": "float", "required": "No", "default": "0.80", "description": "Source trust score between 0.0 and 1.0."},
        {"field": "metadata", "type": "object", "required": "No", "default": "{}", "description": "Arbitrary JSON key-value metadata stored with the source."},
    ]
    return {
        "method": "POST",
        "endpoint": endpoint,
        "url": url,
        "schema_name": "IngestRequest",
        "response_schema_name": "IngestResponse",
        "schema_fields": schema_fields,
        "example_payload": example_payload,
        "example_response": example_response,
        "curl": _format_curl("POST", url, example_payload),
        "python": _format_python_requests("POST", url, example_payload),
    }


def build_retrieve_api_spec(base_url: str | None = None) -> dict[str, Any]:
    """Return accurate endpoint metadata, schema, and examples for POST /api/retrieve."""
    resolved_base = (base_url or get_api_base_url()).rstrip("/")
    endpoint = "/api/retrieve"
    stream_endpoint = "/api/retrieve/stream"
    url = f"{resolved_base}{endpoint}"
    example_payload: dict[str, Any] = {
        "query": "What programming language does Alex use for backend?",
        "include_historical": False,
        "as_of": None,
        "top_k": 8,
        "synthesize_answer": True,
        "use_graph_expansion": True,
        "graph_hops": 1,
    }
    example_response: dict[str, Any] = {
        "query": example_payload["query"],
        "include_historical": False,
        "as_of": None,
        "items": [
            {
                "memory_id": "5c2e9a10-4b88-4c1a-8f01-7d8e12345678",
                "version_id": "a1b2c3d4-1111-4222-8333-444455556666",
                "version_number": 3,
                "status": "current",
                "subject": "alex",
                "predicate": "programming_language",
                "value": "node.js",
                "context": "backend",
                "valid_from": "2025-09-20T00:00:00Z",
                "valid_to": None,
                "recorded_at": "2025-09-20T00:05:12Z",
                "confidence": 0.95,
                "similarity": 0.91,
                "evidence_count": 2,
                "retrieval_source": "semantic",
                "supersedes_version_id": "99998888-7777-4666-8555-444433332222",
                "decision_reason": "Superseded Java based on explicit migration date.",
            }
        ],
        "graph_paths": [
            {
                "from": "alex",
                "relation": "programming_language",
                "to": "node.js",
                "context": "backend",
            }
        ],
        "integrity_warnings": [],
        "synthesized_answer": "Alex currently uses Node.js for backend development (since 2025-09-20).",
    }
    schema_fields = [
        {"field": "query", "type": "string", "required": "Yes", "default": "—", "description": "Natural-language question or semantic lookup query (min_length=1)."},
        {"field": "include_historical", "type": "boolean", "required": "No", "default": "false", "description": "Include superseded historical versions alongside current memories."},
        {"field": "as_of", "type": "datetime | null", "required": "No", "default": "null", "description": "ISO-8601 timestamp for point-in-time temporal retrieval."},
        {"field": "top_k", "type": "integer", "required": "No", "default": "8", "description": "Maximum number of semantic matches to return (1..50)."},
        {"field": "synthesize_answer", "type": "boolean", "required": "No", "default": "true", "description": "Generate an evidence-backed natural-language answer."},
        {"field": "use_graph_expansion", "type": "boolean", "required": "No", "default": "true", "description": "Expand retrieval across connected entities in the NetworkX graph."},
        {"field": "graph_hops", "type": "integer", "required": "No", "default": "1", "description": "Number of relationship hops to traverse when graph expansion is enabled (1..3)."},
    ]
    return {
        "method": "POST",
        "endpoint": endpoint,
        "stream_endpoint": stream_endpoint,
        "url": url,
        "stream_url": f"{resolved_base}{stream_endpoint}",
        "schema_name": "RetrieveRequest",
        "response_schema_name": "RetrieveResponse",
        "schema_fields": schema_fields,
        "example_payload": example_payload,
        "example_response": example_response,
        "curl": _format_curl("POST", url, example_payload),
        "python": _format_python_requests("POST", url, example_payload),
    }


def _render_endpoint_header(spec: dict[str, Any], summary: str) -> None:
    st.markdown(
        '<div class="mm-api-panel">'
        '<div class="mm-api-bar">'
        f'<span class="mm-method-badge">{spec["method"]}</span>'
        f'<span class="mm-endpoint-path">{spec["endpoint"]}</span>'
        '<span class="mm-pill mm-pill-muted">application/json</span>'
        "</div>"
        f'<div style="font-size:0.84rem;color:#CBD5E1;margin-top:0.5rem;">{summary}</div>'
        '<div style="font-size:0.78rem;color:#9CA3AF;margin-top:0.35rem;">'
        'Send a JSON body with header <code>Content-Type: application/json</code> to the endpoint URL below (click the copy icon on any code block).'
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.code(spec["url"], language="text")


def _render_code_examples(spec: dict[str, Any]) -> None:
    t_json, t_curl, t_py, t_resp = st.tabs(["Request JSON", "cURL", "Python (requests)", "Expected Response"])
    with t_json:
        st.code(json.dumps(spec["example_payload"], indent=2), language="json")
    with t_curl:
        st.code(spec["curl"], language="bash")
    with t_py:
        st.code(spec["python"], language="python")
    with t_resp:
        st.code(json.dumps(spec["example_response"], indent=2), language="json")


def _render_schema_table(spec: dict[str, Any]) -> None:
    st.markdown(f"**Request Schema (`{spec['schema_name']}`)**")
    st.dataframe(spec["schema_fields"], use_container_width=True, hide_index=True)


def _execute_live_post(
    api_post_fn: Callable[[str, dict[str, Any]], Any],
    endpoint: str,
    payload_text: str,
) -> None:
    """Parse JSON payload, call api_post_fn, and render response or error."""
    try:
        parsed = json.loads(payload_text)
    except json.JSONDecodeError as exc:
        st.error(f"Invalid JSON payload: {exc}")
        return
    try:
        data = api_post_fn(endpoint, parsed)
    except Exception as exc:
        st.error(f"API request failed ({endpoint}): {exc}")
        return
    st.success(f"200 OK — {endpoint} succeeded")
    st.json(data)


def render_ingest_api_mode(api_post_fn: Callable[[str, dict[str, Any]], Any]) -> None:
    """Render FastAPI documentation, snippets, and live tester for POST /api/ingest."""
    spec = build_ingest_api_spec()
    _render_endpoint_header(
        spec,
        "Extracts structured facts from natural language, resolves conflicts/temporal updates, and persists versions + evidence.",
    )
    _render_schema_table(spec)
    _render_code_examples(spec)

    with st.expander("Try Live API Request (POST /api/ingest)", expanded=False):
        payload_text = st.text_area(
            "JSON Request Body",
            value=json.dumps(spec["example_payload"], indent=2),
            height=170,
            key="api_ingest_payload_editor",
        )
        if st.button("Send POST /api/ingest", type="primary", key="api_ingest_send_btn"):
            _execute_live_post(api_post_fn, spec["endpoint"], payload_text)


def render_retrieve_api_mode(api_post_fn: Callable[[str, dict[str, Any]], Any]) -> None:
    """Render FastAPI documentation, snippets, and live tester for POST /api/retrieve."""
    spec = build_retrieve_api_spec()
    _render_endpoint_header(
        spec,
        f"Semantic + graph-expanded temporal retrieval. For live SSE events, stream from `POST {spec['stream_endpoint']}`.",
    )
    _render_schema_table(spec)
    _render_code_examples(spec)

    with st.expander("How Context, Temporal Data & Provenance Appear in the Response", expanded=True):
        st.markdown(
            "- **Context-aware retrieval:** Each item in `items[]` includes `context` (for example `\"backend\"`) and `retrieval_source` (`\"semantic\"` or graph-expanded), while `graph_paths` records multi-hop entity relationships traversed when `use_graph_expansion` is `true`.\n"
            "- **Temporal information:** Every `RetrievedMemoryItem` exposes `valid_from`, `valid_to` (`null` for active facts), and `recorded_at`. Requesting `as_of` evaluates validity at a specific timestamp, and `include_historical: true` returns superseded versions.\n"
            "- **Evidence & provenance:** `evidence_count` reports supporting observations, `confidence` and `similarity` score reliability and match strength, `supersedes_version_id` links to the prior version in the lineage chain, and `decision_reason` explains why the version was created or updated."
        )

    with st.expander("Try Live API Request (POST /api/retrieve)", expanded=False):
        payload_text = st.text_area(
            "JSON Request Body",
            value=json.dumps(spec["example_payload"], indent=2),
            height=190,
            key="api_retrieve_payload_editor",
        )
        if st.button("Send POST /api/retrieve", type="primary", key="api_retrieve_send_btn"):
            _execute_live_post(api_post_fn, spec["endpoint"], payload_text)
