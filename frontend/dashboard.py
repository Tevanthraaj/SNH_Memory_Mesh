"""MemoryMesh Streamlit Dashboard (pure HTTP client for the FastAPI backend)."""

from datetime import datetime, timezone
import os
from typing import Any

import httpx
import streamlit as st
import streamlit.components.v1 as components

try:
    from frontend.graph_view import (
        fetch_graph_state,
        map_graph_for_renderer,
        render_graph_html,
    )
except ImportError:
    from graph_view import (
        fetch_graph_state,
        map_graph_for_renderer,
        render_graph_html,
    )

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="MemoryMesh — Conflict-Aware Memory Engine",
    page_icon="🧠",
    layout="wide",
)

if "graph_revision" not in st.session_state:
    st.session_state["graph_revision"] = 0

OUTCOME_BADGES = {
    "accepted_new": "🟢 Accepted New",
    "duplicate": "🔵 Duplicate (Evidence Attached)",
    "updated": "🟡 Genuine Update (New Version)",
    "contextual_coexistence": "🟣 Contextual Coexistence",
    "conflict_pending_review": "🔴 Conflict (Pending Review)",
    "uncertain_pending_review": "🟠 Uncertain (Pending Review)",
    "resolved_accepted": "✅ Resolved (Accepted)",
    "rejected": "⚫ Rejected",
}


def api_get(path: str, params: dict[str, Any] | None = None) -> Any:
    with httpx.Client(timeout=30.0) as client:
        resp = client.get(f"{API_BASE_URL}{path}", params=params)
        resp.raise_for_status()
        return resp.json()


def api_post(path: str, payload: dict[str, Any]) -> Any:
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(f"{API_BASE_URL}{path}", json=payload)
        resp.raise_for_status()
        return resp.json()


st.title("🧠 MemoryMesh")
st.caption("General-purpose, conflict-aware long-term memory management engine")

with st.sidebar:
    st.subheader("Backend Status")
    try:
        health = api_get("/health")
        st.success(f"API Online ({health.get('status', 'ok')})")
    except Exception as exc:
        st.error(f"API Unreachable at {API_BASE_URL}: {exc}")
    st.markdown(f"**Endpoint:** `{API_BASE_URL}`")

tabs = st.tabs(
    [
        "1. Memory Ingestion",
        "2. Memory Explorer",
        "3. Conflict Lab",
        "4. Version History",
        "5. Memory Retrieval",
        "6. Graph Visualization",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1: Memory Ingestion
# ---------------------------------------------------------------------------
with tabs[0]:
    st.header("Memory Ingestion")
    st.write("Submit natural-language statements. MemoryMesh extracts atomic facts, compares them against existing knowledge, and deterministically resolves duplicates, updates, contexts, and conflicts.")

    with st.form("ingest_form"):
        text_input = st.text_area(
            "Natural-language statement",
            placeholder="e.g., Acme Corp's primary database is PostgreSQL.",
            height=110,
        )
        col1, col2, col3 = st.columns(3)
        with col1:
            source_type = st.selectbox("Source Type", ["user_input", "document", "agent_observation", "api_event"])
        with col2:
            source_label = st.text_input("Source Label", value="manual-entry")
        with col3:
            reliability = st.slider("Source Reliability", min_value=0.0, max_value=1.0, value=0.80, step=0.05)
        submitted = st.form_submit_button("Ingest Statement", type="primary")

    if submitted:
        if not text_input.strip():
            st.warning("Please enter a statement.")
        else:
            try:
                res = api_post(
                    "/api/ingest",
                    {
                        "text": text_input.strip(),
                        "source_type": source_type,
                        "source_label": source_label.strip() or "manual",
                        "reliability_weight": reliability,
                    },
                )
                st.session_state["graph_revision"] += 1
                st.success(f"Processed {len(res['results'])} extracted fact(s) (Source ID: `{res['source_id']}`).")
                for idx, item in enumerate(res["results"], start=1):
                    badge = OUTCOME_BADGES.get(item["outcome"], item["outcome"])
                    with st.expander(f"Fact #{idx}: {badge}", expanded=True):
                        fact = item["fact"]
                        st.markdown(
                            f"**({fact['subject']}, `{fact['predicate']}`, {fact['value']})**  \n"
                            f"**Context:** `{fact['context']}` | **Confidence:** `{fact['confidence']:.2f}`"
                        )
                        st.info(f"**Decision Explanation:** {item['explanation']}")
                        st.caption(
                            f"Observation ID: `{item['observation_id']}` | "
                            f"Memory ID: `{item.get('memory_id')}` | "
                            f"Version ID: `{item.get('version_id')}`"
                        )
                        if item.get("comparison_details"):
                            st.json(item["comparison_details"])
            except Exception as exc:
                st.error(f"Ingestion failed: {exc}")

# ---------------------------------------------------------------------------
# Tab 2: Memory Explorer
# ---------------------------------------------------------------------------
with tabs[1]:
    st.header("Memory Explorer")
    col_f1, col_f2 = st.columns([3, 1])
    with col_f1:
        subject_filter = st.text_input("Filter by subject", placeholder="e.g., Acme Corp")
    with col_f2:
        st.write("")
        st.write("")
        refresh_explorer = st.button("Refresh Explorer")

    try:
        memories = api_get("/api/memories", params={"subject": subject_filter or None, "limit": 200})
        if not memories:
            st.info("No accepted memories stored yet.")
        else:
            st.write(f"Showing **{len(memories)}** active current memory record(s).")
            st.dataframe(
                [
                    {
                        "memory_id": m["memory_id"],
                        "subject": m["subject"],
                        "predicate": m["predicate"],
                        "value": m["value"],
                        "context": m["context"],
                        "version": f"v{m['version_number']}",
                        "confidence": round(m["confidence"], 2),
                        "evidence_count": m["evidence_count"],
                        "recorded_at": m["recorded_at"],
                    }
                    for m in memories
                ],
                use_container_width=True,
            )

        with st.expander("Rich Memory Groupings (Entity & Topic Links)"):
            groups = api_get("/api/groups")
            if groups:
                st.dataframe(groups, use_container_width=True)
            else:
                st.caption("No groupings created yet.")
    except Exception as exc:
        st.error(f"Failed to load memories: {exc}")

# ---------------------------------------------------------------------------
# Tab 3: Conflict Lab
# ---------------------------------------------------------------------------
with tabs[2]:
    st.header("Conflict Lab")
    outcome_filter = st.selectbox(
        "Filter by Outcome",
        [
            "All",
            "conflict_pending_review",
            "uncertain_pending_review",
            "duplicate",
            "updated",
            "contextual_coexistence",
            "accepted_new",
            "resolved_accepted",
            "rejected",
        ],
    )
    try:
        obs_list = api_get(
            "/api/observations",
            params={"outcome": None if outcome_filter == "All" else outcome_filter, "limit": 200},
        )
        if not obs_list:
            st.info("No observations match the selected filter.")
        else:
            for obs in obs_list:
                badge = OUTCOME_BADGES.get(obs["outcome"], obs["outcome"])
                title = f"{badge} — ({obs['subject_norm']}, {obs['predicate_norm']}, {obs['value_norm']})"
                with st.expander(title, expanded=obs["outcome"] in ("conflict_pending_review", "uncertain_pending_review")):
                    st.markdown(f"**Raw Statement:** {obs['raw_statement']}")
                    st.markdown(f"**Explanation:** {obs['explanation']}")
                    st.caption(
                        f"Observation ID: `{obs['id']}` | Target Memory: `{obs.get('target_memory_id')}` | "
                        f"Confidence: `{obs['extraction_confidence']:.2f}` | Observed: `{obs['observed_at']}`"
                    )
                    if obs.get("comparison_details"):
                        st.json(obs["comparison_details"])

                    if obs["outcome"] in ("conflict_pending_review", "uncertain_pending_review"):
                        note = st.text_input("Review note", key=f"note_{obs['id']}", placeholder="Optional justification")
                        b1, b2, b3 = st.columns(3)
                        with b1:
                            if obs.get("target_memory_id") and st.button("Accept as Update", key=f"upd_{obs['id']}"):
                                api_post(f"/api/observations/{obs['id']}/resolve", {"action": "accept_as_update", "review_note": note})
                                st.session_state["graph_revision"] += 1
                                st.rerun()
                        with b2:
                            if st.button("Accept as New Memory", key=f"new_{obs['id']}"):
                                api_post(f"/api/observations/{obs['id']}/resolve", {"action": "accept_as_new", "review_note": note})
                                st.session_state["graph_revision"] += 1
                                st.rerun()
                        with b3:
                            if st.button("Reject Observation", key=f"rej_{obs['id']}"):
                                api_post(f"/api/observations/{obs['id']}/resolve", {"action": "reject", "review_note": note})
                                st.session_state["graph_revision"] += 1
                                st.rerun()
                    elif obs.get("reviewed_at"):
                        st.success(f"Reviewed at {obs['reviewed_at']}: {obs.get('review_note', '')}")
    except Exception as exc:
        st.error(f"Failed to load Conflict Lab: {exc}")

# ---------------------------------------------------------------------------
# Tab 4: Version History
# ---------------------------------------------------------------------------
with tabs[3]:
    st.header("Version History")
    try:
        current_mems = api_get("/api/memories", params={"limit": 200})
        options = {
            f"{m['subject']} | {m['predicate']} = {m['value']} ({m['memory_id'][:8]}...)": m["memory_id"]
            for m in current_mems
        }
        selected_label = st.selectbox("Select a Logical Memory", options=list(options.keys())) if options else None
        manual_id = st.text_input("Or paste Memory UUID directly", value="")
        target_id = manual_id.strip() or (options[selected_label] if selected_label else "")

        if target_id:
            history = api_get(f"/api/memories/{target_id}/history")
            for v in history:
                status_icon = "🟢 CURRENT" if v["status"] == "current" else "📜 SUPERSEDED"
                with st.container(border=True):
                    st.markdown(
                        f"### Version {v['version_number']} — {status_icon}  \n"
                        f"**Value:** `{v['value']}` | **Context:** `{v['context']}` | "
                        f"**Confidence:** `{v['confidence']:.2f}` | **Evidence Count:** `{v['evidence_count']}`"
                    )
                    st.markdown(f"**Decision Reason:** {v['decision_reason']}")
                    st.caption(
                        f"Version ID: `{v['id']}` | Supersedes: `{v.get('supersedes_version_id')}` | "
                        f"Valid From: `{v.get('valid_from')}` | Valid To: `{v.get('valid_to')}` | "
                        f"Recorded: `{v['recorded_at']}`"
                    )
            with st.expander("NetworkX Graph Relationships & Provenance"):
                subgraph = api_get(f"/api/memories/{target_id}/graph", params={"max_hops": 1, "include_historical": True})
                st.write("**Provenance Sources (SUPPORTS):**")
                if subgraph.get("provenance"):
                    st.dataframe(subgraph["provenance"], use_container_width=True)
                else:
                    st.caption("No provenance links found.")
                st.write("**Connected Memories:**")
                if subgraph.get("paths"):
                    for p in subgraph["paths"]:
                        st.markdown(f"- `{p['target_memory_id']}` via `{p['description']}`")
                else:
                    st.caption("No connected memories discovered.")
    except Exception as exc:
        st.error(f"Failed to load version history: {exc}")

# ---------------------------------------------------------------------------
# Tab 5: Memory Retrieval
# ---------------------------------------------------------------------------
with tabs[4]:
    st.header("Memory Retrieval")
    with st.form("retrieve_form"):
        query_text = st.text_input("Ask a question or search memories", placeholder="e.g., What database does Acme Corp use?")
        c1, c2, c3 = st.columns(3)
        with c1:
            include_hist = st.checkbox("Include historical (superseded) versions", value=False)
            use_graph = st.checkbox("Use NetworkX graph expansion", value=True)
        with c2:
            use_as_of = st.checkbox("Point-in-time query (as_of)", value=False)
            as_of_dt = st.text_input("As-of ISO timestamp (UTC)", value=datetime.now(timezone.utc).isoformat()) if use_as_of else None
            graph_hops = st.slider("Graph hops", min_value=1, max_value=3, value=1)
        with c3:
            top_k = st.slider("Top K results", min_value=1, max_value=25, value=8)
            synthesize = st.checkbox("Synthesize grounded answer via Groq", value=True)
        run_query = st.form_submit_button("Retrieve Memories", type="primary")

    if run_query and query_text.strip():
        try:
            payload: dict[str, Any] = {
                "query": query_text.strip(),
                "include_historical": include_hist,
                "top_k": top_k,
                "synthesize_answer": synthesize,
                "use_graph_expansion": use_graph,
                "graph_hops": graph_hops,
            }
            if use_as_of and as_of_dt:
                payload["as_of"] = as_of_dt.strip()
            res = api_post("/api/retrieve", payload)

            if res.get("synthesized_answer"):
                st.subheader("Grounded Answer")
                st.info(res["synthesized_answer"])

            st.subheader(f"Retrieved Memory Versions ({len(res['items'])})")
            if not res["items"]:
                st.warning("No matching memories found.")
            else:
                st.dataframe(
                    [
                        {
                            "source": item.get("retrieval_source", "vector"),
                            "status": item["status"],
                            "version": f"v{item['version_number']}",
                            "subject": item["subject"],
                            "predicate": item["predicate"],
                            "value": item["value"],
                            "context": item["context"],
                            "similarity": round(item["similarity"], 3),
                            "valid_from": item["valid_from"],
                            "valid_to": item["valid_to"],
                            "recorded_at": item["recorded_at"],
                            "memory_id": item["memory_id"],
                        }
                        for item in res["items"]
                    ],
                    use_container_width=True,
                )
            if res.get("graph_paths"):
                with st.expander(f"NetworkX Graph Relationship Paths ({len(res['graph_paths'])})"):
                    for p in res["graph_paths"]:
                        st.markdown(f"- **{p['target_memory_id']}**: `{p['description']}`")
        except Exception as exc:
            st.error(f"Retrieval failed: {exc}")

# ---------------------------------------------------------------------------
# Tab 6: Graph Visualization
# ---------------------------------------------------------------------------
with tabs[5]:
    st.header("Knowledge Graph Visualization")
    g_col1, g_col2, g_col3 = st.columns([2, 2, 1])
    with g_col1:
        graph_include_hist = st.checkbox(
            "Include historical (superseded) versions",
            value=False,
            key="graph_include_hist",
        )
    with g_col2:
        st.caption(f"Graph revision: `#{st.session_state['graph_revision']}` (auto-updates after ingestion)")
    with g_col3:
        force_refresh = st.button("Refresh Graph", key="graph_force_refresh")

    with st.spinner("Loading knowledge graph from backend..."):
        graph_state = fetch_graph_state(
            api_get,
            include_historical=graph_include_hist,
            refresh=force_refresh,
        )

    if graph_state["status"] == "error":
        st.error(f"Failed to load knowledge graph: {graph_state['error']}")
        if st.button("Retry", key="graph_retry_btn"):
            st.rerun()
    elif graph_state["status"] == "empty":
        st.info(
            "**No memories to visualize yet.**  \n"
            "Ingest natural-language statements in the **Memory Ingestion** tab and the "
            "knowledge graph will appear here automatically."
        )
    else:
        payload = graph_state["data"]
        stats = payload.get("stats", {})
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Nodes", stats.get("node_count", 0))
        m2.metric("Edges", stats.get("edge_count", 0))
        m3.metric("Entities", stats.get("node_counts_by_type", {}).get("entity", 0))
        m4.metric("Memories", stats.get("node_counts_by_type", {}).get("memory", 0))

        if payload.get("integrity_warnings"):
            for warn in payload["integrity_warnings"]:
                st.warning(warn)

        mapped = map_graph_for_renderer(payload)
        components.html(render_graph_html(mapped, height=620), height=640, scrolling=False)

