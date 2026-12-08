"""MemoryMesh — Dark-first AI SaaS interface built on Streamlit + FastAPI."""

from datetime import datetime, timezone
from html import escape
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

try:
    from frontend.api_client import api_get, api_post, api_stream_post, get_api_base_url
    from frontend.graph_view import (
        fetch_graph_state,
        map_graph_for_renderer,
        render_graph_html,
    )
    from frontend.retrieval_graph import (
        build_retrieval_subgraph,
        render_retrieval_graph_html,
    )
    from frontend.api_docs_view import (
        render_ingest_api_mode,
        render_retrieve_api_mode,
    )
    from frontend.styles import CUSTOM_CSS, kpi_card, page_header, status_pill
except ImportError:
    from api_client import api_get, api_post, api_stream_post, get_api_base_url
    from api_docs_view import (
        render_ingest_api_mode,
        render_retrieve_api_mode,
    )
    from graph_view import (
        fetch_graph_state,
        map_graph_for_renderer,
        render_graph_html,
    )
    from retrieval_graph import (
        build_retrieval_subgraph,
        render_retrieval_graph_html,
    )
    from styles import CUSTOM_CSS, kpi_card, page_header, status_pill


st.set_page_config(
    page_title="MemoryMesh — Long-Term AI Memory Engine",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.session_state.setdefault("graph_revision", 0)
st.session_state.setdefault("chat_history", [])
st.session_state.setdefault("pending_query", None)


def _format_date(val: Any, fallback: str = "Unknown") -> str:
    """Format ISO-8601 timestamp as YYYY-MM-DD date string for clean UI display."""
    if not val:
        return fallback
    s = str(val).strip()
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).date().isoformat()
    except ValueError:
        return s[:10] if len(s) >= 10 else s

PAGES = [
    "Dashboard",
    "Ask Memory",
    "Memory Explorer",
    "Knowledge Graph",
    "Timeline",
    "Conflict Resolution",
    "Settings",
]

# ---------------------------------------------------------------------------
# Sidebar: Branding, Navigation, Live System Health
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="display:flex;align-items:center;gap:10px;padding:4px 0 12px 0;border-bottom:1px solid #242936;margin-bottom:12px;">
          <svg width="26" height="26" viewBox="0 0 24 24" fill="none">
            <rect x="2" y="2" width="20" height="20" rx="6" fill="#181C25" stroke="#6366F1" stroke-width="1.6"/>
            <circle cx="8" cy="9" r="2" fill="#06B6D4"/>
            <circle cx="16" cy="9" r="2" fill="#6366F1"/>
            <circle cx="12" cy="16" r="2" fill="#10B981"/>
            <path d="M9.7 9.8L14.3 9.8M8.9 10.8L11.2 14.3M15.1 10.8L12.8 14.3" stroke="#9CA3AF" stroke-width="1.3"/>
          </svg>
          <div>
            <div style="font-weight:600;font-size:0.98rem;color:#F3F4F6;line-height:1.1;">MemoryMesh</div>
            <div style="font-size:0.72rem;color:#9CA3AF;">Conflict-Aware Memory</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    active_page = st.radio(
        "Navigation",
        PAGES,
        key="nav_page",
        label_visibility="collapsed",
    )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.72rem;text-transform:uppercase;letter-spacing:0.06em;color:#9CA3AF;margin-bottom:6px;'>System Status</div>", unsafe_allow_html=True)
    try:
        health = api_get("/health")
        api_online = health.get("status") == "ok"
        st.markdown(
            '<div class="mm-card" style="padding:0.65rem 0.8rem;">'
            '<span class="mm-pill mm-pill-green">API Online</span>'
            f'<div class="mm-mono" style="margin-top:6px;">{escape(get_api_base_url())}</div>'
            "</div>",
            unsafe_allow_html=True,
        )
    except Exception as exc:
        api_online = False
        st.markdown(
            '<div class="mm-card" style="padding:0.65rem 0.8rem;">'
            '<span class="mm-pill mm-pill-red">API Offline</span>'
            f'<div class="mm-mono" style="margin-top:6px;">{escape(str(exc)[:80])}</div>'
            "</div>",
            unsafe_allow_html=True,
        )


def _render_evidence_cards(
    items: list[dict[str, Any]],
    graph_paths: list[dict[str, Any]],
    turn_idx: int = 0,
) -> None:
    """Render Perplexity-style expandable evidence citations with click-to-highlight in graph."""
    if not items:
        return
    with st.expander(f"Evidence & Retrieved Memories ({len(items)})", expanded=False):
        for item_idx, item in enumerate(items):
            src_cls = "mm-pill-cyan" if item.get("retrieval_source") == "graph" else "mm-pill-indigo"
            st_cls = "mm-pill-green" if item["status"] == "current" else "mm-pill-amber"
            valid_from = _format_date(item.get("valid_from"), "Unknown")
            valid_to = _format_date(item.get("valid_to"), "Present")
            col_card, col_btn = st.columns([5, 1])
            with col_card:
                st.markdown(
                    f'<div class="mm-card">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">'
                    f'<strong>{escape(item["subject"])} · <code>{escape(item["predicate"])}</code> → {escape(item["value"])}</strong>'
                    f'<div>'
                    f'<span class="mm-pill {src_cls}">{escape(item.get("retrieval_source", "vector"))}</span> '
                    f'<span class="mm-pill {st_cls}">v{item["version_number"]} · {escape(item["status"])}</span>'
                    f'</div></div>'
                    f'<div class="mm-mono" style="margin-top:6px;">'
                    f'Similarity: {item["similarity"]:.3f} · Confidence: {item["confidence"]:.2f} · '
                    f'From: {escape(valid_from)} → To: {escape(valid_to)} · Recorded: {escape(_format_date(item.get("recorded_at")))}'
                    f'</div>'
                    f'{"<div style=\'font-size:0.8rem;color:#9CA3AF;margin-top:4px;\'>Reason: " + escape(item["decision_reason"]) + "</div>" if item.get("decision_reason") else ""}'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with col_btn:
                if st.button("Highlight", key=f"hl_{turn_idx}_{item_idx}", use_container_width=True):
                    st.session_state[f"highlight_node_{turn_idx}"] = f"mem:{item['version_id']}"
                    st.rerun()
    if graph_paths:
        with st.expander(f"Graph Relationship Paths ({len(graph_paths)})", expanded=False):
            for path in graph_paths:
                st.markdown(f"- `{path['target_memory_id']}`: `{path['description']}`")


# ---------------------------------------------------------------------------
# Page 1: Dashboard
# ---------------------------------------------------------------------------
if active_page == "Dashboard":
    st.markdown(
        page_header(
            "Memory System Overview",
            "Real-time telemetry across PostgreSQL memories, NetworkX entities, and conflict resolution.",
        ),
        unsafe_allow_html=True,
    )

    try:
        with st.spinner("Loading live memory telemetry..."):
            memories = api_get("/api/memories", params={"limit": 500})
            observations = api_get("/api/observations", params={"limit": 200})
            graph_state = fetch_graph_state(api_get, include_historical=False)

        graph_stats = (graph_state.get("data") or {}).get("stats", {})
        node_counts = graph_stats.get("node_counts_by_type", {})
        pending_count = sum(
            1
            for o in observations
            if o["outcome"] in ("conflict_pending_review", "uncertain_pending_review")
        )

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(kpi_card("Active Memories", len(memories), "Current logical facts"), unsafe_allow_html=True)
        with c2:
            st.markdown(kpi_card("Knowledge Entities", node_counts.get("entity", 0), "Normalized graph subjects & values"), unsafe_allow_html=True)
        with c3:
            st.markdown(kpi_card("Graph Relationships", graph_stats.get("edge_count", 0), f"{graph_stats.get('node_count', 0)} total nodes"), unsafe_allow_html=True)
        with c4:
            st.markdown(kpi_card("Pending Review", pending_count, f"{len(observations)} total observations"), unsafe_allow_html=True)

        st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)
        col_left, col_right = st.columns([3, 2])

        with col_left:
            st.subheader("Recent Memory Activity")
            if not observations:
                st.info("No ingestion activity recorded yet. Use Ask Memory to ingest statements.")
            else:
                for obs in observations[:8]:
                    st.markdown(
                        f'<div class="mm-card">'
                        f'<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">'
                        f'<strong>{escape(obs["subject_norm"])} · {escape(obs["predicate_norm"])} → {escape(obs["value_norm"])}</strong>'
                        f'{status_pill(obs["outcome"])}'
                        f'</div>'
                        f'<div style="font-size:0.84rem;color:#9CA3AF;margin-top:4px;">{escape(obs["raw_statement"])}</div>'
                        f'<div class="mm-mono" style="margin-top:4px;">Observed: {escape(str(obs["observed_at"]))} · Confidence: {obs["extraction_confidence"]:.2f}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

        with col_right:
            st.subheader("Recent Conversations")
            chats = st.session_state["chat_history"]
            if not chats:
                st.info("No queries asked in this session yet. Open Ask Memory to query your knowledge base.")
            else:
                for turn in reversed(chats[-4:]):
                    st.markdown(
                        f'<div class="mm-card">'
                        f'<div style="font-weight:500;font-size:0.88rem;">{escape(turn["query"])}</div>'
                        f'<div style="font-size:0.82rem;color:#9CA3AF;margin-top:4px;">{escape((turn.get("answer") or "")[:160])}</div>'
                        f'<div class="mm-mono" style="margin-top:4px;">{len(turn.get("items", []))} retrieved source(s)</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            st.subheader("Observation Breakdown")
            if observations:
                counts: dict[str, int] = {}
                for obs in observations:
                    counts[obs["outcome"]] = counts.get(obs["outcome"], 0) + 1
                st.bar_chart(counts, height=200)
            else:
                st.caption("Observation metrics will appear once statements are ingested.")

    except Exception as exc:
        st.error(f"Failed to load dashboard telemetry: {exc}")


# ---------------------------------------------------------------------------
# Page 2: Ask Memory (AI Chat & Ingestion)
# ---------------------------------------------------------------------------
elif active_page == "Ask Memory":
    st.markdown(
        page_header(
            "Ask Memory",
            "Query long-term memory with evidence citations, or ingest new natural-language facts.",
        ),
        unsafe_allow_html=True,
    )

    st.session_state.setdefault("ask_memory_primary_mode", "Ask Memory (Chat)")
    mode = st.session_state["ask_memory_primary_mode"]

    st.markdown(
        '<div class="mm-workspace-eyebrow">MEMORY WORKSPACE</div>'
        '<div class="mm-workspace-heading">What would you like to do?</div>',
        unsafe_allow_html=True,
    )

    pcol1, pcol2 = st.columns(2, gap="medium")
    with pcol1:
        is_chat = mode == "Ask Memory (Chat)"
        if st.button(
            "Ask Memory\n\nSearch and interact with stored memories.",
            key="primary_mode_chat_btn",
            use_container_width=True,
            type="primary" if is_chat else "secondary",
        ):
            if not is_chat:
                st.session_state["ask_memory_primary_mode"] = "Ask Memory (Chat)"
                st.rerun()

    with pcol2:
        is_ingest = mode == "Ingest New Knowledge"
        if st.button(
            "Ingest Knowledge\n\nAdd new information to long-term memory.",
            key="primary_mode_ingest_btn",
            use_container_width=True,
            type="primary" if is_ingest else "secondary",
        ):
            if not is_ingest:
                st.session_state["ask_memory_primary_mode"] = "Ingest New Knowledge"
                st.rerun()

    st.markdown('<div class="mm-section-divider"></div>', unsafe_allow_html=True)

    def _render_secondary_mode_selector(state_key: str) -> str:
        st.session_state.setdefault(state_key, "Manual")
        st.markdown('<div class="mm-interaction-label">Interaction Mode</div>', unsafe_allow_html=True)
        selected = st.segmented_control(
            "Interaction Mode",
            ["Manual", "API"],
            default=st.session_state[state_key],
            key=f"{state_key}_segmented",
            format_func=lambda opt: ":material/keyboard: Manual" if opt == "Manual" else ":material/code: API",
            label_visibility="collapsed",
        )
        if selected and selected != st.session_state[state_key]:
            st.session_state[state_key] = selected
        return st.session_state[state_key]

    if mode == "Ask Memory (Chat)":
        retrieval_interaction = _render_secondary_mode_selector("retrieval_interaction_mode")
        if retrieval_interaction == "API":
            render_retrieve_api_mode(api_post)
        else:
            with st.expander("Retrieval Settings", expanded=False):
                r1, r2, r3, r4 = st.columns(4)
                with r1:
                    include_hist = st.checkbox("Include historical", value=False, key="chat_hist")
                with r2:
                    use_graph = st.checkbox("Graph expansion", value=True, key="chat_graph")
                with r3:
                    graph_hops = st.slider("Graph hops", 1, 3, 1, key="chat_hops")
                with r4:
                    top_k = st.slider("Top K", 1, 25, 8, key="chat_topk")
                use_as_of = st.checkbox("Point-in-time query (as_of UTC)", value=False, key="chat_use_as_of")
                as_of_val = (
                    st.text_input("As-of ISO timestamp", value=datetime.now(timezone.utc).isoformat(), key="chat_as_of")
                    if use_as_of
                    else None
                )

            if not st.session_state["chat_history"]:
                st.markdown(
                    '<div class="mm-card">'
                    '<div style="font-weight:600;margin-bottom:4px;">Ask anything about stored memories</div>'
                    '<div style="font-size:0.86rem;color:#9CA3AF;">Answers are grounded strictly in PostgreSQL versions and NetworkX graph relationships, with full temporal and source citations.</div>'
                    "</div>",
                    unsafe_allow_html=True,
                )
                examples = [
                    "What does Project Helios depend on?",
                    "What database does Project Helios use in production vs local development?",
                    "What session cache backend does Auth Gateway use?",
                ]
                ex_cols = st.columns(len(examples))
                for idx, ex in enumerate(examples):
                    if ex_cols[idx].button(ex, key=f"ex_{idx}", use_container_width=True):
                        st.session_state["pending_query"] = ex
                        st.rerun()

            total_turns = len(st.session_state["chat_history"])
            for turn_idx, turn in enumerate(st.session_state["chat_history"]):
                st.markdown(
                    f'<div class="mm-msg-user"><div class="mm-msg-role">You</div>{escape(turn["query"])}</div>',
                    unsafe_allow_html=True,
                )
                ans = turn.get("answer") or "No synthesized answer returned."
                st.markdown(
                    f'<div class="mm-msg-ai"><div class="mm-msg-role">MemoryMesh</div>{escape(ans)}</div>',
                    unsafe_allow_html=True,
                )
                if turn.get("integrity_warnings"):
                    for w in turn["integrity_warnings"]:
                        st.warning(w)
                _render_evidence_cards(turn.get("items", []), turn.get("graph_paths", []), turn_idx=turn_idx)
                if turn.get("subgraph"):
                    is_latest = turn_idx == total_turns - 1
                    hl_node = st.session_state.get(f"highlight_node_{turn_idx}")
                    with st.expander("Real-Time Retrieval Subgraph", expanded=is_latest):
                        components.html(
                            render_retrieval_graph_html(turn["subgraph"], highlight_node_id=hl_node, height=400),
                            height=415,
                            scrolling=False,
                        )

            prompt = st.chat_input("Ask MemoryMesh a question...")
            query_to_run = prompt or st.session_state.pop("pending_query", None)

            if query_to_run:
                st.markdown(
                    f'<div class="mm-msg-user"><div class="mm-msg-role">You</div>{escape(query_to_run)}</div>',
                    unsafe_allow_html=True,
                )
                status_slot = st.empty()
                graph_slot = st.empty()
                events: list[dict[str, Any]] = []
                final_res: dict[str, Any] | None = None
                stream_error: str | None = None

                try:
                    payload: dict[str, Any] = {
                        "query": query_to_run.strip(),
                        "include_historical": include_hist,
                        "top_k": top_k,
                        "synthesize_answer": True,
                        "use_graph_expansion": use_graph,
                        "graph_hops": graph_hops,
                    }
                    if use_as_of and as_of_val:
                        payload["as_of"] = as_of_val.strip()

                    for evt in api_stream_post("/api/retrieve/stream", payload):
                        events.append(evt)
                        subgraph = build_retrieval_subgraph(query_to_run.strip(), events)
                        status_slot.info(
                            f"{subgraph['stage_label']} · {len(subgraph['nodes'])} node(s) · {len(subgraph['edges'])} edge(s)"
                        )
                        with graph_slot.container():
                            components.html(
                                render_retrieval_graph_html(subgraph, height=380),
                                height=395,
                                scrolling=False,
                            )
                        if evt.get("event") == "answer_completed":
                            final_res = (evt.get("data") or {}).get("response")
                        elif evt.get("event") == "retrieval_error":
                            stream_error = (evt.get("data") or {}).get("error", "Retrieval error")

                    if stream_error:
                        st.error(f"Retrieval failed: {stream_error}")
                    elif final_res is not None:
                        final_subgraph = build_retrieval_subgraph(query_to_run.strip(), events)
                        st.session_state["chat_history"].append(
                            {
                                "query": query_to_run.strip(),
                                "answer": final_res.get("synthesized_answer"),
                                "items": final_res.get("items", []),
                                "graph_paths": final_res.get("graph_paths", []),
                                "integrity_warnings": final_res.get("integrity_warnings", []),
                                "subgraph": final_subgraph,
                            }
                        )
                        st.rerun()
                except Exception as exc:
                    st.error(f"Streaming retrieval failed: {exc}")

    else:
        ingest_interaction = _render_secondary_mode_selector("ingest_interaction_mode")
        if ingest_interaction == "API":
            render_ingest_api_mode(api_post)
        else:
            with st.form("ingest_form"):
                text_input = st.text_area(
                    "Natural-language statement",
                    placeholder="e.g., As of October 2026, Project Helios uses PostgreSQL 16 in production.",
                    height=110,
                )
                ic1, ic2, ic3 = st.columns(3)
                with ic1:
                    source_type = st.selectbox("Source Type", ["user_input", "document", "agent_observation", "api_event"])
                with ic2:
                    source_label = st.text_input("Source Label", value="manual-entry")
                with ic3:
                    reliability = st.slider("Source Reliability", 0.0, 1.0, 0.85, 0.05)
                submitted = st.form_submit_button("Ingest Statement", type="primary")

            if submitted:
                if not text_input.strip():
                    st.warning("Please enter a statement.")
                else:
                    with st.spinner("Extracting facts, embedding, and resolving conflicts..."):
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
                            st.success(f"Processed {len(res['results'])} fact(s) · Source `{res['source_id']}`")
                            for item in res["results"]:
                                fact = item["fact"]
                                st.markdown(
                                    f'<div class="mm-card">'
                                    f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                                    f'<strong>{escape(fact["subject"])} · <code>{escape(fact["predicate"])}</code> → {escape(fact["value"])}</strong>'
                                    f'{status_pill(item["outcome"])}'
                                    f'</div>'
                                    f'<div style="font-size:0.86rem;color:#CBD5E1;margin-top:6px;">{escape(item["explanation"])}</div>'
                                    f'<div class="mm-mono" style="margin-top:6px;">Confidence: {fact["confidence"]:.2f} · Memory: {escape(str(item.get("memory_id")))} · Version: {escape(str(item.get("version_id")))}</div>'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )
                        except Exception as exc:
                            st.error(f"Ingestion failed: {exc}")


# ---------------------------------------------------------------------------
# Page 3: Memory Explorer
# ---------------------------------------------------------------------------
elif active_page == "Memory Explorer":
    st.markdown(
        page_header(
            "Memory Explorer",
            "Browse accepted current facts, contexts, groupings, and full version lineage.",
        ),
        unsafe_allow_html=True,
    )

    f1, f2 = st.columns([2, 2])
    with f1:
        subject_q = st.text_input("Search by subject", placeholder="e.g., Elena Vance, Project Helios")
    with f2:
        text_q = st.text_input("Filter predicate or value", placeholder="e.g., postgresql, depends_on")

    try:
        memories = api_get("/api/memories", params={"subject": subject_q.strip() or None, "limit": 300})
        if text_q.strip():
            needle = text_q.strip().lower()
            memories = [
                m
                for m in memories
                if needle in m["predicate"].lower()
                or needle in m["value"].lower()
                or needle in str(m.get("context", {})).lower()
            ]

        if not memories:
            st.info("No matching memories found.")
        else:
            st.dataframe(
                [
                    {
                        "subject": m["subject"],
                        "predicate": m["predicate"],
                        "value": m["value"],
                        "context": m["context"],
                        "version": f"v{m['version_number']}",
                        "confidence": round(m["confidence"], 2),
                        "evidence": m["evidence_count"],
                        "groups": ", ".join(m.get("groups", [])),
                        "From": _format_date(m.get("valid_from"), "Unknown"),
                        "To": _format_date(m.get("valid_to"), "Present"),
                        "recorded_at": _format_date(m.get("recorded_at")),
                        "memory_id": m["memory_id"],
                    }
                    for m in memories
                ],
                use_container_width=True,
            )

            st.subheader("Inspect Memory Detail")
            options = {
                f"{m['subject']} · {m['predicate']} = {m['value']} ({m['memory_id'][:8]})": m["memory_id"]
                for m in memories
            }
            selected = st.selectbox("Select memory", list(options.keys()))
            target_id = options[selected]

            d_left, d_right = st.columns(2)
            with d_left:
                history = api_get(f"/api/memories/{target_id}/history")
                st.markdown("**Version History**")
                for ver in history:
                    pill = "mm-pill-green" if ver["status"] == "current" else "mm-pill-amber"
                    st.markdown(
                        f'<div class="mm-card">'
                        f'<div style="display:flex;justify-content:space-between;">'
                        f'<strong>v{ver["version_number"]}: {escape(ver["value"])}</strong>'
                        f'<span class="mm-pill {pill}">{escape(ver["status"])}</span>'
                        f'</div>'
                        f'<div style="font-size:0.83rem;color:#9CA3AF;margin-top:4px;">{escape(ver["decision_reason"])}</div>'
                        f'<div class="mm-mono" style="margin-top:4px;">From: {escape(_format_date(ver.get("valid_from"), "Unknown"))} → To: {escape(_format_date(ver.get("valid_to"), "Present"))} · Evidence: {ver["evidence_count"]}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
            with d_right:
                subgraph = api_get(f"/api/memories/{target_id}/graph", params={"max_hops": 1, "include_historical": True})
                st.markdown("**Provenance & Connected Memories**")
                if subgraph.get("provenance"):
                    for prov in subgraph["provenance"]:
                        st.markdown(
                            f'<div class="mm-card">'
                            f'<strong>{escape(prov["source_label"])}</strong> <span class="mm-pill mm-pill-cyan">{escape(prov["source_type"])}</span>'
                            f'<div style="font-size:0.82rem;color:#9CA3AF;margin-top:4px;">{escape(prov.get("excerpt") or "")}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                else:
                    st.caption("No provenance links recorded.")

                if subgraph.get("connected_memories"):
                    for cm in subgraph["connected_memories"][:6]:
                        st.markdown(
                            f'<div class="mm-card">'
                            f'<strong>{escape(cm["subject"])} · {escape(cm["predicate"])} → {escape(cm["value"])}</strong>'
                            f'<div class="mm-mono">v{cm["version_number"]} ({escape(cm["status"])})</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                else:
                    st.caption("No connected memories discovered.")
    except Exception as exc:
        st.error(f"Failed to load memories: {exc}")


# ---------------------------------------------------------------------------
# Page 4: Knowledge Graph
# ---------------------------------------------------------------------------
elif active_page == "Knowledge Graph":
    st.markdown(
        page_header(
            "Knowledge Graph",
            "Interactive NetworkX MultiDiGraph derived from PostgreSQL memories, entities, versions, groups, and sources.",
        ),
        unsafe_allow_html=True,
    )

    gc1, gc2, gc3 = st.columns([2, 2, 1])
    with gc1:
        graph_include_hist = st.checkbox("Include historical (superseded) versions", value=True, key="graph_include_hist")
    with gc2:
        st.caption(f"Graph revision #{st.session_state['graph_revision']} · Auto-updates after ingestion")
    with gc3:
        force_refresh = st.button("Refresh Graph", key="graph_force_refresh", use_container_width=True)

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
            "No memories to visualize yet. Ingest natural-language statements in Ask Memory "
            "and the knowledge graph will appear here automatically."
        )
    else:
        payload = graph_state["data"]
        stats = payload.get("stats", {})
        nc = stats.get("node_counts_by_type", {})
        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(kpi_card("Nodes", stats.get("node_count", 0)), unsafe_allow_html=True)
        m2.markdown(kpi_card("Edges", stats.get("edge_count", 0)), unsafe_allow_html=True)
        m3.markdown(kpi_card("Entities", nc.get("entity", 0)), unsafe_allow_html=True)
        m4.markdown(kpi_card("Memories", nc.get("memory", 0)), unsafe_allow_html=True)

        if payload.get("integrity_warnings"):
            for warn in payload["integrity_warnings"]:
                st.warning(warn)

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        mapped = map_graph_for_renderer(payload)
        components.html(render_graph_html(mapped, height=620), height=635, scrolling=False)


# ---------------------------------------------------------------------------
# Page 5: Timeline
# ---------------------------------------------------------------------------
elif active_page == "Timeline":
    st.markdown(
        page_header(
            "Memory Timeline",
            "Chronological evolution of memory creations, updates, superseded versions, and conflict decisions.",
        ),
        unsafe_allow_html=True,
    )

    try:
        memories = api_get("/api/memories", params={"limit": 300})
        observations = api_get("/api/observations", params={"limit": 300})
        t_filter = st.text_input("Filter timeline by subject or predicate", placeholder="e.g., alex, programming_language")

        versioned_mems = [m for m in memories if m["version_number"] >= 1]
        if t_filter.strip():
            needle = t_filter.strip().lower()
            versioned_mems = [
                m
                for m in versioned_mems
                if needle in m["subject"].lower()
                or needle in m["predicate"].lower()
                or needle in m["value"].lower()
            ]
            observations = [
                o
                for o in observations
                if needle in o["subject_norm"].lower()
                or needle in o["predicate_norm"].lower()
                or needle in o["value_norm"].lower()
            ]

        if versioned_mems:
            st.subheader("Version Evolution (Valid From → Valid To)")
            multi = [m for m in versioned_mems if m["version_number"] >= 2] or versioned_mems[:5]
            sel_opts = {
                f"{m['subject']} · {m['predicate']} ({m['context'] or '{}'}) — current: {m['value']} (v{m['version_number']})": m["memory_id"]
                for m in multi
            }
            sel_lbl = st.selectbox("Select logical memory timeline", list(sel_opts.keys()), key="tl_mem_sel")
            hist = api_get(f"/api/memories/{sel_opts[sel_lbl]}/history")
            st.dataframe(
                [
                    {
                        "Version": f"v{v['version_number']}",
                        "Value": v["value"],
                        "Status": v["status"],
                        "From": _format_date(v.get("valid_from"), "Unknown"),
                        "To": _format_date(v.get("valid_to"), "Present"),
                        "Evidence": v["evidence_count"],
                        "Reason": v["decision_reason"],
                    }
                    for v in reversed(hist)
                ],
                use_container_width=True,
            )

        st.subheader("Observation Event Log")
        if not observations:
            st.info("No timeline events match the current filter.")
        else:
            for obs in observations:
                vf = _format_date(obs.get("valid_from"), "Unknown")
                vt = _format_date(obs.get("valid_to"), "Present")
                st.markdown(
                    f'<div class="mm-card">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">'
                    f'<strong>{escape(obs["subject_norm"])} · <code>{escape(obs["predicate_norm"])}</code> → {escape(obs["value_norm"])}</strong>'
                    f'{status_pill(obs["outcome"])}'
                    f'</div>'
                    f'<div style="font-size:0.85rem;color:#CBD5E1;margin-top:5px;">{escape(obs["explanation"])}</div>'
                    f'<div class="mm-mono" style="margin-top:5px;">'
                    f'Observed: {escape(_format_date(obs.get("observed_at")))} · From: {escape(vf)} → To: {escape(vt)}'
                    f'</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
    except Exception as exc:
        st.error(f"Failed to load timeline: {exc}")


# ---------------------------------------------------------------------------
# Page 6: Conflict Resolution
# ---------------------------------------------------------------------------
elif active_page == "Conflict Resolution":
    st.markdown(
        page_header(
            "Conflict Resolution",
            "Inspect contradictory or uncertain observations and resolve them against established knowledge.",
        ),
        unsafe_allow_html=True,
    )

    filter_choice = st.selectbox(
        "Filter",
        [
            "Pending Review",
            "All",
            "conflict_pending_review",
            "uncertain_pending_review",
            "duplicate",
            "updated",
            "resolved_accepted",
            "rejected",
        ],
    )

    try:
        param_outcome = None if filter_choice in ("Pending Review", "All") else filter_choice
        obs_list = api_get("/api/observations", params={"outcome": param_outcome, "limit": 200})
        if filter_choice == "Pending Review":
            obs_list = [
                o
                for o in obs_list
                if o["outcome"] in ("conflict_pending_review", "uncertain_pending_review")
            ]

        if not obs_list:
            st.info("No observations match the selected filter.")
        else:
            for obs in obs_list:
                details = obs.get("comparison_details") or {}
                existing_val = details.get("existing_value")
                is_pending = obs["outcome"] in ("conflict_pending_review", "uncertain_pending_review")

                st.markdown(
                    f'<div class="mm-card">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">'
                    f'<strong>{escape(obs["subject_norm"])} · <code>{escape(obs["predicate_norm"])}</code></strong>'
                    f'{status_pill(obs["outcome"])}'
                    f'</div>'
                    f'<div style="font-size:0.86rem;color:#F3F4F6;margin-top:6px;">Incoming: <strong>{escape(obs["raw_statement"])}</strong></div>'
                    f'{"<div style=\'font-size:0.84rem;color:#9CA3AF;margin-top:3px;\'>Established current value: <code>" + escape(str(existing_val)) + "</code></div>" if existing_val else ""}'
                    f'<div style="font-size:0.84rem;color:#CBD5E1;margin-top:4px;">{escape(obs["explanation"])}</div>'
                    f'<div class="mm-mono" style="margin-top:6px;">Confidence: {obs["extraction_confidence"]:.2f} · Observed: {escape(str(obs["observed_at"]))}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                if is_pending:
                    note = st.text_input("Resolution note", key=f"note_{obs['id']}", placeholder="Optional audit note")
                    b1, b2, b3 = st.columns(3)
                    with b1:
                        if obs.get("target_memory_id") and st.button("Accept as Update", key=f"upd_{obs['id']}", use_container_width=True):
                            api_post(f"/api/observations/{obs['id']}/resolve", {"action": "accept_as_update", "review_note": note})
                            st.session_state["graph_revision"] += 1
                            st.rerun()
                    with b2:
                        if st.button("Accept as New Memory", key=f"new_{obs['id']}", use_container_width=True):
                            api_post(f"/api/observations/{obs['id']}/resolve", {"action": "accept_as_new", "review_note": note})
                            st.session_state["graph_revision"] += 1
                            st.rerun()
                    with b3:
                        if st.button("Reject", key=f"rej_{obs['id']}", use_container_width=True):
                            api_post(f"/api/observations/{obs['id']}/resolve", {"action": "reject", "review_note": note})
                            st.session_state["graph_revision"] += 1
                            st.rerun()
                elif obs.get("reviewed_at"):
                    st.caption(f"Reviewed at {obs['reviewed_at']}: {obs.get('review_note') or ''}")
    except Exception as exc:
        st.error(f"Failed to load conflicts: {exc}")


# ---------------------------------------------------------------------------
# Page 7: Settings
# ---------------------------------------------------------------------------
elif active_page == "Settings":
    st.markdown(
        page_header(
            "Settings & Diagnostics",
            "Backend connectivity, session diagnostics, and supported API capabilities.",
        ),
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="mm-card">'
        f'<div><strong>Backend Endpoint:</strong> <code>{escape(get_api_base_url())}</code></div>'
        f'<div style="margin-top:6px;"><strong>API Health:</strong> {"Online" if api_online else "Offline"}</div>'
        f'<div style="margin-top:6px;"><strong>Session Graph Revision:</strong> <code>#{st.session_state["graph_revision"]}</code></div>'
        f'<div style="margin-top:6px;font-size:0.84rem;color:#9CA3AF;">Database credentials and Groq API keys are managed strictly on the FastAPI backend via <code>.env</code> and are never exposed to the frontend.</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if st.button("Clear Session Chat History"):
        st.session_state["chat_history"] = []
        st.success("Session chat history cleared.")
