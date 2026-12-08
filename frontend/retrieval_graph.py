"""Real-time retrieval subgraph builder and interactive HTML5 Canvas renderer."""

import json
from typing import Any

STATE_STYLES: dict[str, dict[str, str]] = {
    "pending": {"color": "#475569", "label": "Pending"},
    "searching": {"color": "#06B6D4", "label": "Searching"},
    "retrieved": {"color": "#6366F1", "label": "Retrieved (Semantic)"},
    "traversed": {"color": "#0EA5E9", "label": "Traversed (Graph)"},
    "evidence": {"color": "#10B981", "label": "Evidence"},
    "rejected": {"color": "#64748B", "label": "Excluded"},
    "conflicting": {"color": "#EF4444", "label": "Conflicting"},
}


def build_retrieval_subgraph(query: str, events: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a JSON-serializable retrieval subgraph from real RetrievalEvent records."""
    nodes: dict[str, dict[str, Any]] = {
        "query:root": {
            "id": "query:root",
            "node_type": "query",
            "label": query if len(query) <= 34 else query[:32] + "...",
            "state": "pending",
            "layer": 0,
            "metadata": {"query": query},
        }
    }
    edges: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str, str]] = set()
    memory_id_to_node: dict[str, str] = {}
    stage_label = "Pending"

    def add_edge(src: str, tgt: str, relation: str, label: str, style: str = "solid") -> None:
        key = (src, tgt, relation)
        if key in seen_edges or src not in nodes or tgt not in nodes:
            return
        seen_edges.add(key)
        edges.append(
            {
                "id": f"{src}->{tgt}:{relation}",
                "source": src,
                "target": tgt,
                "relation": relation,
                "label": label,
                "style": style,
            }
        )

    for evt in events:
        etype = evt.get("event", "")
        data = evt.get("data") or {}

        if etype in ("retrieval_started", "semantic_search_started"):
            nodes["query:root"]["state"] = "searching"
            stage_label = "Searching pgvector semantic index..."

        elif etype == "memory_retrieved":
            vid = str(data.get("version_id") or data.get("memory_id"))
            mid = str(data.get("memory_id") or vid)
            nid = f"mem:{vid}"
            item = data.get("item") or {}
            memory_id_to_node.setdefault(mid, nid)
            nodes[nid] = {
                "id": nid,
                "node_type": "memory",
                "label": str(data.get("content") or nid),
                "state": "retrieved",
                "layer": 1,
                "metadata": {
                    "memory_id": mid,
                    "version_id": vid,
                    "retrieval_method": "semantic",
                    "score": data.get("score"),
                    "status": item.get("status"),
                    "version_number": item.get("version_number"),
                    "valid_from": item.get("valid_from"),
                    "valid_to": item.get("valid_to"),
                    "recorded_at": item.get("recorded_at"),
                    "confidence": item.get("confidence"),
                    "decision_reason": item.get("decision_reason"),
                },
            }
            score = data.get("score")
            edge_lbl = f"semantic ({score:.2f})" if isinstance(score, (int, float)) else "semantic"
            add_edge("query:root", nid, "SEMANTIC_MATCH", edge_lbl, "solid")

        elif etype == "semantic_search_completed":
            stage_label = f"Semantic search complete ({data.get('count', 0)} match(es))"

        elif etype == "graph_traversal_started":
            stage_label = "Traversing NetworkX relationships..."
            for sid in data.get("seed_memory_ids") or []:
                s_node = memory_id_to_node.get(str(sid))
                if s_node and s_node in nodes:
                    nodes[s_node]["state"] = "searching"

        elif etype == "relationship_discovered":
            vid = str(data.get("version_id") or data.get("memory_id"))
            mid = str(data.get("memory_id") or vid)
            nid = f"mem:{vid}"
            item = data.get("item") or {}
            memory_id_to_node.setdefault(mid, nid)
            nodes[nid] = {
                "id": nid,
                "node_type": "memory",
                "label": str(data.get("content") or nid),
                "state": "traversed",
                "layer": 2,
                "metadata": {
                    "memory_id": mid,
                    "version_id": vid,
                    "retrieval_method": "graph",
                    "score": data.get("score"),
                    "status": item.get("status"),
                    "version_number": item.get("version_number"),
                    "valid_from": item.get("valid_from"),
                    "valid_to": item.get("valid_to"),
                    "recorded_at": item.get("recorded_at"),
                    "decision_reason": item.get("decision_reason"),
                    "path": data.get("description"),
                },
            }
            node_path = data.get("node_path") or []
            relations = data.get("relations") or []
            seed_mem_node = None
            if node_path and str(node_path[0]).startswith("memory:"):
                seed_mid = str(node_path[0]).split(":", 1)[1]
                seed_mem_node = memory_id_to_node.get(seed_mid)

            prev_node = seed_mem_node or "query:root"
            # Add intermediate entity nodes for clarity
            for idx, pnode in enumerate(node_path[1:-1], start=0):
                pstr = str(pnode)
                if pstr.startswith("entity:") or pstr.startswith("group:"):
                    if pstr not in nodes:
                        nodes[pstr] = {
                            "id": pstr,
                            "node_type": pstr.split(":", 1)[0],
                            "label": pstr.split(":", 1)[1],
                            "state": "traversed",
                            "layer": 1.5,
                            "metadata": {"graph_node": pstr},
                        }
                    rel = relations[idx] if idx < len(relations) else "LINK"
                    add_edge(prev_node, pstr, "GRAPH_HOP", rel, "dashed")
                    prev_node = pstr
            last_rel = relations[-1] if relations else "GRAPH_TRAVERSAL"
            add_edge(prev_node, nid, "GRAPH_TRAVERSAL", last_rel, "dashed")

        elif etype == "conflict_detected":
            for cmid in data.get("memory_ids") or []:
                cnode = memory_id_to_node.get(str(cmid))
                if cnode and cnode in nodes:
                    nodes[cnode]["state"] = "conflicting"
                    nodes[cnode]["metadata"]["conflict_reason"] = data.get("reason")

        elif etype == "evidence_selected":
            vid = str(data.get("version_id") or data.get("memory_id"))
            nid = f"mem:{vid}"
            if nid in nodes:
                if nodes[nid]["state"] != "conflicting":
                    nodes[nid]["state"] = "evidence"
                provs = data.get("provenance") or []
                nodes[nid]["metadata"]["provenance"] = provs
                for p in provs:
                    s_label = str(p.get("source_label") or p.get("source_id") or "source")
                    s_node = f"src:{p.get('source_id', s_label)}"
                    if s_node not in nodes:
                        nodes[s_node] = {
                            "id": s_node,
                            "node_type": "source",
                            "label": s_label,
                            "state": "evidence",
                            "layer": 2.5,
                            "metadata": p,
                        }
                    add_edge(s_node, nid, "SUPPORTS", "supports", "dotted")

        elif etype == "answer_generation_started":
            stage_label = "Synthesizing grounded answer..."
            nodes["query:root"]["state"] = "retrieved"
            nodes["answer:final"] = {
                "id": "answer:final",
                "node_type": "answer",
                "label": "Final Answer",
                "state": "searching",
                "layer": 3,
                "metadata": {"evidence_count": data.get("evidence_count", 0)},
            }

        elif etype == "answer_completed":
            stage_label = "Completed"
            nodes["query:root"]["state"] = "retrieved"
            if "answer:final" not in nodes:
                nodes["answer:final"] = {
                    "id": "answer:final",
                    "node_type": "answer",
                    "label": "Final Answer",
                    "state": "evidence",
                    "layer": 3,
                    "metadata": {},
                }
            nodes["answer:final"]["state"] = "evidence"
            nodes["answer:final"]["metadata"]["synthesized_answer"] = data.get("synthesized_answer")
            for nid, ndata in list(nodes.items()):
                if ndata["node_type"] == "memory" and ndata["state"] in ("evidence", "conflicting", "retrieved", "traversed"):
                    add_edge(nid, "answer:final", "EVIDENCE_FOR", "supports answer", "evidence")

        elif etype == "retrieval_error":
            stage_label = f"Error: {data.get('error', 'unknown')}"
            nodes["query:root"]["state"] = "conflicting"

    return {
        "nodes": list(nodes.values()),
        "edges": edges,
        "stage_label": stage_label,
        "memory_node_map": memory_id_to_node,
    }


def render_retrieval_graph_html(
    subgraph: dict[str, Any],
    highlight_node_id: str | None = None,
    height: int = 440,
) -> str:
    """Render an interactive, animated HTML5 Canvas retrieval subgraph."""
    payload_json = json.dumps(
        {
            "nodes": subgraph.get("nodes", []),
            "edges": subgraph.get("edges", []),
            "highlightId": highlight_node_id,
        }
    )
    legend_html = "".join(
        f'<span class="chip"><span class="dot" style="background:{s["color"]}"></span>{s["label"]}</span>'
        for s in STATE_STYLES.values()
    )
    state_colors_json = json.dumps({k: v["color"] for k, v in STATE_STYLES.items()})

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  body {{ margin: 0; padding: 0; background: #0B0D11; color: #F3F4F6; overflow: hidden; }}
  #wrap {{ position: relative; width: 100%; height: {height}px; border: 1px solid #242936; border-radius: 8px; overflow: hidden; background: #0B0D11; }}
  canvas {{ display: block; width: 100%; height: 100%; cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
  #bar {{
    position: absolute; top: 8px; left: 8px; z-index: 10;
    display: flex; gap: 6px; align-items: center; flex-wrap: wrap;
    background: rgba(18, 21, 28, 0.92); padding: 5px 9px; border-radius: 6px; border: 1px solid #242936;
  }}
  button {{
    background: #181C25; color: #F3F4F6; border: 1px solid #2D3548;
    border-radius: 5px; padding: 3px 9px; font-size: 11px; cursor: pointer;
  }}
  button:hover {{ background: #242936; border-color: #6366F1; }}
  #legend {{
    position: absolute; bottom: 8px; left: 8px; z-index: 10;
    display: flex; gap: 9px; flex-wrap: wrap; font-size: 11px;
    background: rgba(18, 21, 28, 0.92); padding: 5px 9px; border-radius: 6px; border: 1px solid #242936;
  }}
  .chip {{ display: inline-flex; align-items: center; gap: 4px; }}
  .dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
  #insp {{
    position: absolute; top: 8px; right: 8px; width: 280px; max-height: calc(100% - 16px);
    overflow-y: auto; z-index: 10; display: none;
    background: rgba(18, 21, 28, 0.96); border: 1px solid #2D3548; border-radius: 8px; padding: 10px;
    font-size: 12px;
  }}
  #insp h4 {{ margin: 0 0 4px 0; font-size: 13px; color: #F3F4F6; }}
  #insp pre {{ margin: 6px 0 0 0; white-space: pre-wrap; word-break: break-word; color: #CBD5E1; font-size: 11px; }}
</style>
</head>
<body>
<div id="wrap">
  <div id="bar">
    <button id="zIn">+ Zoom</button>
    <button id="zOut">- Zoom</button>
    <button id="fit">Fit to View</button>
    <span style="font-size:11px;color:#9CA3AF;">Drag to pan · Scroll to zoom · Click node to inspect</span>
  </div>
  <div id="legend">{legend_html}</div>
  <div id="insp">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <h4 id="iTitle">Node</h4>
      <button id="iClose" style="padding:1px 6px;">×</button>
    </div>
    <div id="iSub" style="color:#9CA3AF;font-size:11px;"></div>
    <pre id="iMeta"></pre>
  </div>
  <canvas id="c"></canvas>
</div>
<script>
const DATA = {payload_json};
const COLORS = {state_colors_json};
const canvas = document.getElementById("c");
const ctx = canvas.getContext("2d");
const wrap = document.getElementById("wrap");

let W = wrap.clientWidth || 800, H = wrap.clientHeight || {height};
function resize() {{
  const dpr = window.devicePixelRatio || 1;
  W = wrap.clientWidth || 800; H = wrap.clientHeight || {height};
  canvas.width = W * dpr; canvas.height = H * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}}
resize();
window.addEventListener("resize", () => {{ resize(); draw(0); }});

// Group nodes by layer for crisp left-to-right retrieval flow
const byLayer = new Map();
for (const n of DATA.nodes) {{
  const l = n.layer ?? 1;
  if (!byLayer.has(l)) byLayer.set(l, []);
  byLayer.get(l).push(n);
}}
const layers = Array.from(byLayer.keys()).sort((a, b) => a - b);
const nodes = [];
const layerGap = 210;
const startX = -((layers.length - 1) * layerGap) / 2;

layers.forEach((l, li) => {{
  const group = byLayer.get(l);
  const vGap = 76;
  const startY = -((group.length - 1) * vGap) / 2;
  group.forEach((n, idx) => {{
    nodes.push({{
      ...n,
      x: startX + li * layerGap,
      y: startY + idx * vGap,
      r: n.node_type === "query" || n.node_type === "answer" ? 18 : (n.node_type === "memory" ? 14 : 11),
      color: COLORS[n.state] || "#6366F1",
    }});
  }});
}});

const nodeMap = new Map(nodes.map(n => [n.id, n]));
const edges = DATA.edges.filter(e => nodeMap.has(e.source) && nodeMap.has(e.target));

let scale = 1.0, panX = W / 2, panY = H / 2;
let selectedId = DATA.highlightId || null;

function showInspector(n) {{
  const insp = document.getElementById("insp");
  document.getElementById("iTitle").textContent = n.label;
  document.getElementById("iSub").textContent = `Type: ${{n.node_type}} · State: ${{n.state}}`;
  document.getElementById("iMeta").textContent = JSON.stringify(n.metadata || {{}}, null, 2);
  insp.style.display = "block";
}}
if (selectedId && nodeMap.has(selectedId)) {{
  showInspector(nodeMap.get(selectedId));
}}

function fitView() {{
  if (!nodes.length) return;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const n of nodes) {{
    minX = Math.min(minX, n.x - 60); maxX = Math.max(maxX, n.x + 60);
    minY = Math.min(minY, n.y - 45); maxY = Math.max(maxY, n.y + 45);
  }}
  scale = Math.min((W * 0.85) / Math.max(120, maxX - minX), (H * 0.82) / Math.max(120, maxY - minY), 1.45);
  panX = W / 2 - ((minX + maxX) / 2) * scale;
  panY = H / 2 - ((minY + maxY) / 2) * scale;
}}
fitView();

let hasAnimated = nodes.some(n => n.state === "searching" || n.state === "conflicting" || n.id === selectedId);

function draw(ts) {{
  ctx.clearRect(0, 0, W, H);
  ctx.save();
  ctx.translate(panX, panY);
  ctx.scale(scale, scale);

  const pulse = 0.5 + 0.5 * Math.sin((ts || 0) * 0.006);

  for (const e of edges) {{
    const a = nodeMap.get(e.source), b = nodeMap.get(e.target);
    const dx = b.x - a.x, dy = b.y - a.y;
    const dist = Math.sqrt(dx * dx + dy * dy) || 1;
    const ux = dx / dist, uy = dy / dist;
    const sx = a.x + ux * a.r, sy = a.y + uy * a.r;
    const tx = b.x - ux * (b.r + 5), ty = b.y - uy * (b.r + 5);

    ctx.save();
    if (e.style === "dashed") ctx.setLineDash([5, 4]);
    else if (e.style === "dotted") ctx.setLineDash([2, 3]);
    ctx.strokeStyle = e.style === "evidence" ? "#10B981" : (e.style === "dashed" ? "#0EA5E9" : "#475569");
    ctx.lineWidth = e.style === "evidence" ? 2.2 : 1.4;
    ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(tx, ty); ctx.stroke();
    ctx.restore();

    const ang = Math.atan2(ty - sy, tx - sx);
    ctx.fillStyle = e.style === "evidence" ? "#10B981" : (e.style === "dashed" ? "#0EA5E9" : "#64748B");
    ctx.beginPath();
    ctx.moveTo(tx, ty);
    ctx.lineTo(tx - 6 * Math.cos(ang - 0.35), ty - 6 * Math.sin(ang - 0.35));
    ctx.lineTo(tx - 6 * Math.cos(ang + 0.35), ty - 6 * Math.sin(ang + 0.35));
    ctx.closePath(); ctx.fill();

    if (scale >= 0.6) {{
      ctx.fillStyle = "#9CA3AF";
      ctx.font = "10px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(e.label, (sx + tx) / 2, (sy + ty) / 2 - 4);
    }}
  }}

  for (const n of nodes) {{
    const isSel = n.id === selectedId;
    if (n.state === "searching" || n.state === "conflicting" || isSel) {{
      ctx.save();
      ctx.strokeStyle = isSel ? "#FACC15" : n.color;
      ctx.globalAlpha = isSel ? 0.85 : (0.25 + 0.45 * pulse);
      ctx.lineWidth = isSel ? 4 : 3;
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r + (isSel ? 5 : 4 + 3 * pulse), 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }}

    ctx.fillStyle = n.color;
    ctx.strokeStyle = isSel ? "#FACC15" : "#0B0D11";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

    ctx.fillStyle = "#F3F4F6";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "center";
    const lbl = n.label.length > 28 ? n.label.slice(0, 26) + "…" : n.label;
    ctx.fillText(lbl, n.x, n.y + n.r + 13);
  }}
  ctx.restore();
}}

if (hasAnimated) {{
  function loop(ts) {{ draw(ts); requestAnimationFrame(loop); }}
  requestAnimationFrame(loop);
}} else {{
  draw(0);
}}

let drag = false, moved = false, lx = 0, ly = 0;
canvas.addEventListener("mousedown", e => {{ drag = true; moved = false; lx = e.clientX; ly = e.clientY; }});
window.addEventListener("mousemove", e => {{
  if (!drag) return;
  const dx = e.clientX - lx, dy = e.clientY - ly;
  if (Math.abs(dx) > 2 || Math.abs(dy) > 2) moved = true;
  panX += dx; panY += dy; lx = e.clientX; ly = e.clientY;
  if (!hasAnimated) draw(0);
}});
window.addEventListener("mouseup", e => {{
  if (!drag) return; drag = false;
  if (!moved) {{
    const rect = canvas.getBoundingClientRect();
    const wx = (e.clientX - rect.left - panX) / scale;
    const wy = (e.clientY - rect.top - panY) / scale;
    const hit = nodes.find(n => ((n.x - wx) ** 2 + (n.y - wy) ** 2) <= (n.r + 5) ** 2);
    if (hit) {{ selectedId = hit.id; showInspector(hit); }}
    else {{ selectedId = null; document.getElementById("insp").style.display = "none"; }}
    if (!hasAnimated) draw(0);
  }}
}});
canvas.addEventListener("wheel", e => {{
  e.preventDefault();
  const f = e.deltaY < 0 ? 1.12 : 0.89;
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  panX = mx - (mx - panX) * f; panY = my - (my - panY) * f;
  scale = Math.max(0.25, Math.min(3.5, scale * f));
  if (!hasAnimated) draw(0);
}}, {{ passive: false }});
document.getElementById("zIn").onclick = () => {{ scale = Math.min(3.5, scale * 1.2); if (!hasAnimated) draw(0); }};
document.getElementById("zOut").onclick = () => {{ scale = Math.max(0.25, scale * 0.83); if (!hasAnimated) draw(0); }};
document.getElementById("fit").onclick = () => {{ fitView(); if (!hasAnimated) draw(0); }};
document.getElementById("iClose").onclick = () => {{ selectedId = null; document.getElementById("insp").style.display = "none"; if (!hasAnimated) draw(0); }};
</script>
</body>
</html>
"""
