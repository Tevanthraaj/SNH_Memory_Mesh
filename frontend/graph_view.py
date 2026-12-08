"""Frontend graph data mapping and self-contained interactive HTML5 Canvas renderer."""

import json
from typing import Any, Callable

NODE_STYLES: dict[str, dict[str, str]] = {
    "entity": {"color": "#3B82F6", "shape": "circle", "label": "Entity"},
    "memory": {"color": "#8B5CF6", "shape": "roundrect", "label": "Memory"},
    "version": {"color": "#10B981", "shape": "diamond", "label": "Version"},
    "group": {"color": "#F59E0B", "shape": "hexagon", "label": "Group"},
    "source": {"color": "#EC4899", "shape": "square", "label": "Source"},
}

EDGE_COLORS: dict[str, str] = {
    "HAS_MEMORY": "#64748B",
    "HAS_VERSION": "#10B981",
    "RELATES_TO": "#3B82F6",
    "HAS_VALUE_ENTITY": "#06B6D4",
    "IN_GROUP": "#F59E0B",
    "SUPERSEDES": "#EF4444",
    "SUPERSEDED_BY": "#38BDF8",
    "SUPPORTS": "#EC4899",
}


def fetch_graph_state(
    api_get_fn: Callable[..., Any],
    include_historical: bool = False,
    as_of: str | None = None,
    refresh: bool = False,
) -> dict[str, Any]:
    """Fetch graph data from /api/graph and classify into empty, populated, or error state."""
    params: dict[str, Any] = {
        "include_historical": include_historical,
        "refresh": refresh,
    }
    if as_of:
        params["as_of"] = as_of

    try:
        payload = api_get_fn("/api/graph", params=params)
    except Exception as exc:
        return {"status": "error", "data": None, "error": str(exc)}

    nodes = payload.get("nodes") or []
    edges = payload.get("edges") or []
    if not nodes and not edges:
        return {"status": "empty", "data": payload, "error": None}
    return {"status": "populated", "data": payload, "error": None}


def map_graph_for_renderer(graph_payload: dict[str, Any]) -> dict[str, Any]:
    """Map FullGraphResponse JSON into validated nodes/edges for the HTML5 Canvas renderer."""
    raw_nodes = graph_payload.get("nodes") or []
    raw_edges = graph_payload.get("edges") or []

    mapped_nodes: list[dict[str, Any]] = []
    valid_node_ids: set[str] = set()
    for node in raw_nodes:
        nid = str(node["id"])
        ntype = str(node.get("node_type", "unknown"))
        meta = node.get("metadata") or {}
        style = NODE_STYLES.get(ntype, {"color": "#94A3B8", "shape": "circle", "label": ntype})
        color = style["color"]
        if ntype == "version" and meta.get("status") == "superseded":
            color = "#64748B"
        valid_node_ids.add(nid)
        mapped_nodes.append(
            {
                "id": nid,
                "node_type": ntype,
                "label": str(node.get("label") or nid),
                "color": color,
                "shape": style["shape"],
                "metadata": meta,
            }
        )

    mapped_edges: list[dict[str, Any]] = []
    for edge in raw_edges:
        src = str(edge["source"])
        tgt = str(edge["target"])
        if src not in valid_node_ids or tgt not in valid_node_ids:
            continue
        rel = str(edge.get("relation", "RELATED_TO"))
        mapped_edges.append(
            {
                "id": str(edge.get("id") or f"{src}->{tgt}:{rel}"),
                "source": src,
                "target": tgt,
                "relation": rel,
                "label": str(edge.get("label") or rel),
                "color": EDGE_COLORS.get(rel, "#94A3B8"),
                "metadata": edge.get("metadata") or {},
            }
        )

    return {
        "nodes": mapped_nodes,
        "edges": mapped_edges,
        "stats": graph_payload.get("stats") or {},
    }


def render_graph_html(mapped_graph: dict[str, Any], height: int = 620) -> str:
    """Build a self-contained interactive force-directed HTML5 Canvas graph component."""
    data_json = json.dumps(mapped_graph)
    legend_items = "".join(
        f'<span class="legend-chip"><span class="dot" style="background:{s["color"]}"></span>{s["label"]}</span>'
        for s in NODE_STYLES.values()
    )

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  body {{ margin: 0; padding: 0; background: #0B0D11; color: #F3F4F6; overflow: hidden; }}
  #wrapper {{ position: relative; width: 100%; height: {height}px; border: 1px solid #242936; border-radius: 8px; overflow: hidden; background: #0B0D11; }}
  canvas {{ display: block; width: 100%; height: 100%; cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
  #toolbar {{
    position: absolute; top: 10px; left: 10px; z-index: 10;
    display: flex; gap: 6px; align-items: center; flex-wrap: wrap;
    background: rgba(18, 21, 28, 0.92); padding: 6px 10px; border-radius: 6px; border: 1px solid #242936;
  }}
  button {{
    background: #181C25; color: #F3F4F6; border: 1px solid #2D3548;
    border-radius: 5px; padding: 4px 10px; font-size: 12px; cursor: pointer;
  }}
  button:hover {{ background: #242936; border-color: #6366F1; }}
  #legend {{
    position: absolute; bottom: 10px; left: 10px; z-index: 10;
    display: flex; gap: 10px; flex-wrap: wrap; font-size: 12px;
    background: rgba(18, 21, 28, 0.92); padding: 6px 10px; border-radius: 6px; border: 1px solid #242936;
  }}
  .legend-chip {{ display: inline-flex; align-items: center; gap: 5px; }}
  .dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
  #inspector {{
    position: absolute; top: 10px; right: 10px; width: 290px; max-height: calc(100% - 20px);
    overflow-y: auto; z-index: 10; display: none;
    background: rgba(18, 21, 28, 0.96); border: 1px solid #2D3548; border-radius: 8px; padding: 12px;
    font-size: 12px;
  }}
  #inspector h4 {{ margin: 0 0 6px 0; font-size: 13px; color: #F3F4F6; }}
  #inspector pre {{ margin: 6px 0 0 0; white-space: pre-wrap; word-break: break-word; color: #CBD5E1; font-size: 11px; }}
</style>
</head>
<body>
<div id="wrapper">
  <div id="toolbar">
    <button id="zoomIn" title="Zoom In">+ Zoom</button>
    <button id="zoomOut" title="Zoom Out">- Zoom</button>
    <button id="fitBtn" title="Fit Graph to Viewport">Fit to View</button>
    <span style="font-size:11px;color:#94a3b8;">Drag to pan · Scroll to zoom · Click node for details</span>
  </div>
  <div id="legend">{legend_items}</div>
  <div id="inspector">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <h4 id="inspTitle">Node</h4>
      <button id="closeInsp" style="padding:2px 6px;">×</button>
    </div>
    <div id="inspType" style="color:#94a3b8;margin-bottom:4px;"></div>
    <pre id="inspMeta"></pre>
  </div>
  <canvas id="graphCanvas"></canvas>
</div>
<script>
const GRAPH = {data_json};
const canvas = document.getElementById("graphCanvas");
const ctx = canvas.getContext("2d");
const wrapper = document.getElementById("wrapper");

let width = wrapper.clientWidth || 800;
let height = wrapper.clientHeight || {height};

function resizeCanvas() {{
  const dpr = window.devicePixelRatio || 1;
  width = wrapper.clientWidth || 800;
  height = wrapper.clientHeight || {height};
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}}
resizeCanvas();
window.addEventListener("resize", () => {{ resizeCanvas(); draw(); }});

const nodes = GRAPH.nodes.map((n, i) => {{
  const angle = (2 * Math.PI * i) / Math.max(1, GRAPH.nodes.length);
  const radius = Math.min(width, height) * 0.32;
  return {{
    ...n,
    x: Math.cos(angle) * radius,
    y: Math.sin(angle) * radius,
    vx: 0,
    vy: 0,
    r: (n.node_type === "version" && n.metadata?.status === "current") ? 17 : (n.node_type === "entity" ? 18 : (n.node_type === "memory" ? 15 : 13)),
  }};
}});

const nodeById = new Map(nodes.map(n => [n.id, n]));
const edges = GRAPH.edges.filter(e => nodeById.has(e.source) && nodeById.has(e.target));

// Run deterministic force-directed layout steps so nodes separate cleanly
function runLayout(iterations) {{
  const repulsion = 3200;
  const springLen = 125;
  const springK = 0.04;
  for (let step = 0; step < iterations; step++) {{
    for (let i = 0; i < nodes.length; i++) {{
      for (let j = i + 1; j < nodes.length; j++) {{
        const a = nodes[i], b = nodes[j];
        let dx = b.x - a.x, dy = b.y - a.y;
        let dist2 = dx * dx + dy * dy + 0.01;
        let dist = Math.sqrt(dist2);
        let force = repulsion / dist2;
        let fx = (dx / dist) * force, fy = (dy / dist) * force;
        a.vx -= fx; a.vy -= fy;
        b.vx += fx; b.vy += fy;
      }}
    }}
    for (const e of edges) {{
      const a = nodeById.get(e.source), b = nodeById.get(e.target);
      let dx = b.x - a.x, dy = b.y - a.y;
      let dist = Math.sqrt(dx * dx + dy * dy) || 1;
      let force = (dist - springLen) * springK;
      let fx = (dx / dist) * force, fy = (dy / dist) * force;
      a.vx += fx; a.vy += fy;
      b.vx -= fx; b.vy -= fy;
    }}
    for (const n of nodes) {{
      n.vx = (n.vx - n.x * 0.005) * 0.82;
      n.vy = (n.vy - n.y * 0.005) * 0.82;
      n.x += n.vx;
      n.y += n.vy;
    }}
  }}
}}
runLayout(160);

let scale = 1.0, panX = width / 2, panY = height / 2;
let selectedId = null;

function fitToView() {{
  if (nodes.length === 0) return;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const n of nodes) {{
    minX = Math.min(minX, n.x - 40);
    maxX = Math.max(maxX, n.x + 40);
    minY = Math.min(minY, n.y - 40);
    maxY = Math.max(maxY, n.y + 40);
  }}
  const gw = Math.max(100, maxX - minX);
  const gh = Math.max(100, maxY - minY);
  scale = Math.min((width * 0.82) / gw, (height * 0.82) / gh, 1.8);
  panX = width / 2 - ((minX + maxX) / 2) * scale;
  panY = height / 2 - ((minY + maxY) / 2) * scale;
  draw();
}}

function draw() {{
  ctx.clearRect(0, 0, width, height);
  ctx.save();
  ctx.translate(panX, panY);
  ctx.scale(scale, scale);

  // Edges
  for (const e of edges) {{
    const a = nodeById.get(e.source), b = nodeById.get(e.target);
    const dx = b.x - a.x, dy = b.y - a.y;
    const dist = Math.sqrt(dx * dx + dy * dy) || 1;
    const ux = dx / dist, uy = dy / dist;
    const sx = a.x + ux * a.r, sy = a.y + uy * a.r;
    const tx = b.x - ux * (b.r + 5), ty = b.y - uy * (b.r + 5);

    ctx.strokeStyle = e.color;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(tx, ty);
    ctx.stroke();

    // Arrowhead
    const angle = Math.atan2(ty - sy, tx - sx);
    ctx.fillStyle = e.color;
    ctx.beginPath();
    ctx.moveTo(tx, ty);
    ctx.lineTo(tx - 7 * Math.cos(angle - 0.35), ty - 7 * Math.sin(angle - 0.35));
    ctx.lineTo(tx - 7 * Math.cos(angle + 0.35), ty - 7 * Math.sin(angle + 0.35));
    ctx.closePath();
    ctx.fill();

    if (scale >= 0.55) {{
      ctx.fillStyle = "#94a3b8";
      ctx.font = "10px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(e.label, (sx + tx) / 2, (sy + ty) / 2 - 4);
    }}
  }}

  // Nodes
  for (const n of nodes) {{
    const isCurrentVer = n.node_type === "version" && n.metadata?.status === "current";
    if (isCurrentVer) {{
      ctx.save();
      ctx.strokeStyle = "#34D399";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r + 4, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }}
    ctx.fillStyle = n.color;
    ctx.strokeStyle = n.id === selectedId ? "#facc15" : "#0f172a";
    ctx.lineWidth = n.id === selectedId ? 3 : 2;
    ctx.beginPath();
    ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#f8fafc";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "center";
    const text = n.label.length > 26 ? n.label.slice(0, 24) + "…" : n.label;
    ctx.fillText(text, n.x, n.y + n.r + 13);
  }}
  ctx.restore();
}}

fitToView();

// Pan & Click
let dragging = false, moved = false, lastX = 0, lastY = 0;
canvas.addEventListener("mousedown", (e) => {{
  dragging = true; moved = false; lastX = e.clientX; lastY = e.clientY;
}});
window.addEventListener("mousemove", (e) => {{
  if (!dragging) return;
  const dx = e.clientX - lastX, dy = e.clientY - lastY;
  if (Math.abs(dx) > 2 || Math.abs(dy) > 2) moved = true;
  panX += dx; panY += dy; lastX = e.clientX; lastY = e.clientY;
  draw();
}});
window.addEventListener("mouseup", (e) => {{
  if (!dragging) return;
  dragging = false;
  if (!moved) {{
    const rect = canvas.getBoundingClientRect();
    const wx = (e.clientX - rect.left - panX) / scale;
    const wy = (e.clientY - rect.top - panY) / scale;
    const hit = nodes.find(n => ((n.x - wx) ** 2 + (n.y - wy) ** 2) <= (n.r + 4) ** 2);
    const insp = document.getElementById("inspector");
    if (hit) {{
      selectedId = hit.id;
      document.getElementById("inspTitle").textContent = hit.label;
      document.getElementById("inspType").textContent = `Type: ${{hit.node_type}} | ID: ${{hit.id}}`;
      document.getElementById("inspMeta").textContent = JSON.stringify(hit.metadata, null, 2);
      insp.style.display = "block";
    }} else {{
      selectedId = null;
      insp.style.display = "none";
    }}
    draw();
  }}
}});

canvas.addEventListener("wheel", (e) => {{
  e.preventDefault();
  const factor = e.deltaY < 0 ? 1.12 : 0.89;
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  panX = mx - (mx - panX) * factor;
  panY = my - (my - panY) * factor;
  scale = Math.max(0.2, Math.min(4.0, scale * factor));
  draw();
}}, {{ passive: false }});

document.getElementById("zoomIn").onclick = () => {{ scale = Math.min(4.0, scale * 1.2); draw(); }};
document.getElementById("zoomOut").onclick = () => {{ scale = Math.max(0.2, scale * 0.83); draw(); }};
document.getElementById("fitBtn").onclick = fitToView;
document.getElementById("closeInsp").onclick = () => {{
  selectedId = null;
  document.getElementById("inspector").style.display = "none";
  draw();
}};
</script>
</body>
</html>
"""
