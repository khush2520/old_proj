"""Generate a standalone SVG visualization of the repository graph."""
from __future__ import annotations

import argparse
import html
import os
from collections import defaultdict

from .graph import Graph, build

COL_WIDTH = 300
COL_GAP = 28
PANEL_TOP = 12
PANEL_PAD = 12
HEADER_HEIGHT = 42
SYMBOL_TOP = 72
NODE_WIDTH = COL_WIDTH - 2 * PANEL_PAD
NODE_GAP = 10
NODE_HEIGHT = 50
CLAIM_HEIGHT = 78


def _escape(value) -> str:
    return html.escape(str(value), quote=True)


def render(graph: Graph, root: str = ".") -> str:
    files = sorted({meta["file"] for meta in graph.nodes.values()})
    nodes_by_file: dict[str, list[dict]] = defaultdict(list)
    for meta in graph.nodes.values():
        if meta["kind"] != "module":
            nodes_by_file[meta["file"]].append(meta)
    for nodes in nodes_by_file.values():
        nodes.sort(key=lambda node: (node["line"], node["kind"], node["name"]))

    claims_by_anchor: dict[str, list] = defaultdict(list)
    for claim in graph.claims:
        claims_by_anchor[claim.anchor].append(claim)

    positions = {}
    panel_heights = {}
    for column, file in enumerate(files):
        x = column * (COL_WIDTH + COL_GAP)
        y = SYMBOL_TOP
        module_id = f"mod::{file}"
        positions[module_id] = (x + PANEL_PAD, PANEL_TOP, NODE_WIDTH, HEADER_HEIGHT)
        for node in nodes_by_file[file]:
            height = CLAIM_HEIGHT if claims_by_anchor.get(node["id"]) else NODE_HEIGHT
            positions[node["id"]] = (x + PANEL_PAD, y, NODE_WIDTH, height)
            y += height + NODE_GAP
        panel_heights[file] = y + 8

    width = max(1, len(files)) * COL_WIDTH + max(0, len(files) - 1) * COL_GAP
    height = max(panel_heights.values(), default=130) + 10
    node_file = {node_id: meta["file"] for node_id, meta in graph.nodes.items()}

    edge_parts = []
    for index, (source, target, kind) in enumerate(graph.edges):
        if source not in positions or target not in positions:
            continue
        sx, sy, sw, sh = positions[source]
        tx, ty, tw, th = positions[target]
        source_file = node_file[source]
        target_file = node_file[target]
        if source_file == target_file:
            start_x, end_x = sx + sw, tx + tw
            start_y, end_y = sy + sh / 2, ty + th / 2
            bend = max(sx + sw, tx + tw) + 18 + (index % 4) * 8
            path = (f"M {start_x:.1f} {start_y:.1f} "
                    f"C {bend:.1f} {start_y:.1f}, {bend:.1f} {end_y:.1f}, "
                    f"{end_x:.1f} {end_y:.1f}")
        elif sx < tx:
            start_x, end_x = sx + sw, tx
            start_y, end_y = sy + sh / 2, ty + th / 2
            bend = (start_x + end_x) / 2
            path = (f"M {start_x:.1f} {start_y:.1f} "
                    f"C {bend:.1f} {start_y:.1f}, {bend:.1f} {end_y:.1f}, "
                    f"{end_x:.1f} {end_y:.1f}")
        else:
            start_x, end_x = sx, tx + tw
            start_y, end_y = sy + sh / 2, ty + th / 2
            bend = (start_x + end_x) / 2
            path = (f"M {start_x:.1f} {start_y:.1f} "
                    f"C {bend:.1f} {start_y:.1f}, {bend:.1f} {end_y:.1f}, "
                    f"{end_x:.1f} {end_y:.1f}")
        edge_parts.append(
            f'<path class="edge {_escape(kind)}" data-source="{_escape(source)}" '
            f'data-target="{_escape(target)}" d="{path}" marker-end="url(#arrow)">'
            f'<title>{_escape(kind)}: { _escape(source) } → { _escape(target) }</title></path>'
        )

    node_parts = []
    for file in files:
        module_id = f"mod::{file}"
        x, y, w, h = positions[module_id]
        node_parts.append(
            f'<g class="node module" data-id="{_escape(module_id)}" '
            f'data-label="{_escape(file.lower())}">'
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7"/>'
            f'<text class="node-title" x="{x + 10}" y="{y + 26}">'
            f'{_escape(file)}</text>'
            f'<title>Module: {_escape(file)}</title></g>'
        )
        for node in nodes_by_file[file]:
            node_id = node["id"]
            x, y, w, h = positions[node_id]
            claims = claims_by_anchor.get(node_id, [])
            is_test = node["name"].split(".")[-1].startswith("test_")
            css_class = "test" if is_test else node["kind"]
            label = f"{node['kind']} {node['name']} {file}:{node['line']}"
            node_parts.append(
                f'<g class="node {_escape(css_class)}" data-id="{_escape(node_id)}" '
                f'data-label="{_escape(label.lower())}">'
                f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7"/>'
                f'<text class="node-title" x="{x + 9}" y="{y + 19}">'
                f'{_escape(node["name"])}</text>'
                f'<text class="node-meta" x="{x + 9}" y="{y + 37}">'
                f'{_escape(node["kind"])} · line {node["line"]}</text>'
                + "".join(
                    f'<text class="claim-label" x="{x + 9}" y="{y + 57}">'
                    f'@{_escape(claim.kind)}: {_escape(claim.text[:34])}'
                    f'{"…" if len(claim.text) > 34 else ""}</text>'
                    f'<title>{_escape(claim.text)} · falsifier: '
                    f'{_escape(claim.falsifier or "none")}</title>'
                    for claim in claims
                )
                + f'<title>{_escape(label)}</title></g>'
            )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GateKeeper repository graph</title>
<style>
:root{{--bg:#0f1115;--panel:#171a21;--line:#343b49;--fg:#e6e8eb;--dim:#9aa3af;
--blue:#58a6ff;--green:#3fb950;--orange:#d29922;--purple:#bc8cff;--edge:#657286}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}}
header{{position:sticky;top:0;z-index:2;background:#11141af2;border-bottom:1px solid var(--line);
padding:14px 20px;display:flex;align-items:center;gap:14px;flex-wrap:wrap}}
h1{{font-size:17px;margin:0 12px 0 0}}.summary,.legend{{color:var(--dim);font-size:12px}}
input{{background:var(--panel);border:1px solid var(--line);border-radius:5px;color:var(--fg);
padding:7px 10px;font:inherit;width:230px}}label{{font-size:12px;color:var(--dim);cursor:pointer}}
.legend span{{margin-right:12px}}.swatch{{display:inline-block;width:9px;height:9px;
border-radius:50%;margin-right:4px}}.canvas{{overflow:auto;max-height:calc(100vh - 76px);padding:16px}}
svg{{display:block;max-width:none;background:#11141a;border:1px solid var(--line);border-radius:8px}}
.panel-bg{{fill:#141821;stroke:#252c37;stroke-width:1}}
.node rect{{fill:#1b222d;stroke:#485367;stroke-width:1.2}}
.node.module rect{{fill:#202938;stroke:var(--blue);stroke-width:1.5}}
.node.class rect{{fill:#1c2630;stroke:#69a8a0}}
.node.test rect{{fill:#192a20;stroke:var(--green)}}
.node-title{{fill:var(--fg);font-size:12px;font-weight:600}}
.node-meta{{fill:var(--dim);font-size:10px}}
.claim-label{{fill:var(--orange);font-size:9px}}
.edge{{fill:none;stroke:var(--edge);stroke-width:1.35;opacity:.65}}
.edge.contains{{stroke:var(--purple);stroke-dasharray:4 4}}
.node.hidden,.edge.hidden{{display:none}}
.node:hover rect{{stroke-width:2.5}}.empty{{fill:var(--dim);font-size:12px}}
</style></head><body>
<header><h1>GateKeeper / repository graph</h1>
<span class="summary">{len(graph.nodes)} symbols · {len(graph.edges)} edges ·
{len(graph.claims)} claims · root: {_escape(os.path.abspath(root))}</span>
<input id="search" type="search" placeholder="Filter files or symbols…">
<label><input id="show-calls" type="checkbox" checked style="width:auto"> calls</label>
<label><input id="show-contains" type="checkbox" checked style="width:auto"> contains</label>
<div class="legend"><span><i class="swatch" style="background:var(--blue)"></i>module</span>
<span><i class="swatch" style="background:#69a8a0"></i>class</span>
<span><i class="swatch" style="background:var(--green)"></i>test</span>
<span><i class="swatch" style="background:var(--orange)"></i>claim</span></div></header>
<main class="canvas"><svg xmlns="http://www.w3.org/2000/svg" role="img"
aria-label="Repository symbol graph" width="{width}" height="{height}"
viewBox="0 0 {width} {height}">
<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4"
orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#657286"/></marker></defs>
{"".join(f'<rect class="panel-bg" x="{i * (COL_WIDTH + COL_GAP)}" y="6" '
         f'width="{COL_WIDTH}" height="{panel_heights[file]}" rx="9"/>'
         for i, file in enumerate(files))}
{"".join(edge_parts)}
{"".join(node_parts)}
</svg></main>
<script>
const search=document.querySelector('#search');
const nodes=[...document.querySelectorAll('.node')];
const edges=[...document.querySelectorAll('.edge')];
function update(){{
  const query=search.value.trim().toLowerCase();
  const visible=new Set();
  for(const node of nodes){{
    const show=node.dataset.label.includes(query);
    node.classList.toggle('hidden',!show);
    if(show) visible.add(node.dataset.id);
  }}
  for(const edge of edges){{
    const toggle=document.querySelector(edge.classList.contains('calls')
      ? '#show-calls' : '#show-contains');
    const show=toggle.checked && visible.has(edge.dataset.source)
      && visible.has(edge.dataset.target);
    edge.classList.toggle('hidden',!show);
  }}
}}
search.addEventListener('input',update);
document.querySelectorAll('#show-calls,#show-contains')
  .forEach(toggle=>toggle.addEventListener('change',update));
</script></body></html>"""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Visualize the GateKeeper repository graph")
    parser.add_argument("--root", default="demoapp", help="Python project root to index")
    parser.add_argument("--output", default="traces/graph.html", help="HTML output path")
    args = parser.parse_args(argv)

    graph = build(args.root)
    output = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8") as fh:
        fh.write(render(graph, args.root))
    print(f"Wrote {output} ({len(graph.nodes)} nodes, {len(graph.edges)} edges, "
          f"{len(graph.claims)} claims)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
