"""Render a run to one HTML page. Disproportionate demo value for ~100 lines."""
from __future__ import annotations

import html
import json

CSS = """
:root{--bg:#0f1115;--panel:#171a21;--line:#2a2f3a;--fg:#e6e8eb;--dim:#9aa3af;
--ok:#3fb950;--bad:#f85149;--warn:#d29922;--accent:#58a6ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;padding:32px}
h1{font-size:20px;margin:0 0 4px}h2{font-size:13px;text-transform:uppercase;
letter-spacing:.08em;color:var(--dim);margin:28px 0 8px;font-weight:600}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:16px}
.dim{color:var(--dim)}.ok{color:var(--ok)}.bad{color:var(--bad)}.warn{color:var(--warn)}
table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:7px 10px;
border-bottom:1px solid var(--line);vertical-align:top;font-size:13px}
th{color:var(--dim);font-weight:500;font-size:11px;text-transform:uppercase}
tr:last-child td{border-bottom:0}.num{color:var(--accent)}
.tag{display:inline-block;padding:1px 7px;border-radius:99px;font-size:11px;
border:1px solid var(--line)}.tag.ok{border-color:var(--ok)}.tag.bad{border-color:var(--bad)}
pre{background:#0b0d11;border:1px solid var(--line);border-radius:6px;padding:12px;
overflow-x:auto;font-size:12px;margin:6px 0}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;min-width:90px}
.bar>i{display:block;height:100%;background:var(--accent)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px}
.kv{font-size:12px}.kv b{color:var(--dim);font-weight:500}
"""


def _e(x):
    return html.escape(str(x if x is not None else ""))


def render(result: dict) -> str:
    r = result
    status_cls = "ok" if r.get("status") == "closed" else "bad"

    rows = []
    probes = {p["claim_id"]: p for p in r.get("probes", [])}
    for i, c in enumerate(r.get("candidates", []), 1):
        p = probes.get(c["claim_id"])
        tag = ""
        if p:
            cls = {"reproduced": "ok", "not_reproduced": "bad",
                   "invalid": "warn", "skipped": "warn"}[p["status"]]
            tag = f'<span class="tag {cls}">{_e(p["status"])}</span>'
        feats = " ".join(f"{k[:4]}={v:.2f}" for k, v in c["features"].items())
        rows.append(f"""
        <tr>
          <td class="num">{i}</td>
          <td><b>{_e(c['text'])}</b><br><span class="dim">{_e(c['file'])}:{c['line']}
            &middot; {_e(c['kind'])} &middot; anchor <code>{_e(c['anchor'])}</code></span></td>
          <td><div class="bar"><i style="width:{min(100, c['score'] * 100):.0f}%"></i></div>
              <span class="dim">{c['score']:.3f}</span></td>
          <td class="dim" style="font-size:11px">{_e(feats)}<br>hops={c['hops']}</td>
          <td>{tag}</td>
        </tr>""")

    probe_rows = []
    for p in r.get("probes", []):
        cls = "ok" if p["status"] == "reproduced" else "bad"
        probe_rows.append(f"""
        <tr><td>{_e(p['claim'])}</td>
            <td><code>{_e(p['falsifier'])}</code></td>
            <td class="{cls}">{_e(p['status'])}</td>
            <td class="dim">{_e(p['detail'])}</td></tr>""")

    tools = []
    for ev in r["trace"].of("tool_call"):
        act = ev["action"]
        tools.append(f"""
        <tr><td class="dim">{ev['turn']}</td>
            <td><b>{_e(act.get('tool'))}</b> <span class="dim">{_e(json.dumps(act.get('args', {}))[:160])}</span></td>
            <td class="{'ok' if ev['ok'] else 'bad'}">{'ok' if ev['ok'] else 'BLOCKED'}</td>
            <td><pre>{_e(ev['observation'][:700])}</pre></td></tr>""")

    blocks = r.get("gate_blocks", [])
    block_html = ("<p class='ok'>No gate fired.</p>" if not blocks else
                  "<ul>" + "".join(
                      f"<li class='warn'><b>{_e(b['path'])}</b> &mdash; {_e(b['reason'])}</li>"
                      for b in blocks) + "</ul>")

    open_claims = r.get("open_claims", [])
    is_build = r.get("mode") == "build"

    attribution_html = f"""
<h2>attribution &mdash; heuristics propose, probes decide</h2>
<div class="panel"><table>
<tr><th></th><th>claim</th><th>score</th><th>features</th><th>probe</th></tr>
{''.join(rows)}</table></div>

<h2>probe &mdash; counterfactual execution on a clean copy</h2>
<div class="panel"><table>
<tr><th>claim</th><th>falsifier</th><th>result</th><th>detail</th></tr>
{''.join(probe_rows) or '<tr><td colspan=4 class="dim">probes disabled</td></tr>'}
</table></div>""" if not is_build else """
<h2>build task &mdash; the spec existed, the feature did not</h2>
<div class="panel dim">No attribution: this run exercises the other half of the
harness. The spec was written by the harness; the agent had to declare a claim
before its first write.</div>"""

    declared = [d for e in r["trace"].of("declared") for d in e.get("claims", [])]
    declared_html = ""
    if declared:
        drows = "".join(
            f"<tr><td>{_e(d['kind'])}</td><td>{_e(d['text'])}</td>"
            f"<td><code>{_e(d.get('anchor'))}</code></td>"
            f"<td>{_e(d.get('falsifier'))}</td></tr>" for d in declared)
        declared_html = f"""
<h2>claims declared by the agent</h2>
<div class="panel"><table>
<tr><th>kind</th><th>claim</th><th>anchor</th><th>falsifier</th></tr>{drows}</table></div>"""

    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>GateKeeper &middot; {_e(r['scenario'])}</title><style>{CSS}</style></head><body>
<h1>GateKeeper <span class="dim">/ {_e(r['scenario'])}</span>
    <span class="tag">{'build' if is_build else 'debug'}</span></h1>
<p class="dim">{_e(r.get('failure', {}).get('test'))}</p>

<div class="grid">
  <div class="panel"><div class="kv"><b>verdict</b></div>
    <div class="{status_cls}" style="font-size:18px">{_e(r.get('status'))}</div></div>
  <div class="panel"><div class="kv"><b>failure</b></div>
    <div class="bad">{_e(r.get('failure', {}).get('exception'))}</div>
    <div class="dim" style="font-size:12px">{_e(r.get('failure', {}).get('message'))}</div></div>
  <div class="panel"><div class="kv"><b>{'declared claim' if is_build else 'confirmed cause'}</b></div>
    <div>{_e(r.get('confirmed_claim') or 'none')}</div></div>
  <div class="panel"><div class="kv"><b>open claims at close</b></div>
    <div class="{'ok' if not open_claims else 'warn'}">{len(open_claims)}</div></div>
</div>

{attribution_html}
{declared_html}

<h2>harness gates</h2>
<div class="panel">{block_html}</div>

<h2>agent transcript &mdash; the model only acted inside {'BUILD' if is_build else 'FIX'}</h2>
<div class="panel"><table>
<tr><th>#</th><th>call</th><th>status</th><th>observation</th></tr>
{''.join(tools)}</table></div>

<h2>final verification</h2>
<div class="panel"><pre>{_e(r.get('final_output', ''))}</pre></div>
</body></html>"""


def write(result: dict, path: str):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(render(result))
    return path
