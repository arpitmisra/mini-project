"""Bounded presenter demo: inspect one scan per class plus a random-noise control.

Reads at most ``per_class`` local images per class from one split. No dataset
download, no training. Writes one interactive dashboard per scan and an index
page that compares their patch->CLS attention profiles across all 12 blocks.
"""
from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .dashboard import CLASS_NAMES, render_dashboard

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
EVEN_SHARE = 1 / 257


def find_split(dataset, split, max_depth=4):
    """Shallowest ``<split>`` folder holding at least one class folder, searched breadth-first.

    Accepts the dataset root itself or a parent folder (for example an unpacked
    download that nests ``OCT2017/``). Never walks into class or image folders.
    """
    if not dataset:
        return None
    root = Path(dataset).expanduser()
    if not root.is_dir():
        return None
    queue = [(root, 0)]
    while queue:
        node, depth = queue.pop(0)
        candidate = node / split
        if candidate.is_dir() and any((candidate / name).is_dir() for name in CLASS_NAMES):
            return candidate
        if depth < max_depth:
            try:
                children = sorted(p for p in node.iterdir() if p.is_dir() and not p.name.startswith(".")
                                  and p.name not in CLASS_NAMES and p.name not in ("train", "val", "test"))
            except OSError:
                continue
            queue.extend((child, depth + 1) for child in children)
    return None


def select_scans(dataset, split="test", per_class=1):
    folder = find_split(dataset, split)
    if folder is None:
        return []
    chosen = []
    for name in CLASS_NAMES:
        directory = folder / name
        if not directory.is_dir():
            continue
        files = sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())
        chosen += [(name, i + 1, path) for i, path in enumerate(files[:per_class])]
    return chosen


def _summary(output):
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    with np.load(output / "arrays.npz", allow_pickle=False) as saved:
        arrays = dict(saved)
    return report, arrays


def build_demo(config, dataset=None, output_dir="outputs/demo", backend="torch", device="cpu",
               layer=11, per_class=1, split="test"):
    from .inspection import inspect_image
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scans = select_scans(dataset, split, per_class)
    if scans:
        print(f"Using scans from {find_split(dataset, split)}")
    else:
        print(f"No '{split}' folder with CNV/DME/DRUSEN/NORMAL subfolders found under {dataset!r}.\n"
              "Building the random-noise control only. Pass the folder that contains train/ and test/, for example:\n"
              "  bash oct.sh demo \"$HOME/Downloads/OCT2017\"")
    entries = []
    for label, number, path in scans + [("NOISE", 1, None)]:
        name = f"{label.lower()}-{number}" if path else "noise-control"
        print(f"\n[{len(entries) + 1}/{len(scans) + 1}] {label}: {path.name if path else 'synthetic random noise (seed 42)'}", flush=True)
        out = inspect_image(config, str(path) if path else None, backend, device, layer, None, output_dir / name)
        report, arrays = _summary(out)
        render_dashboard(out / "dashboard.html", arrays, report, back_link="../index.html")
        entries.append({"name": name, "label": label, "file": path.name if path else "random noise (control)",
                        "report": report, "arrays": arrays})
    index = output_dir / "index.html"
    index.write_text(render_index(entries, split), encoding="utf-8")
    print(f"\nDemo ready. Open: {index.resolve()}")
    return index


def _thumb(crop):
    buffer = io.BytesIO()
    Image.fromarray(crop).resize((160, 160), Image.BICUBIC).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def render_index(entries, split="test"):
    rows = []
    for e in entries:
        key = "imagenet_layer_patch_to_cls"
        profile = (np.asarray(e["arrays"][key]).mean(-1) / EVEN_SHARE).tolist() if key in e["arrays"] else None
        rows.append({"name": e["name"], "label": e["label"], "file": e["file"], "profile": profile,
                     "thumb": _thumb(e["arrays"]["crop_rgb"]),
                     "same": e["report"].get("comparison", {}).get("same_location_cosine_mean")})
    data = json.dumps(rows).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return INDEX.replace("__ROWS__", data).replace("__SPLIT__", html.escape(split))


INDEX = r'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>OCT demo scans</title>
<style>
:root{color-scheme:light;--page:#f9f9f7;--card:#fff;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--line:#e1e0d9;--accent:#2a78d6;--accent-soft:#e8f1fc;
--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--s4:#eda100;--s5:#e87ba4}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0d0d0d;--card:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--muted:#898781;--line:#2c2c2a;--accent:#3987e5;--accent-soft:#16263a;
--s1:#3987e5;--s2:#d95926;--s3:#199e70;--s4:#c98500;--s5:#d55181}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:1200px;margin:0 auto;padding:24px 16px 48px}h1{margin:0 0 4px;font-size:28px}h2{font-size:20px;margin:0 0 8px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:14px;margin:18px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px}
a.scan{display:block;text-decoration:none;color:inherit}a.scan:hover{border-color:var(--accent)}
a.scan img{width:100%;border-radius:8px;display:block;image-rendering:auto}
.tag{display:inline-block;margin-top:8px;font-weight:700}.sw{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.file{font-size:13px;color:var(--muted);overflow-wrap:anywhere}.open{color:var(--accent);font-size:14px}
.note{border-left:4px solid var(--accent);background:var(--accent-soft);padding:10px 12px;border-radius:6px}
svg text{fill:var(--muted);font:12px system-ui,-apple-system,"Segoe UI",sans-serif}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:14px;color:var(--ink2);margin-top:6px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:right}th:first-child,td:first-child{text-align:left}
details{margin-top:10px}summary{cursor:pointer;font-weight:600}
</style></head><body><div class="wrap">
<h1>OCT patch explorer — demo scans</h1>
<p style="color:var(--ink2);margin:0">Frozen pretrained DINOv2 ViT-S/14, no training. The first scan in each class folder of the local <b>__SPLIT__</b> split, plus a random-noise control. Click a scan to open its guided dashboard.</p>
<div class="cards" id="cards"></div>
<div class="card"><h2>Pull toward CLS across the 12 blocks</h2>
<p style="color:var(--ink2);margin:0 0 6px">Average share of patch attention sent to the CLS token, as a multiple of an even share (1/257), with pretrained mean/std input. 1× = no special pull.</p>
<div id="chart"></div><div class="legend" id="legend"></div>
<details><summary>Table view</summary><div style="overflow-x:auto"><table id="table"></table></div></details></div>
<p class="note" style="margin-top:16px">One scan per class illustrates the measurement; it is <b>not</b> evidence of a class difference. A real comparison needs many patient-separated scans, a predefined statistic and uncertainty estimates. Folder labels are metadata only — the model never used them.</p>
</div><script id="rows" type="application/json">__ROWS__</script><script>
const rows=JSON.parse(document.getElementById('rows').textContent),cards=document.getElementById('cards');
const esc=t=>String(t).replace(/[&<>"]/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[m]));
rows.forEach((r,i)=>{const a=document.createElement('a');a.className='card scan';a.href=r.name+'/dashboard.html';
 const last=r.profile?r.profile[11]:null;
 a.innerHTML=`<img alt="${esc(r.label)} scan crop" src="data:image/png;base64,${r.thumb}"><div class="tag"><span class="sw" style="background:var(--s${i+1})"></span>${esc(r.label==='NOISE'?'Noise control':r.label)}</div><div class="file">${esc(r.file)}</div>${last?`<div style="font-size:14px">Block 12 pull toward CLS: <b>${last.toFixed(1)}×</b></div>`:''}<div class="open">Open guided dashboard →</div>`;cards.appendChild(a);});
const have=rows.filter(r=>r.profile);
if(have.length){const W=Math.min(1100,document.querySelector('.wrap').clientWidth-40),H=300,P={l:52,r:110,t:12,b:40};let lo=Infinity,hi=-Infinity;
 have.forEach(r=>r.profile.forEach(v=>{lo=Math.min(lo,v);hi=Math.max(hi,v);}));lo=Math.min(lo,.5)*.8;hi=Math.max(hi,2)*1.25;
 const x=L=>P.l+(W-P.l-P.r)*L/11,y=v=>P.t+(H-P.t-P.b)*(1-(Math.log(v)-Math.log(lo))/(Math.log(hi)-Math.log(lo)));
 let s=`<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Pull toward CLS by block for each demo scan">`;
 for(const t of [0.1,0.2,0.5,1,2,5,10,20,50,100,200]){if(t<lo||t>hi)continue;s+=`<line x1="${P.l}" x2="${W-P.r}" y1="${y(t)}" y2="${y(t)}" stroke="var(--line)"/><text x="${P.l-6}" y="${y(t)+4}" text-anchor="end">${t}×</text>`;}
 s+=`<line x1="${P.l}" x2="${W-P.r}" y1="${y(1)}" y2="${y(1)}" stroke="var(--ink2)" stroke-dasharray="6 4" stroke-width="1.5"/>`;
 for(let L=0;L<12;L++)s+=`<text x="${x(L)}" y="${H-P.b+16}" text-anchor="middle">${L+1}</text>`;s+=`<text x="${(P.l+W-P.r)/2}" y="${H-4}" text-anchor="middle">Block (layer)</text>`;
 rows.forEach((r,i)=>{if(!r.profile)return;const d=r.profile.map((v,L)=>(L?'L':'M')+x(L).toFixed(1)+' '+y(v).toFixed(1)).join(' ');s+=`<path d="${d}" fill="none" stroke="var(--s${i+1})" stroke-width="2" stroke-linejoin="round"><title>${esc(r.label)}</title></path>`;
  r.profile.forEach((v,L)=>{s+=`<circle cx="${x(L)}" cy="${y(v)}" r="4" fill="var(--s${i+1})" stroke="var(--card)" stroke-width="2"><title>${esc(r.label)} · block ${L+1}: ${v.toFixed(2)}×</title></circle>`;});});
 // Direct end labels, pushed apart so they never overlap.
 const labels=rows.map((r,i)=>r.profile?{i,t:r.label==='NOISE'?'Noise':r.label,y:y(r.profile[11])+4,v:r.profile[11]}:null).filter(Boolean).sort((a,b)=>a.y-b.y);
 for(let k=1;k<labels.length;k++)labels[k].y=Math.max(labels[k].y,labels[k-1].y+15);
 labels.forEach(l=>{s+=`<text x="${x(11)+12}" y="${l.y}" style="fill:var(--ink2)">${esc(l.t)} ${l.v.toFixed(1)}×</text>`;});
 document.getElementById('chart').innerHTML=s+'</svg>';
 document.getElementById('legend').innerHTML=rows.map((r,i)=>`<span><span class="sw" style="background:var(--s${i+1})"></span>${esc(r.label==='NOISE'?'Noise control':r.label)}</span>`).join('');
 document.getElementById('table').innerHTML='<tr><th>Scan</th>'+[...Array(12).keys()].map(L=>`<th>B${L+1}</th>`).join('')+'</tr>'+have.map(r=>`<tr><td>${esc(r.label)}</td>${r.profile.map(v=>`<td>${v.toFixed(2)}×</td>`).join('')}</tr>`).join('');}
</script></body></html>'''
