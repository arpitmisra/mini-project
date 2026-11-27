"""Self-contained offline HTML viewer. No web server, uploads or CDN dependencies.

The page embeds the preprocessed crop and the saved float32 arrays, then offers a
guided presenter tour (8 steps), heatmap overlays on the scan, plain-language
readouts with exact numbers, an all-layer patch->CLS ("attention sink") chart and
the input-normalization comparison. Nothing is computed by a model in the browser.
"""
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

CLASS_NAMES = ("CNV", "DME", "DRUSEN", "NORMAL")
PAIR_KEYS = ("attention", "cosine", "pearson", "valid_cosine", "valid_pearson")
LAYER_KEYS = ("layer_patch_to_cls", "layer_patch_to_cls_map", "layer_cls_to_patch", "layer_entropy")


def folder_label(report):
    """Image-level label implied by the dataset folder name, if any (metadata only)."""
    try:
        path = report["contract"]["sample"].get("path")
    except (KeyError, TypeError, AttributeError):
        return None
    if not path:
        return None
    parent = Path(str(path).replace("\\", "/")).parent.name.upper()
    return parent if parent in CLASS_NAMES else None


def render_dashboard(path, arrays, report, back_link=None):
    buffer = io.BytesIO()
    Image.fromarray(arrays["crop_rgb"]).save(buffer, format="PNG")
    payload = {"image": base64.b64encode(buffer.getvalue()).decode(), "report": report, "arrays": {},
               "label": folder_label(report), "back": back_link}
    for mode in ("imagenet", "unit"):
        for key in PAIR_KEYS + LAYER_KEYS:
            name = mode + "_" + key
            if name in arrays:
                payload["arrays"][name] = base64.b64encode(np.asarray(arrays[name], dtype="<f4").tobytes()).decode()
    # Escape HTML delimiters even inside JSON strings (untrusted filenames).
    data = json.dumps(payload).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    Path(path).write_text(TEMPLATE.replace("__PAYLOAD__", data), encoding="utf-8")


TEMPLATE = r'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OCT patch explorer</title>
<style>
:root{color-scheme:light;--page:#f9f9f7;--surface:#fcfcfb;--card:#ffffff;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;
--line:#e1e0d9;--axis:#c3c2b7;--accent:#2a78d6;--accent-soft:#e8f1fc;--warn-soft:#fff6e0;--warn-line:#eda100;--good:#006300;
--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--s4:#eda100;--s5:#e87ba4;--s6:#008300;--ring:rgba(11,11,11,.10)}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){color-scheme:dark;--page:#0d0d0d;--surface:#1a1a19;--card:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;
--muted:#898781;--line:#2c2c2a;--axis:#383835;--accent:#3987e5;--accent-soft:#16263a;--warn-soft:#2a2410;--warn-line:#c98500;--good:#0ca30c;
--s1:#3987e5;--s2:#d95926;--s3:#199e70;--s4:#c98500;--s5:#d55181;--s6:#0ca30c;--ring:rgba(255,255,255,.10)}}
:root[data-theme="dark"]{color-scheme:dark;--page:#0d0d0d;--surface:#1a1a19;--card:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;
--muted:#898781;--line:#2c2c2a;--axis:#383835;--accent:#3987e5;--accent-soft:#16263a;--warn-soft:#2a2410;--warn-line:#c98500;--good:#0ca30c;
--s1:#3987e5;--s2:#d95926;--s3:#199e70;--s4:#c98500;--s5:#d55181;--s6:#0ca30c;--ring:rgba(255,255,255,.10)}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:1280px;margin:0 auto;padding:20px 16px 48px}
header{display:flex;gap:12px;align-items:flex-start;justify-content:space-between;margin-bottom:4px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:20px;margin:0 0 8px}h3{font-size:16px;margin:0 0 6px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}
.chip{border:1px solid var(--line);background:var(--card);border-radius:999px;padding:2px 10px;font-size:13px;color:var(--ink2)}
.chip b{color:var(--ink)}
.chip.label{border-color:var(--accent);background:var(--accent-soft);color:var(--ink)}
button,select,input{font:inherit;color:inherit}
button{cursor:pointer}
.btn{border:1px solid var(--line);background:var(--card);border-radius:8px;padding:6px 12px}
.btn:hover{border-color:var(--accent)}
.btn.primary{background:var(--accent);border-color:var(--accent);color:#fff}
a{color:var(--accent)}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px}
.tourtop{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px}
.steps{display:flex;flex-wrap:wrap;gap:5px}
.step{border:1px solid var(--line);background:var(--card);border-radius:999px;width:32px;height:32px;padding:0;font-size:14px;font-weight:600}
.steptext p{margin:4px 0}.tourfoot{font-size:13px;margin-top:10px}
.linkbtn{border:0;background:none;color:var(--accent);padding:0;text-decoration:underline;font-size:13px}
.scancard{position:sticky;top:12px}
.step[aria-current="step"]{background:var(--accent);border-color:var(--accent);color:#fff}
.notes{margin-top:10px;padding:10px 12px;border-left:4px solid var(--warn-line);background:var(--warn-soft);border-radius:6px;font-size:15px}
.notes[hidden]{display:none}
.navbtns{display:flex;gap:6px}
.controls{display:flex;flex-wrap:wrap;gap:10px 20px;align-items:flex-end;margin:10px 0 12px}
.control{display:flex;flex-direction:column;gap:4px;font-size:13px;color:var(--ink2)}
.seg{display:inline-flex;flex-wrap:wrap;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:var(--card)}
.seg button{border:0;background:transparent;padding:6px 11px;border-right:1px solid var(--line);font-size:14px}
.seg button:last-child{border-right:0}
.seg button[aria-pressed="true"]{background:var(--accent);color:#fff}
select{padding:5px 8px;border:1px solid var(--line);border-radius:8px;background:var(--card)}
input[type=range]{width:150px}
.stage{display:grid;grid-template-columns:minmax(280px,500px) 1fr;gap:16px;align-items:start}
@media (max-width:860px){.stage{grid-template-columns:1fr}.scancard{position:static}}
.scanbox{position:relative}
#scan{width:100%;height:auto;display:block;border-radius:10px;cursor:crosshair;outline-offset:3px}
#scan:focus-visible{outline:3px solid var(--accent)}
.tip{position:absolute;pointer-events:none;background:var(--ink);color:var(--page);padding:4px 8px;border-radius:6px;font-size:13px;white-space:nowrap;transform:translate(-50%,-120%);display:none;z-index:2}
.legend{display:flex;align-items:center;gap:8px;margin-top:8px;font-size:13px;color:var(--ink2);flex-wrap:wrap}
.bar{height:10px;width:180px;border-radius:5px;border:1px solid var(--ring)}
.side{display:flex;flex-direction:column;gap:12px}
.explain p{margin:6px 0}
.num{font-variant-numeric:tabular-nums;font-weight:600}
ol.top{margin:6px 0 0;padding-left:22px}
ol.top li{margin:2px 0}
ol.top button{border:0;background:none;color:var(--accent);padding:0;text-decoration:underline;font:inherit}
.caveat{border-left:4px solid var(--accent);background:var(--accent-soft);padding:10px 12px;border-radius:6px;font-size:15px}
.chartwrap{position:relative}
#chart{width:100%;height:320px;display:block}
.series{display:flex;flex-wrap:wrap;gap:12px;font-size:13px;color:var(--ink2);margin-top:6px}
.sw{display:inline-block;width:18px;height:3px;border-radius:2px;vertical-align:middle;margin-right:5px}
.sw.dash{background:repeating-linear-gradient(90deg,var(--muted) 0 5px,transparent 5px 8px)}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media (max-width:860px){.grid2{grid-template-columns:1fr}}
.checks{list-style:none;padding:0;margin:0}
.checks li{padding:3px 0}
.ok{color:var(--good);font-weight:700;margin-right:6px}
details{margin-top:14px}
summary{cursor:pointer;font-weight:600}
#matrix{width:100%;max-width:512px;image-rendering:pixelated;cursor:crosshair;display:block}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}
.muted{color:var(--muted)}
.kbd{border:1px solid var(--line);border-radius:4px;padding:0 5px;font-size:12px}
section{margin-top:16px}
</style></head><body><div class="wrap">
<header>
 <div style="min-width:0"><div id="back"></div><h1>OCT patch explorer</h1>
  <div style="color:var(--ink2)">What a frozen DINOv2 vision transformer “sees” in one OCT scan — patch by patch.</div>
  <div class="chips" id="chips"></div></div>
 <button class="btn" id="theme" type="button" style="white-space:nowrap">Dark / light</button>
</header>

<div class="controls">
 <div class="control">Show<div class="seg" id="view"></div></div>
 <div class="control"><label for="head">Attention head</label><select id="head"><option value="mean">Average of 6 heads</option><option>0</option><option>1</option><option>2</option><option>3</option><option>4</option><option>5</option></select></div>
 <div class="control"><label for="layer">Block (layer) <span id="layerOut" class="num"></span></label><input id="layer" type="range" min="1" max="12" value="12"></div>
 <div class="control">Input scaling<div class="seg" id="mode"><button type="button" data-v="imagenet">Pretrained mean/std</button><button type="button" data-v="unit">RGB/255 only</button></div></div>
 <div class="control"><label for="opacity">Overlay <span id="opOut" class="num"></span></label><input id="opacity" type="range" min="0" max="100" value="85"></div>
 <div class="control"><label><input id="grid" type="checkbox" checked> Patch grid</label></div>
</div>

<div class="stage">
 <div class="card scancard"><div class="scanbox"><canvas id="scan" width="448" height="448" tabindex="0" aria-label="Preprocessed 224 by 224 scan crop with 16 by 16 patch grid; click to choose a patch"></canvas><div class="tip" id="tip"></div></div>
  <div class="legend" id="legend"></div>
  <div class="muted" style="font-size:13px;margin-top:6px" id="where"></div></div>
 <div class="side">
  <div class="tour card" role="region" aria-label="Guided tour">
   <div class="tourtop"><div class="steps" id="steps"></div>
    <div class="navbtns"><button class="btn" id="prev" type="button">← Back</button><button class="btn primary" id="next" type="button">Next →</button></div></div>
   <h2 id="stepTitle"></h2><div id="stepText" class="steptext"></div>
   <div class="notes" id="notes" hidden><b>Say:</b> <span id="notesText"></span></div>
   <div class="muted tourfoot"><button class="linkbtn" id="notesBtn" type="button" aria-pressed="false">Show speaker notes</button> · <span class="kbd">→</span>/<span class="kbd">←</span> or a clicker change step · click the scan to pick a patch</div>
  </div>
  <div class="card explain"><h3 id="explainTitle">What you are looking at</h3><div id="explain"></div></div>
  <div class="card"><h3 id="topTitle">Strongest patches</h3><ol class="top" id="top"></ol><p id="pair" class="muted" style="margin:8px 0 0;font-size:14px"></p></div>
  <div class="caveat" id="caveat">These maps show how the network routes and compares information. They are <b>not</b> lesion masks and were not trained with disease labels.</div>
 </div>
</div>

<section class="card" id="sinkSection">
 <h2>Attention-sink check across all 12 blocks</h2>
 <p style="margin:0 0 8px;color:var(--ink2)">How much of each patch’s attention goes to the CLS summary token, as a multiple of an even share (1 of 257 tokens = 0.39%). The dashed line at 1× means “no special pull”. The EDIT paper argues a strong pull toward CLS crowds out patch-to-patch interaction. Click the chart to choose a block.</p>
 <div class="chartwrap"><canvas id="chart" aria-label="Line chart: patch-to-CLS attention, multiple of an even share, by block"></canvas><div class="tip" id="ctip"></div></div>
 <div class="series" id="series"></div>
 <details><summary>Table view</summary><div style="overflow-x:auto"><table id="sinkTable"></table></div></details>
 <p id="sinkMissing" class="muted" hidden>This inspection predates all-layer statistics. Rerun <code>inspect</code> with a new <code>--output-dir</code> to compute them.</p>
</section>

<section class="grid2">
 <div class="card"><h2>Does input scaling matter?</h2>
  <p style="margin:0 0 8px;color:var(--ink2)">The same crop and the same weights, fed with two input scalings. DINOv2 was pretrained with ImageNet mean/std.</p>
  <table id="normTable"></table><p id="normText" style="margin:10px 0 0"></p></div>
 <div class="card"><h2>Software sanity checks</h2><ul class="checks" id="checks"></ul>
  <p class="muted" style="font-size:13px;margin:10px 0 0">These confirm the arrays are valid and reproducible. They do not validate any medical hypothesis.</p></div>
</section>

<details class="card"><summary>Advanced: all 256 × 256 patch pairs</summary>
 <p style="color:var(--ink2)">Rows = the patch doing the looking (query); columns = the patch being looked at (key). Attention is directional, so the matrix is not symmetric; cosine and Pearson are symmetric. Click a cell to select that pair.</p>
 <canvas id="matrix" width="256" height="256" aria-label="All patch pairs matrix"></canvas><p id="matrixNote" class="muted"></p></details>
<details class="card"><summary>Technical details (report.json)</summary><pre id="report"></pre></details>
<p class="muted" style="font-size:14px">Exact float32 data: <a href="arrays.npz">arrays.npz</a> · provenance: <a href="report.json">report.json</a>. This page embeds the scan crop; review it before sharing.</p>
</div>
<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
"use strict";
const payload=JSON.parse(document.getElementById('payload').textContent), arrays={};
for(const [key,b64] of Object.entries(payload.arrays)){const s=atob(b64),b=new Uint8Array(s.length);for(let i=0;i<s.length;i++)b[i]=s.charCodeAt(i);const d=new DataView(b.buffer),f=new Float32Array(s.length/4);for(let i=0;i<f.length;i++)f[i]=d.getFloat32(i*4,true);arrays[key]=f;}
const el=id=>document.getElementById(id), N=256, T=257, H=6, LAYERS=12, EVEN=1/257, CELL=28;
const report=payload.report||{}, contract=report.contract||{}, inspected=Number.isInteger(contract.layer)?contract.layer:11;
const hasLayers=!!arrays.imagenet_layer_patch_to_cls;
const S={mode:'imagenet',view:'none',head:'mean',layer:inspected,q:119,key:null,opacity:.85,grid:true,step:0,notes:false};
const rc=j=>[Math.floor(j/16),j%16], pname=j=>`#${j} (row ${rc(j)[0]+1}, col ${rc(j)[1]+1})`;
const pct=v=>Number.isFinite(v)?(v*100).toFixed(v<0.001?3:2)+'%':'n/a', f3=v=>Number.isFinite(v)?v.toFixed(3):'n/a';
const times=v=>Number.isFinite(v)?(v>=10?v.toFixed(0):v.toFixed(1))+'×':'n/a';
const heads=()=>S.head==='mean'?[0,1,2,3,4,5]:[Number(S.head)];
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
// Sequential single-hue blue ramp (light -> dark).
const RAMP=['#cde2fb','#b7d3f6','#9ec5f4','#86b6ef','#6da7ec','#5598e7','#3987e5','#2a78d6','#256abf','#1c5cab','#184f95','#104281','#0d366b'].map(h=>[1,3,5].map(i=>parseInt(h.slice(i,i+2),16)));
function ramp(t){t=Math.max(0,Math.min(1,t));const x=t*(RAMP.length-1),i=Math.min(RAMP.length-2,Math.floor(x)),u=x-i;return RAMP[i].map((c,k)=>Math.round(c+(RAMP[i+1][k]-c)*u));}
const VIEWS=[['none','Scan only'],['attention','Where a patch looks'],['cosine','Look-alike patches'],['pearson','Pearson'],['cls','Where CLS looks'],['sink','Pull toward CLS']];
const patchView=v=>v==='attention'||v==='cosine'||v==='pearson';
function att(mode,i,j){const a=arrays[mode+'_attention'],hs=heads();let s=0;for(const h of hs)s+=a[h*T*T+i*T+j];return s/hs.length;}
function layerAvg(name,mode,L,j){const a=arrays[mode+'_layer_'+name],hs=heads();let s=0;for(const h of hs)s+=a[(L*H+h)*N+j];return s/hs.length;}
function layerAvailable(){return hasLayers||S.layer===inspected;}
function clsTo(mode,L,j){return hasLayers?layerAvg('cls_to_patch',mode,L,j):att(mode,0,j+1);}
function toCls(mode,L,j){return hasLayers?layerAvg('patch_to_cls_map',mode,L,j):att(mode,j+1,0);}
function pairValue(view,mode,i,j){if(view==='attention')return att(mode,i+1,j+1);const valid=arrays[mode+'_valid_'+view];return valid&&valid[i]&&valid[j]?arrays[mode+'_'+view][i*N+j]:NaN;}
function values(view=S.view,mode=S.mode){const out=new Float64Array(N);
 for(let j=0;j<N;j++){out[j]=patchView(view)?pairValue(view,mode,S.q,j):view==='cls'?(layerAvailable()?clsTo(mode,S.layer,j):NaN):view==='sink'?(layerAvailable()?toCls(mode,S.layer,j):NaN):NaN;}return out;}
function range(vals,view){let lo=Infinity,hi=-Infinity;for(let j=0;j<N;j++){if(patchView(view)&&j===S.q&&view!=='attention')continue;const v=vals[j];if(Number.isFinite(v)){lo=Math.min(lo,v);hi=Math.max(hi,v);}}
 if(view==='attention'||view==='cls'||view==='sink')lo=0;if(!(hi>lo))hi=lo+1e-9;return [lo,hi];}
function order(vals,view){const idx=[];for(let j=0;j<N;j++)if(Number.isFinite(vals[j])&&!(patchView(view)&&j===S.q))idx.push(j);return idx.sort((a,b)=>vals[b]-vals[a]);}
const fmt=v=>S.view==='cosine'||S.view==='pearson'?f3(v):pct(v);
function median(a){const s=[...a].filter(Number.isFinite).sort((x,y)=>x-y);return s.length?s[Math.floor(s.length/2)]:NaN;}

// ---------- header ----------
(function header(){const c=el('chips'),sample=contract.sample||{},model=contract.model||{};
 const add=(html,cls)=>{const s=document.createElement('span');s.className='chip'+(cls?' '+cls:'');s.innerHTML=html;c.appendChild(s);};
 const esc=t=>String(t).replace(/[&<>"]/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[m]));
 if(payload.label)add(`Dataset folder label: <b>${esc(payload.label)}</b> (metadata — the model never used it)`,'label');
 const name=sample.path?String(sample.path).split(/[\\/]/).pop():(sample.kind||'unknown input');
 add(`Image: <b>${esc(name)}</b>`);
 add(`Model: <b>${esc(model.repo_id||model.architecture||'DINOv2 ViT-S/14')}</b> · ${esc(model.training||'frozen')}`);
 add(`Backend: <b>${esc(contract.backend||'?')}</b>`);
 add(`Patch-to-patch attention saved for block <b>${inspected+1}</b> of 12`);
 if(payload.back){const a=document.createElement('a');a.href=payload.back;a.textContent='← All demo scans';el('back').appendChild(a);}
 el('report').textContent=JSON.stringify(report,null,2);})();

// ---------- tour ----------
const STEPS=[
 {t:'The scan the model sees',set:{view:'none',grid:true},
  x:'<p>The original scan is resized (short side 256 px) and center-cropped to <b>224 × 224</b> pixels. The model cuts it into a <b>16 × 16 grid</b> of 14-pixel squares: <b>256 patches</b>, plus one extra <b>CLS</b> “summary” token. Each token becomes a list of <b>384 numbers</b>.</p><p>Check first: is the region we care about inside this crop? The edges of the original scan may be cut off.</p>',
  n:'This is exactly what the network receives: a 224 by 224 crop, cut into 256 small squares called patches. Each patch becomes a vector of 384 numbers. There is also one extra token, CLS, whose job is to summarize the whole image.'},
 {t:'Pick one patch',set:{view:'none',grid:true,autoQ:true},
  x:'<p>The outlined square is the <b>selected patch</b>. Everything that follows is measured <i>from this patch’s point of view</i>. Click anywhere on the scan to choose another one — for example a bright retinal layer, a dark fluid pocket, or the background.</p>',
  n:'I will pick one patch, here on a bright retinal layer. Every map from now on answers a question from this patch’s point of view. I can click anywhere to change it.'},
 {t:'Where does this patch look? (attention)',set:{view:'attention'},
  x:'<p>Inside the transformer every patch splits a <b>100% attention budget</b> across all 257 tokens and mixes in information from them. <b>Darker blue = a bigger share</b>. This is the routing inside one block, averaged over the 6 heads unless you pick one.</p>',
  n:'Attention is a budget. This patch has 100 percent to spend across the 257 tokens. Darker blue means it takes more information from there. The panel on the right gives the exact numbers, including how much goes to the summary token CLS.'},
 {t:'Which patches look alike? (feature similarity)',set:{view:'cosine'},
  x:'<p>After the last block, each patch is a 384-number <b>descriptor</b>. <b>Cosine similarity</b> asks whether two descriptors point in the same direction (1 = identical direction). Darker = more alike. Unlike attention, similarity is symmetric.</p>',
  n:'This is a different question. Not where the patch looks, but which other patches end up with a similar description. Patches on the same tissue layer tend to light up together. Similar is not the same as diseased, but this is the raw material a weakly supervised method would build on.'},
 {t:'Where does the summary token look? (CLS readout)',set:{view:'cls'},
  x:'<p>CLS is the token a classifier would normally use. This map shows <b>which patches CLS reads from</b> at the chosen block. Move the block slider: early blocks are usually spread out; later blocks concentrate.</p>',
  n:'Now the reverse direction: where does the summary token collect its information? If we train a disease classifier on CLS, these are the patches it would rely on. The panel shows how much of its attention the ten strongest patches take. That matters because a classifier can be right from a few patches without covering the whole lesion.'},
 {t:'The attention-sink check (EDIT paper)',set:{view:'sink'},scroll:'sinkSection',
  x:'<p>The EDIT paper reports that in DeiT3, patches send an unusually large share of attention <i>to</i> CLS — an “attention sink” — which may crowd out patch-to-patch interaction. Here we measure the same direction in <b>our</b> DINOv2 on <b>this</b> OCT scan. Brighter patches lean on CLS more; the chart below shows every block.</p>',
  n:'This is the question from the EDIT paper, measured on our own model. The map shows how much each patch sends to CLS. The chart shows it for all twelve blocks, as a multiple of an even share; one means no special pull. On 200 test scans, the first and eleventh blocks send about 40 percent of patch attention to CLS, roughly a hundred times an even share, and the profile is almost the same for all four classes.'},
 {t:'Does input scaling matter?',set:{view:'cosine',mode:'unit'},scroll:'normTable',
  x:'<p>DINOv2 was pretrained with ImageNet mean/std scaling. We switched to <b>RGB/255 only</b>. Toggle “Input scaling” to compare the maps; the table below gives the exact differences.</p>',
  n:'You asked about normalization. Same image, same weights, two input scalings. The descriptors stay highly similar, but not identical. Whether that matters for segmentation can only be answered by the downstream evaluation, not by how the maps look.'},
 {t:'What this shows — and what it does not',set:{view:'attention',mode:'imagenet'},
  x:'<p><b>Shows:</b> how a frozen, self-supervised model routes and compares information across a real OCT scan, with exact, reproducible numbers.</p><p><b>Does not show:</b> where the lesion is. No disease labels or masks were used, and attention is not a lesion probability.</p><p><b>Next:</b> use the image-level labels (CNV / DME / DRUSEN / NORMAL) through a multiple-instance head, turn confident evidence into pseudo-masks, and test them against a small set of expert masks.</p>',
  n:'To be clear about the scope: this is a representation microscope, not a segmenter. The next step is to connect the disease labels to these patch features, generate pseudo-masks, and measure them against a small, independently annotated test set.'}];
function buildSteps(){const s=el('steps');STEPS.forEach((st,i)=>{const b=document.createElement('button');b.type='button';b.className='step';b.textContent=String(i+1);b.title=st.t;b.setAttribute('aria-label','Step '+(i+1)+': '+st.t);b.onclick=()=>goStep(i);s.appendChild(b);});}
function goStep(i,scroll=true){S.step=Math.max(0,Math.min(STEPS.length-1,i));const st=STEPS[S.step];
 S.mode='imagenet';Object.assign(S,Object.fromEntries(Object.entries(st.set).filter(([k])=>k!=='autoQ')));
 if(st.set.autoQ)S.q=autoQuery();if(st.set.view==='cls'||st.set.view==='sink')S.layer=LAYERS-1;if(st.set.view==='attention')S.layer=inspected;
 S.key=null;el('stepTitle').textContent=`Step ${S.step+1} of ${STEPS.length} · ${st.t}`;el('stepText').innerHTML=st.x;el('notesText').textContent=st.n;
 [...el('steps').children].forEach((b,k)=>b.setAttribute('aria-current',k===S.step?'step':'false'));
 el('prev').disabled=S.step===0;el('next').disabled=S.step===STEPS.length-1;
 syncControls();draw();if(scroll&&st.scroll)el(st.scroll).scrollIntoView({behavior:'smooth',block:'center'});}
let photo=new Image(), brightness=null;
function autoQuery(){if(!brightness)return S.q;let best=S.q,bv=-1;for(let j=0;j<N;j++){const [r,c]=rc(j);if(r<3||r>12||c<3||c>12)continue;if(brightness[j]>bv){bv=brightness[j];best=j;}}return best;}

// ---------- controls ----------
function buildControls(){const v=el('view');for(const [k,label] of VIEWS){const b=document.createElement('button');b.type='button';b.dataset.v=k;b.textContent=label;b.onclick=()=>{S.view=k;if(k==='attention')S.layer=inspected;S.key=null;syncControls();draw();};v.appendChild(b);}
 for(const b of el('mode').children)b.onclick=()=>{S.mode=b.dataset.v;syncControls();draw();};
 el('head').onchange=e=>{S.head=e.target.value;draw();};
 el('layer').oninput=e=>{S.layer=Number(e.target.value)-1;syncControls();draw();};
 el('opacity').oninput=e=>{S.opacity=Number(e.target.value)/100;syncControls();draw();};
 el('grid').onchange=e=>{S.grid=e.target.checked;draw();};
 el('prev').onclick=()=>goStep(S.step-1);el('next').onclick=()=>goStep(S.step+1);
 el('notesBtn').onclick=()=>{S.notes=!S.notes;el('notes').hidden=!S.notes;el('notesBtn').setAttribute('aria-pressed',String(S.notes));el('notesBtn').textContent=S.notes?'Hide speaker notes':'Show speaker notes';};
 el('theme').onclick=()=>{const r=document.documentElement,dark=matchMedia('(prefers-color-scheme: dark)').matches,cur=r.dataset.theme||(dark?'dark':'light');r.dataset.theme=cur==='dark'?'light':'dark';draw();};}
function syncControls(){for(const b of el('view').children)b.setAttribute('aria-pressed',String(b.dataset.v===S.view));
 for(const b of el('mode').children)b.setAttribute('aria-pressed',String(b.dataset.v===S.mode));
 const attnLike=S.view==='attention'||S.view==='cls'||S.view==='sink';el('head').disabled=!attnLike;
 const layerFree=(S.view==='cls'||S.view==='sink')&&hasLayers;el('layer').disabled=!layerFree;el('layer').value=S.layer+1;
 el('layerOut').textContent=`${S.layer+1} of 12`+(S.view==='attention'?' (saved block)':'');el('opOut').textContent=Math.round(S.opacity*100)+'%';
 el('opacity').value=Math.round(S.opacity*100);el('grid').checked=S.grid;el('head').value=S.head;}

// ---------- scan canvas ----------
function draw(){drawScan();explain();drawMatrix();drawChart();normTable();}
function drawScan(){const cv=el('scan'),c=cv.getContext('2d');c.clearRect(0,0,448,448);c.imageSmoothingEnabled=true;c.drawImage(photo,0,0,448,448);
 if(S.view!=='none'&&S.opacity>0){const vals=values(),[lo,hi]=range(vals,S.view);
  for(let j=0;j<N;j++){const v=vals[j];if(!Number.isFinite(v))continue;const t=(v-lo)/(hi-lo),col=ramp(t),a=S.opacity>=.99?1:S.opacity*Math.pow(Math.max(0,Math.min(1,t)),1.5);const [r,k]=rc(j);c.fillStyle=`rgba(${col},${a})`;c.fillRect(k*CELL,r*CELL,CELL,CELL);}
  legend(lo,hi);}else el('legend').innerHTML='<span>Scan only — choose a view above to overlay a map.</span>';
 if(S.grid){c.strokeStyle='rgba(255,255,255,.28)';c.lineWidth=1;for(let i=0;i<=16;i++){c.beginPath();c.moveTo(i*CELL+.5,0);c.lineTo(i*CELL+.5,448);c.moveTo(0,i*CELL+.5);c.lineTo(448,i*CELL+.5);c.stroke();}}
 const box=(j,color,dash)=>{const [r,k]=rc(j);c.setLineDash(dash||[]);c.lineWidth=4;c.strokeStyle='rgba(0,0,0,.75)';c.strokeRect(k*CELL+2,r*CELL+2,CELL-4,CELL-4);c.lineWidth=2.5;c.strokeStyle=color;c.strokeRect(k*CELL+2,r*CELL+2,CELL-4,CELL-4);c.setLineDash([]);};
 if(S.key!==null&&S.key!==S.q)box(S.key,'#ffffff',[5,3]);box(S.q,'#eda100');
 const [r,k]=rc(S.q);el('where').textContent=`Selected patch #${S.q}: row ${r+1}, column ${k+1} of the 16 × 16 grid (pixels ${k*14}–${k*14+13} across, ${r*14}–${r*14+13} down in the crop). Yellow box = selected patch${S.key!==null&&S.key!==S.q?'; dashed white box = compared patch':''}.`;}
function legend(lo,hi){const stops=[0,.25,.5,.75,1].map(t=>`rgb(${ramp(t)}) ${t*100}%`).join(',');
 const label={attention:'share of the selected patch’s attention',cosine:'cosine similarity to the selected patch',pearson:'Pearson correlation with the selected patch',cls:'share of CLS attention',sink:'share each patch sends to CLS'}[S.view];
 el('legend').innerHTML=`<span class="num">${fmt(lo)}</span><span class="bar" style="background:linear-gradient(90deg,${stops})"></span><span class="num">${fmt(hi)}</span><span>${label}${S.view==='cosine'||S.view==='pearson'?' (stretched to this patch’s range; itself excluded)':' (0 → largest on this map)'}</span>`;}
function canvasPatch(e){const r=el('scan').getBoundingClientRect(),x=Math.floor((e.clientX-r.left)/r.width*16),y=Math.floor((e.clientY-r.top)/r.height*16);return Math.max(0,Math.min(15,y))*16+Math.max(0,Math.min(15,x));}
function bindScan(){const cv=el('scan'),tip=el('tip');
 cv.onclick=e=>{S.q=canvasPatch(e);S.key=null;cv.focus();draw();};
 cv.onmousemove=e=>{const j=canvasPatch(e),r=cv.getBoundingClientRect();let txt=pname(j);if(S.view!=='none'){const v=values()[j];txt+=': '+fmt(v);}tip.textContent=txt;tip.style.display='block';tip.style.left=(e.clientX-r.left)+'px';tip.style.top=(e.clientY-r.top)+'px';};
 cv.onmouseleave=()=>{tip.style.display='none';};
 cv.addEventListener('keydown',e=>{const [r,c]=rc(S.q);const m={ArrowLeft:[0,-1],ArrowRight:[0,1],ArrowUp:[-1,0],ArrowDown:[1,0]}[e.key];if(!m)return;e.preventDefault();e.stopPropagation();const nr=Math.max(0,Math.min(15,r+m[0])),nc=Math.max(0,Math.min(15,c+m[1]));S.q=nr*16+nc;S.key=null;draw();});
 document.addEventListener('keydown',e=>{const tg=e.target;if(tg&&tg.matches&&tg.matches('input,select,textarea'))return;if(e.target===el('scan'))return;
  if(['ArrowRight','PageDown',' '].includes(e.key)&&!(e.key===' '&&e.target.tagName==='BUTTON')){e.preventDefault();goStep(S.step+1);}
  else if(['ArrowLeft','PageUp'].includes(e.key)){e.preventDefault();goStep(S.step-1);}});}

// ---------- explanation ----------
function explain(){const v=S.view,m=S.mode,q=S.q,B=S.layer+1,hl=S.head==='mean'?'averaged over the 6 heads':`head ${S.head} only`,box=el('explain'),top=el('top');top.innerHTML='';el('pair').textContent='';
 const list=(vals,count=5)=>{order(vals,v).slice(0,count).forEach(j=>{const li=document.createElement('li'),b=document.createElement('button');b.type='button';b.textContent=pname(j);b.onclick=()=>{S.key=j;draw();};li.appendChild(b);li.append(' — '+fmt(vals[j]));top.appendChild(li);});};
 if(v==='none'){el('explainTitle').textContent='What you are looking at';box.innerHTML=`<p>The model’s input: a <b>224 × 224</b> crop cut into <b>256 patches</b> (16 × 16). Patch <b>${pname(q)}</b> is selected.</p><p>Pick a view above — or press <b>Next</b> — to overlay what the network computes for this scan.</p>`;el('topTitle').textContent='Strongest patches';top.innerHTML='<li class="muted">Choose a view to rank patches.</li>';return;}
 if(!patchView(v)&&!layerAvailable()){box.innerHTML='<p>All-layer statistics are not in this older inspection. Rerun inspect to compute them.</p>';return;}
 const vals=values();
 if(v==='attention'){const cls=heads().reduce((s,h)=>s+arrays[m+'_attention'][h*T*T+(q+1)*T],0)/heads().length,self=vals[q],o=order(vals,v),k=S.key??o[0],back=pairValue('attention',m,k,q);
  el('explainTitle').textContent=`Where patch #${q} looks (block ${inspected+1}, ${hl})`;
  box.innerHTML=`<p>Patch ${pname(q)} spends <span class="num">${pct(cls)}</span> of its attention on the <b>CLS</b> summary token, <span class="num">${pct(self)}</span> on itself and <span class="num">${pct(1-cls-self)}</span> on the other 255 patches.</p><p>Its strongest other patch is ${pname(o[0])} at <span class="num">${pct(vals[o[0]])}</span> — <span class="num">${times(vals[o[0]]/EVEN)}</span> an even share (0.39%).</p><p class="muted" style="font-size:15px">Attention is directional: patch #${k} gives #${q} only <span class="num">${pct(back)}</span> in return.</p>`;
  el('topTitle').textContent='Where it looks most';list(vals);el('pair').textContent=`#${q} → #${k}: ${pct(vals[k])} of #${q}’s attention.`;}
 else if(v==='cosine'||v==='pearson'){const o=order(vals,v),k=S.key??o[0],med=median(Array.from(vals).filter((_,j)=>j!==q)),word=v==='cosine'?'Cosine similarity':'Pearson correlation';
  el('explainTitle').textContent=`Patches that look like #${q} (${v==='cosine'?'cosine':'Pearson'}, final layer)`;
  box.innerHTML=`<p>Each patch ends the network as a 384-number description. ${word} compares two descriptions${v==='pearson'?' after subtracting each one’s average':''}: <b>1</b> = same direction, <b>0</b> = unrelated.</p><p>Patch ${pname(q)} is most similar to ${pname(o[0])} (<span class="num">${f3(vals[o[0]])}</span>). The typical (median) patch scores <span class="num">${f3(med)}</span>; the least similar scores <span class="num">${f3(vals[o[o.length-1]])}</span>.</p><p class="muted" style="font-size:15px">Symmetric: #${q} ↔ #${k} = ${f3(vals[k])} both ways. “Looks alike” means similar learned appearance and context, not “same lesion”.</p>`;
  el('topTitle').textContent='Most similar patches';list(vals);el('pair').textContent=`#${q} ↔ #${k}: ${f3(vals[k])}`;}
 else if(v==='cls'){const o=order(vals,v),top10=o.slice(0,10).reduce((s,j)=>s+vals[j],0),total=Array.from(vals).reduce((s,x)=>s+x,0);
  el('explainTitle').textContent=`Where the CLS summary token looks (block ${B}, ${hl})`;
  box.innerHTML=`<p>CLS collects a whole-image summary. At block ${B} it sends <span class="num">${pct(total)}</span> of its attention to patches (the rest to itself).</p><p>Its top patch is ${pname(o[0])} at <span class="num">${pct(vals[o[0]])}</span>. The 10 strongest patches together receive <span class="num">${pct(top10)}</span> — out of 256.</p><p class="muted" style="font-size:15px">Selected patch #${q} receives ${pct(vals[q])}. A classifier reading CLS can be right from a few patches without covering a whole lesion.</p>`;
  el('topTitle').textContent='Patches CLS reads most';list(vals);}
 else if(v==='sink'){let mean=0;for(let j=0;j<N;j++)mean+=vals[j];mean/=N;const o=order(vals,v);
  el('explainTitle').textContent=`Pull toward CLS (block ${B}, ${hl})`;
  box.innerHTML=`<p>At block ${B}, the average patch sends <span class="num">${pct(mean)}</span> of its attention to CLS — <span class="num">${times(mean/EVEN)}</span> an even share of 0.39%.</p><p>The selected patch #${q} sends <span class="num">${pct(vals[q])}</span>; the strongest is ${pname(o[0])} at <span class="num">${pct(vals[o[0]])}</span>.</p><p class="muted" style="font-size:15px">EDIT reported CLS receiving over 10× an average token’s attention in DeiT3. Their exact averaging is not fully specified, so this is a closely related, not identical, measurement.</p>`;
  el('topTitle').textContent='Patches that lean on CLS most';list(vals);}}

// ---------- all-pairs matrix ----------
function drawMatrix(){const c=el('matrix').getContext('2d'),img=c.createImageData(256,256),v=S.view;
 if(!patchView(v)){c.clearRect(0,0,256,256);el('matrixNote').textContent='Choose “Where a patch looks”, “Look-alike patches” or “Pearson” to fill this matrix.';return;}
 let lo=Infinity,hi=-Infinity;const M=new Float64Array(N*N);for(let i=0;i<N;i++)for(let j=0;j<N;j++){const x=pairValue(v,S.mode,i,j);M[i*N+j]=x;if(Number.isFinite(x)&&(v==='attention'||i!==j)){lo=Math.min(lo,x);hi=Math.max(hi,x);}}
 if(v==='attention')lo=0;for(let k=0;k<N*N;k++){const t=(M[k]-lo)/(hi-lo||1),col=Number.isFinite(M[k])?ramp(t):[140,140,140];img.data.set([...col,255],k*4);}
 c.putImageData(img,0,0);c.fillStyle='rgba(237,161,0,.9)';c.fillRect(0,S.q,256,1);
 el('matrixNote').textContent=`Scale ${fmt(lo)} → ${fmt(hi)} over the whole matrix. Highlighted row = patch #${S.q}.`;}
function bindMatrix(){el('matrix').onclick=e=>{const r=el('matrix').getBoundingClientRect();S.q=Math.max(0,Math.min(255,Math.floor((e.clientY-r.top)/r.height*256)));S.key=Math.max(0,Math.min(255,Math.floor((e.clientX-r.left)/r.width*256)));draw();};}

// ---------- layer chart ----------
function sinkSeries(mode){const a=arrays[mode+'_layer_patch_to_cls'],out=[];for(let L=0;L<LAYERS;L++){const row=[];for(let h=0;h<H;h++)row.push(a[L*H+h]/EVEN);out.push(row);}return out;}
let chartGeom=null;
function drawChart(){if(!hasLayers){el('chart').hidden=true;el('sinkMissing').hidden=false;return;}
 const cv=el('chart'),dpr=window.devicePixelRatio||1,W=cv.clientWidth||800,Hh=320;cv.width=W*dpr;cv.height=Hh*dpr;const c=cv.getContext('2d');c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,W,Hh);
 const data=sinkSeries(S.mode),other=sinkSeries(S.mode==='imagenet'?'unit':'imagenet'),means=data.map(r=>r.reduce((s,x)=>s+x,0)/H),omeans=other.map(r=>r.reduce((s,x)=>s+x,0)/H);
 let lo=Infinity,hi=-Infinity;for(const r of data)for(const x of r){lo=Math.min(lo,x);hi=Math.max(hi,x);}for(const x of omeans){lo=Math.min(lo,x);hi=Math.max(hi,x);}
 lo=Math.min(lo,.5)*0.8;hi=Math.max(hi,2)*1.25;const P={l:56,r:16,t:14,b:40},x=L=>P.l+(W-P.l-P.r)*L/(LAYERS-1),y=v=>P.t+(Hh-P.t-P.b)*(1-(Math.log(v)-Math.log(lo))/(Math.log(hi)-Math.log(lo)));
 chartGeom={x,y,P,W,Hh,data,means,omeans};
 c.font='12px system-ui,-apple-system,"Segoe UI",sans-serif';c.fillStyle=css('--muted');c.strokeStyle=css('--line');c.lineWidth=1;
 for(const t of [0.1,0.2,0.5,1,2,5,10,20,50,100,200]){if(t<lo||t>hi)continue;const yy=Math.round(y(t))+.5;c.beginPath();c.moveTo(P.l,yy);c.lineTo(W-P.r,yy);c.stroke();c.textAlign='right';c.textBaseline='middle';c.fillText(t+'×',P.l-6,yy);}
 c.textAlign='center';c.textBaseline='top';for(let L=0;L<LAYERS;L++)c.fillText(String(L+1),x(L),Hh-P.b+6);c.fillText('Block (layer) 1 = earliest, 12 = last',(P.l+W-P.r)/2,Hh-16);
 c.save();c.translate(14,(P.t+Hh-P.b)/2);c.rotate(-Math.PI/2);c.textAlign='center';c.textBaseline='top';c.fillText('× even share',0,-4);c.restore();
 // selected block band
 c.fillStyle=css('--accent-soft');c.fillRect(x(S.layer)-10,P.t,20,Hh-P.t-P.b);
 // even-share reference
 c.strokeStyle=css('--ink2');c.setLineDash([6,4]);c.lineWidth=1.5;c.beginPath();c.moveTo(P.l,y(1));c.lineTo(W-P.r,y(1));c.stroke();c.setLineDash([]);c.fillStyle=css('--ink2');c.textAlign='left';c.textBaseline='bottom';c.fillText('1× = even share',P.l+4,y(1)-3);
 const line=(pts,color,width,dash)=>{c.strokeStyle=color;c.lineWidth=width;c.setLineDash(dash||[]);c.lineJoin='round';c.beginPath();pts.forEach((v,L)=>L?c.lineTo(x(L),y(v)):c.moveTo(x(L),y(v)));c.stroke();c.setLineDash([]);};
 const showHeads=S.head==='mean'?[0,1,2,3,4,5]:[Number(S.head)];
 for(const h of showHeads)line(data.map(r=>r[h]),css('--s'+(h+1)),S.head==='mean'?1.5:2.5);
 line(omeans,css('--muted'),2,[5,3]);line(means,css('--ink'),3);
 for(let L=0;L<LAYERS;L++){c.beginPath();c.arc(x(L),y(means[L]),4,0,7);c.fillStyle=css('--ink');c.fill();c.lineWidth=2;c.strokeStyle=css('--card');c.stroke();}
 c.fillStyle=css('--ink');c.textAlign='left';c.textBaseline='bottom';c.font='600 12px system-ui,-apple-system,"Segoe UI",sans-serif';const last=LAYERS-1;c.fillText(times(means[last]),Math.min(x(last)-30,W-P.r-40),y(means[last])-6);
 el('series').innerHTML=showHeads.map(h=>`<span><span class="sw" style="background:var(--s${h+1})"></span>Head ${h}</span>`).join('')+`<span><span class="sw" style="background:var(--ink);height:4px"></span>Average of heads (${S.mode==='imagenet'?'pretrained mean/std':'RGB/255'})</span><span><span class="sw dash"></span>Average, other input scaling</span>`;
 const tb=el('sinkTable');tb.innerHTML='<tr><th>Block</th><th class="n">Average</th>'+[0,1,2,3,4,5].map(h=>`<th class="n">Head ${h}</th>`).join('')+'<th class="n">Other input avg</th></tr>'+data.map((r,L)=>`<tr><td>${L+1}</td><td class="n">${times(means[L])}</td>${r.map(v=>`<td class="n">${times(v)}</td>`).join('')}<td class="n">${times(omeans[L])}</td></tr>`).join('');}
function bindChart(){const cv=el('chart'),tip=el('ctip');const near=e=>{if(!chartGeom)return null;const r=cv.getBoundingClientRect(),px=e.clientX-r.left;let best=0,bd=1e9;for(let L=0;L<LAYERS;L++){const d=Math.abs(chartGeom.x(L)-px);if(d<bd){bd=d;best=L;}}return best;};
 cv.onmousemove=e=>{const L=near(e);if(L===null)return;const g=chartGeom,r=cv.getBoundingClientRect();tip.innerHTML=`Block ${L+1}: average ${times(g.means[L])} · heads ${g.data[L].map(times).join(', ')}`;tip.style.display='block';tip.style.left=Math.min(Math.max(g.x(L),140),r.width-140)+'px';tip.style.top=g.y(g.means[L])+'px';};
 cv.onmouseleave=()=>{tip.style.display='none';};
 cv.onclick=e=>{const L=near(e);if(L===null)return;S.layer=L;if(S.view!=='cls'&&S.view!=='sink')S.view='sink';syncControls();draw();};
 window.addEventListener('resize',()=>drawChart());}

// ---------- normalization + checks ----------
function normTable(){const modes=report.modes||{},a=modes.imagenet||{},b=modes.unit||{},cmp=report.comparison||{},L=S.layer;
 const sinkAt=mode=>{if(!hasLayers)return NaN;const x=arrays[mode+'_layer_patch_to_cls'];let s=0;for(let h=0;h<H;h++)s+=x[L*H+h];return s/H/EVEN;};
 const row=(label,x,y,f)=>`<tr><td>${label}</td><td class="n">${f(x)}</td><td class="n">${f(y)}</td></tr>`;
 const rng=m=>Number.isFinite(m.input_min)?`${m.input_min.toFixed(2)} to ${m.input_max.toFixed(2)}`:'n/a';
 el('normTable').innerHTML=`<tr><th>Measure</th><th class="n">Pretrained mean/std</th><th class="n">RGB/255 only</th></tr>`+
  `<tr><td>Input value range</td><td class="n">${rng(a)}</td><td class="n">${rng(b)}</td></tr>`+
  row('Average patch descriptor length',a.patch_norm_mean,b.patch_norm_mean,f3)+
  row(`Average attention entropy (block ${inspected+1})`,a.attention_entropy_mean,b.attention_entropy_mean,f3)+
  row(`Pull toward CLS (block ${L+1})`,sinkAt('imagenet'),sinkAt('unit'),times);
 const same=cmp.same_location_cosine_mean;
 el('normText').innerHTML=Number.isFinite(same)?`The same patch keeps a cosine similarity of <span class="num">${f3(same)}</span> on average between the two inputs (1 = unchanged), and the look-alike map changes by <span class="num">${f3(cmp.cosine_matrix_mean_absolute_change)}</span> on average. Similar, not identical; whether it matters must be decided by a downstream evaluation.`:'';
 const checks=[];for(const [name,m] of [['Pretrained mean/std',a],['RGB/255 only',b]]){if(m.attention_rows_sum_to_one)checks.push(`${name}: every attention row sums to 1 across 257 tokens`);if(m.finite)checks.push(`${name}: all outputs are finite numbers`);if(Number.isFinite(m.repeat_max_abs_error))checks.push(`${name}: running the model twice gives ${m.repeat_max_abs_error===0?'identical outputs':'outputs within '+m.repeat_max_abs_error.toExponential(1)}`);}
 if(report.checks_passed)checks.push('Saved arrays reload bit-for-bit (SHA-256 recorded in report.json)');
 el('checks').innerHTML=checks.map(t=>`<li><span class="ok" aria-hidden="true">✓</span>${t}</li>`).join('')||'<li class="muted">No checks recorded.</li>';}

// ---------- start ----------
buildSteps();buildControls();bindScan();bindMatrix();bindChart();
photo.onload=()=>{const c=document.createElement('canvas');c.width=224;c.height=224;const g=c.getContext('2d');g.drawImage(photo,0,0);const d=g.getImageData(0,0,224,224).data;brightness=new Float64Array(N);
 for(let y=0;y<224;y++)for(let x=0;x<224;x++){const i=(y*224+x)*4;brightness[Math.floor(y/14)*16+Math.floor(x/14)]+=d[i];}S.q=autoQuery();goStep(0,false);};
photo.src='data:image/png;base64,'+payload.image;
</script></body></html>'''
