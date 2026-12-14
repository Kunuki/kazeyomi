"""Upload page for the image -> profile reader: drop pictures in, get the estimated profile back (reader.py).

Local only (127.0.0.1). Pictures are read in memory and never stored.
  GET  /            the page
  GET  /api/info    model card (scores on held-out franchises) and whether the model is loaded
  POST /api/read    body = the picture file -> {ok, width, height, preview, result} or {ok: false, error}

usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/image_profile/app.py [--port 8772]
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import reader as R  # noqa: E402

MAX_BYTES = 100 * 1024 * 1024
STATE = {"reader": None, "error": None}
READY = threading.Event()


def load() -> None:
    try:
        STATE["reader"] = R.Reader()
    except Exception as e:  # shown on the page
        STATE["error"] = f"The model could not be loaded: {e}"
    READY.set()


def read_picture(data: bytes) -> dict:
    im = R.open_picture(data)
    READY.wait()
    if STATE["error"]:
        return {"ok": False, "error": STATE["error"]}
    res = STATE["reader"].read([im])[0]
    res.pop("outputs", None)
    if min(im.size) < 96:
        res["notes"].append(f"Very small picture ({im.width} × {im.height}); details the model relies on are missing.")
    if max(im.size) / min(im.size) > 3:
        res["notes"].append("Very long or wide picture; the character is small after it is fitted into a square.")
    pv = im.copy()
    pv.thumbnail((720, 720))
    buf = io.BytesIO()
    pv.save(buf, "JPEG", quality=85)
    return {"ok": True, "width": im.width, "height": im.height, "result": res,
            "preview": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}


def info() -> dict:
    card = json.loads((R.WEIGHTS / "reader.json").read_text())
    return {"ready": READY.is_set() and not STATE["error"], "error": STATE["error"],
            **{k: card[k] for k in ("trained", "pictures", "characters", "scores")}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code: int, ctype: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: dict, code: int = 200) -> None:
        self._send(code, "application/json", json.dumps(obj).encode())

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            self._send(200, "text/html; charset=utf-8", PAGE.encode())
        elif path == "/api/info":
            self._json(info())
        else:
            self._send(404, "text/plain", b"not found")

    def do_POST(self):
        if self.path.split("?")[0] != "/api/read":
            return self._send(404, "text/plain", b"not found")
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        if n <= 0:
            return self._json({"ok": False, "error": "The file is empty."})
        if n > MAX_BYTES:
            self.close_connection = True  # the body is not read
            return self._json({"ok": False, "error": f"The file is too large ({n / 1e6:.0f} MB; the limit is {MAX_BYTES // 1024 // 1024} MB)."})
        data = self.rfile.read(n)
        try:
            self._json(read_picture(data))
        except R.PictureError as e:
            self._json({"ok": False, "error": str(e)})
        except Exception as e:
            self._json({"ok": False, "error": f"Reading the picture failed: {type(e).__name__}: {e}"})


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>KazeYomi · picture → profile</title>
<style>
:root{--bg:#f6f5f1;--fg:#1d1c1a;--mut:#6e6c66;--card:#fff;--line:#e4e2dc;--soft:#efeee9;--a:#3b5bdb;--a2:#c2410c;--good:#15803d;--mid:#3b5bdb;--weak:#a8a59c;--warn:#b45309;--warnbg:#fff7e6}
@media(prefers-color-scheme:dark){:root{--bg:#141413;--fg:#ecebe7;--mut:#9b9992;--card:#1d1d1b;--line:#32312e;--soft:#262624;--a:#7c9cff;--a2:#f59e62;--good:#4ade80;--mid:#7c9cff;--weak:#6b6963;--warn:#fbbf24;--warnbg:#2b2413}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14.5px/1.45 -apple-system,system-ui,"Segoe UI",sans-serif}
main{max-width:1240px;margin:0 auto;padding:22px 20px 60px}
h1{font-size:21px;margin:0 0 2px}h2{font-size:15.5px;margin:0}h3{font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--mut);margin:0 0 8px;font-weight:600}
.mut{color:var(--mut);font-size:13px}
#drop{margin-top:14px;border:2px dashed var(--line);border-radius:14px;background:var(--card);padding:26px;text-align:center;cursor:pointer;transition:.15s}
#drop.over{border-color:var(--a);background:var(--soft)}#drop b{font-size:16px}
#status{margin-top:8px}
button{font:inherit;padding:6px 12px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--fg);cursor:pointer}
.res{display:grid;grid-template-columns:minmax(240px,360px) 1fr;gap:18px;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px;margin-top:16px;align-items:start}
@media(max-width:860px){.res{grid-template-columns:1fr}}
.pic{position:sticky;top:12px}.pic .frame{background:var(--soft);border-radius:10px;display:flex;align-items:center;justify-content:center;min-height:160px;overflow:hidden}
.pic img{display:block;max-width:100%;max-height:70vh;width:auto;height:auto;object-fit:contain}
.pic .name{margin-top:8px;font-weight:600;overflow-wrap:anywhere}
.note{margin-top:8px;padding:8px 10px;border-radius:8px;background:var(--warnbg);color:var(--warn);font-size:13px}
.err{color:#dc2626}
.sec{border-top:1px solid var(--line);padding:14px 0 4px}.sec:first-child{border-top:0;padding-top:0}
.lead{font-size:19px;font-weight:650;margin:0 0 2px}.lead span{color:var(--mut);font-weight:400;font-size:14px}
.chips{display:flex;gap:6px;flex-wrap:wrap;margin:6px 0 10px}.chip{padding:2px 9px;border-radius:99px;background:var(--soft);font-size:13px}
.arche{display:grid;grid-template-columns:270px 1fr;gap:14px;align-items:center}@media(max-width:1060px){.arche{grid-template-columns:1fr}}
.bar{display:grid;grid-template-columns:104px 1fr 40px 12px;gap:8px;align-items:center;font-size:13px;margin:3px 0}
.track{position:relative;height:12px;background:var(--soft);border-radius:3px}
.track i{position:absolute;left:0;top:0;bottom:0;border-radius:3px;background:var(--a)}
.track u{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--fg);opacity:.55}
.num{text-align:right;font-variant-numeric:tabular-nums;color:var(--mut)}
.dot{width:8px;height:8px;border-radius:50%}
.facets{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:0 26px}
.fr{display:grid;grid-template-columns:104px 1fr 104px 12px;gap:8px;align-items:center;font-size:13px;margin:3px 0}
.fr span:first-child{text-align:right}.fr .on{font-weight:650}.fr .off{color:var(--mut)}
.fr .track:after{content:"";position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:var(--line)}
.fr.weakrow{opacity:.55}
.gauge{position:relative;height:18px;border-radius:9px;background:linear-gradient(90deg,var(--soft),var(--a2));margin:10px 0 4px}
.gauge b{position:absolute;top:-5px;width:4px;height:28px;border-radius:2px;background:var(--fg);transform:translateX(-2px)}
.gauge u{position:absolute;top:-2px;bottom:-2px;width:2px;background:var(--fg);opacity:.45}
.scale{display:flex;justify-content:space-between;font-size:12px;color:var(--mut)}
.leg{font-size:12.5px;color:var(--mut);margin-top:8px}.leg i{display:inline-block;width:8px;height:8px;border-radius:50%;margin:0 5px 0 12px}
.leg i:first-child{margin-left:0}
.spin{display:inline-block;width:14px;height:14px;border:2px solid var(--line);border-top-color:var(--a);border-radius:50%;animation:s .8s linear infinite;vertical-align:-2px;margin-right:6px}
@keyframes s{to{transform:rotate(360deg)}}
details{margin-top:14px}summary{cursor:pointer;color:var(--mut);font-size:13px}
table{border-collapse:collapse;font-size:13px;margin-top:6px}td,th{padding:3px 12px 3px 0;text-align:left}th{color:var(--mut);font-weight:500}
svg text{font:11px -apple-system,system-ui,sans-serif;fill:var(--mut)}
.arche svg{max-width:100%;height:auto}
.plain .arche{grid-template-columns:430px 1fr}@media(max-width:1180px){.plain .arche{grid-template-columns:1fr}}
.plain .bar{grid-template-columns:140px 1fr 40px 12px}
.top{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;flex-wrap:wrap}
.mode{display:flex;align-items:center;gap:9px;font-size:13px;color:var(--mut);cursor:pointer;user-select:none;padding-top:3px}
.mode .cur{color:var(--fg);font-weight:600}
.mode input{appearance:none;-webkit-appearance:none;width:44px;height:24px;border-radius:12px;background:var(--soft);border:1px solid var(--line);position:relative;margin:0;cursor:pointer;transition:.15s;flex:none}
.mode input:before{content:"";position:absolute;top:2px;left:2px;width:18px;height:18px;border-radius:50%;background:var(--a);transition:.15s}
.mode input:checked:before{transform:translateX(20px)}
.mode input:focus-visible{outline:2px solid var(--a);outline-offset:2px}
</style></head><body><main>
<div class="top"><div><h1>Picture → profile</h1>
<div class="mut" id="intro"></div></div>
<label class="mode" title="Switch between the anime fan terms and plain-English wording"><span id="mA">Anime terms</span>
<input id="mode" type="checkbox" role="switch" aria-label="Plain English wording"><span id="mP">Plain English</span></label></div>
<div id="drop"><b>Drop pictures here</b>, click to choose, or paste from the clipboard<div class="mut">PNG, JPEG, WebP, GIF, BMP, TIFF, AVIF · any size up to 100 MB · pictures are not stored</div>
<input id="file" type="file" accept="image/*" multiple hidden></div>
<div id="status" class="mut"></div>
<div id="out"></div>
<details id="about"><summary>How reliable is this?</summary><div id="aboutbody" class="mut" style="margin-top:6px"></div></details>
<script>
const $=id=>document.getElementById(id),esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const f2=x=>x.toFixed(2),pct=x=>Math.round(100*x);
const relCol=r=>r==null?'var(--weak)':r>=0.75?'var(--good)':r>=0.65?'var(--mid)':'var(--weak)';
const relTxt=r=>r==null?'reliability not measured (too few characters with this trait)':(r>=0.75?'reads well from a picture':r>=0.65?'partly readable from a picture':'hard to read from a picture')+' (accuracy '+f2(r)+', 0.50 = guessing)';
const rankTxt=r=>r>=0.5?'higher than '+pct(r)+'% of pictures':'lower than '+pct(1-r)+'% of pictures';
let plain=false;try{plain=localStorage.getItem('wording')==='plain'}catch(e){}
// plain-English wording per dere type: [name, what it means] (after the definitions in the results database)
const PLAIN={dere_tsundere:['Prickly softie','harsh and closed on the surface, warm underneath'],
  dere_yandere:['Obsessive lover','devoted love that turns possessive and cruel'],
  dere_kuudere:['Cool and aloof','calm, stoic and closed-off'],
  dere_dandere:['Shy and quiet','quiet out of nervousness'],
  dere_deredere:['Sweetheart','openly sweet, affectionate and cheerful with everyone'],
  dere_bakadere:['Lovable airhead','not the sharpest, but cheerful and endearing'],
  dere_himedere:['Spoiled princess','expects to be treated like royalty'],
  dere_kamidere:['God complex','proud, domineering and sure of being superior'],
  dere_sadodere:['Playful tormentor','enjoys teasing and tormenting the one they like'],
  dere_undere:['Yes-person','goes along with whatever the loved one wants'],
  dere_genki:['Ball of energy','high-energy, loud and cheerful'],
  dere_oujidere_ojou:['Refined noble','proud, composed, upper-class bearing'],
  dere_ponkotsu:['Lovable klutz','clumsy, accident-prone, needs looking after'],
  dere_mesugaki:['Smug brat','bratty and teasing, playfully looks down on you'],
  dere_tennen:['Oddball free spirit','carefree, lives by their own odd logic'],
  dere_chuunibyou:['Dramatic daydreamer','acts as if they had hidden powers or a secret persona']};
const POLE={'Otaku':'Geeky fan'};
const nm=a=>plain&&PLAIN[a.key]?PLAIN[a.key][0]:a.name,pole=s=>plain&&POLE[s]||s;
const tipName=a=>plain&&PLAIN[a.key]?PLAIN[a.key][0]+' ('+a.name+'; '+PLAIN[a.key][1]+')':a.name;
function radar(A){const types=[...A].sort((a,b)=>a.key<b.key?-1:1),n=types.length,R=92,cx=135,cy=120,mx=Math.max(0.5,...A.map(a=>a.score));
  const pt=(i,v)=>{const t=-Math.PI/2+2*Math.PI*i/n,r=R*Math.min(1,v/mx);return[cx+r*Math.cos(t),cy+r*Math.sin(t)]};
  let g=plain?`<svg viewBox="-80 -12 430 264" width="430" height="264" role="img" aria-label="Radar chart of the character type estimates">`
    :`<svg viewBox="0 0 270 240" width="270" height="240" role="img" aria-label="Radar chart of the dere type estimates">`;
  for(const f of[.25,.5,.75,1])g+=`<polygon fill="none" stroke="var(--line)" points="${types.map((_,i)=>pt(i,mx*f).map(x=>x.toFixed(1)).join(',')).join(' ')}"/>`;
  types.forEach((a,i)=>{const[x,y]=pt(i,mx*1.16);const c=Math.cos(-Math.PI/2+2*Math.PI*i/n),anc=!plain||Math.abs(c)<0.2?'middle':c>0?'start':'end';
    g+=`<text x="${x.toFixed(1)}" y="${(y+3+(plain&&anc=='middle'?(y<cy?-10:10):0)).toFixed(1)}" text-anchor="${anc}">${esc(nm(a).split('/')[0])}</text>`});
  g+=`<polygon fill="none" stroke="var(--fg)" stroke-opacity=".45" stroke-dasharray="3 3" points="${types.map((a,i)=>pt(i,a.typical).map(x=>x.toFixed(1)).join(',')).join(' ')}"/>`;
  g+=`<polygon fill="var(--a)" fill-opacity=".22" stroke="var(--a)" stroke-width="1.6" points="${types.map((a,i)=>pt(i,a.score).map(x=>x.toFixed(1)).join(',')).join(' ')}"/>`;
  return g+'</svg>'}
function render(r){
  const A=r.archetypes,P=r.personality,L=r.loli,mx=Math.max(0.5,...A.map(a=>a.score));
  const raw=[...A].sort((a,b)=>b.score-a.score)[0];
  let h=`<div class="sec"><h3>${plain?'Character types':'Archetypes (dere types)'}</h3><div class="lead">${esc(nm(A[0]))} <span>then ${esc(nm(A[1]))}, ${esc(nm(A[2]))}</span></div>
  <div class="mut" style="margin-bottom:8px">${plain?A.slice(0,3).map(a=>'<b>'+esc(nm(a))+'</b>: '+esc(PLAIN[a.key][1])+' (anime term: '+esc(a.name)+')').join(' · ')+'.<br>':''}
  Ordered by how much each type stands out against the typical picture (${esc(nm(A[0]))}: ${rankTxt(A[0].rank)}).
  ${raw.key===A[0].key?'It also has the highest score.':'The highest score itself goes to '+esc(nm(raw))+' ('+f2(raw.score)+'), which is common in general.'}</div>
  <div class="arche">${radar(A)}<div>${A.map(a=>`<div class="bar" title="${esc(tipName(a))}: ${f2(a.score)} · typical ${f2(a.typical)} · ${rankTxt(a.rank)} · ${relTxt(a.reliability)}"><span>${esc(nm(a))}</span>
    <div class="track"><i style="width:${(100*a.score/mx).toFixed(1)}%"></i><u style="left:${(100*a.typical/mx).toFixed(1)}%"></u></div><span class="num">${f2(a.score)}</span><span class="dot" style="background:${relCol(a.reliability)}"></span></div>`).join('')}</div></div></div>`;
  const strong=P.filter(f=>Math.abs(f.rank-0.5)>=0.3&&f.reliability!=null&&f.reliability>=0.65).slice(0,6);
  const S=0.5,pos=v=>50+50*Math.max(-1,Math.min(1,v/S));
  h+=`<div class="sec"><h3>Personality</h3><div class="lead">${strong.length?strong.slice(0,3).map(f=>esc(pole(f.leans))).join(' · '):'Nothing pronounced'} ${strong.length>3?'<span>also '+strong.slice(3).map(f=>esc(pole(f.leans))).join(', ')+'</span>':''}</div>
  <div class="mut" style="margin-bottom:8px">Each row is one trait with its two poles; the bar shows which way the picture leans. Most distinctive first.</div>
  <div class="facets">${P.map(f=>{const a=pos(f.value),weak=f.reliability!=null&&f.reliability<0.65,hi=f.rank>=0.8,lo=f.rank<=0.2;
    return `<div class="fr${weak?' weakrow':''}" title="${esc(pole(f.low))} ${f2(f.low_score)} ↔ ${esc(pole(f.high))} ${f2(f.high_score)} · leans ${esc(pole(f.leans))}: ${rankTxt(f.rank)} · ${relTxt(f.reliability)}">
    <span class="${lo?'on':'off'}">${esc(pole(f.low))}</span><div class="track"><i style="left:${Math.min(50,a).toFixed(1)}%;width:${Math.abs(a-50).toFixed(1)}%;background:${f.value>=0?'var(--a)':'var(--a2)'}"></i><u style="left:${pos(f.typical).toFixed(1)}%"></u></div>
    <span class="${hi?'on':'off'}">${esc(pole(f.high))}</span><span class="dot" style="background:${relCol(f.reliability)}"></span></div>`}).join('')}</div></div>`;
  const word=L.p>=0.8?'High':L.p<0.2?'Low':'In between';
  h+=`<div class="sec"><h3>${plain?'Childlike design':'Loli scale'}</h3><div class="lead">${f2(L.p)} <span>${word} · ${rankTxt(L.rank)}</span></div>
  <div class="gauge" title="${relTxt(L.reliability)}"><u style="left:${(100*L.typical).toFixed(1)}%"></u><b style="left:${(100*L.p).toFixed(1)}%"></b></div>
  <div class="scale"><span>${plain?'0 · not drawn childlike':'0 · not loli / shota-like'}</span><span>${plain?'1 · drawn with a childlike look':'1 · loli / shota-like design'}</span></div>
  ${plain?'<div class="mut" style="margin-top:4px">How childlike the character is drawn (anime terms: loli / shota). About the drawing style only, not the character\'s age.</div>':''}</div>
  <div class="leg"><i style="background:var(--good)"></i>reads well from a picture<i style="background:var(--mid)"></i>partly<i style="background:var(--weak)"></i>hard to read or not measured
  · thin line = the typical picture · hover a row for the numbers</div>`;
  return h}
let queue=[],busy=false,count=0;
function add(files){for(const f of files){const id='r'+(++count),url=URL.createObjectURL(f);
  const el=document.createElement('div');el.className='res';el.id=id;
  el.innerHTML=`<div class="pic"><div class="frame"><img alt=""></div><div class="name">${esc(f.name||'pasted picture')}</div><div class="mut meta">${(f.size/1e6).toFixed(f.size<1e6?2:1)} MB</div><div class="notes"></div></div>
  <div class="body"><span class="spin"></span><span class="mut">waiting…</span></div>`;
  const img=el.querySelector('img');img.onerror=()=>{img.dataset.failed=1;if(img.dataset.fallback){img.onerror=null;img.src=img.dataset.fallback}};img.src=url;
  $('out').prepend(el);queue.push({f,el})}
  pump()}
async function pump(){if(busy)return;const job=queue.shift();if(!job){$('status').textContent='';return}
  busy=true;const{f,el}=job,body=el.querySelector('.body');
  $('status').innerHTML=`<span class="spin"></span>Reading ${esc(f.name||'picture')}`+(queue.length?` · ${queue.length} more waiting`:'');
  body.innerHTML='<span class="spin"></span><span class="mut">reading the picture…</span>';
  try{
    if(f.size>100*1024*1024)throw new Error(`The file is too large (${(f.size/1e6).toFixed(0)} MB; the limit is 100 MB).`);
    const resp=await fetch('/api/read',{method:'POST',body:f,headers:{'Content-Type':'application/octet-stream'}});
    const d=await resp.json();if(!d.ok)throw new Error(d.error);
    const img=el.querySelector('img');img.dataset.fallback=d.preview;if(img.dataset.failed||!img.naturalWidth&&img.complete){img.onerror=null;img.src=d.preview}
    el.querySelector('.meta').textContent=`${d.width.toLocaleString()} × ${d.height.toLocaleString()} px · ${(f.size/1e6).toFixed(f.size<1e6?2:1)} MB`;
    el.querySelector('.notes').innerHTML=d.result.notes.map(n=>`<div class="note">${esc(n)}</div>`).join('');
    el._res=d.result;body.innerHTML=render(d.result)
  }catch(e){body.innerHTML=`<div class="err"><b>Could not read this file.</b><br>${esc(e.message||e)}</div>`;el.querySelector('.frame').style.display='none'}
  busy=false;pump()}
const drop=$('drop');
drop.onclick=()=>$('file').click();$('file').onchange=e=>{add([...e.target.files]);e.target.value=''};
for(const ev of['dragenter','dragover'])addEventListener(ev,e=>{e.preventDefault();drop.classList.add('over')});
for(const ev of['dragleave','drop'])addEventListener(ev,e=>{e.preventDefault();drop.classList.remove('over')});
addEventListener('drop',e=>{const fs=[...e.dataTransfer.files];if(fs.length)add(fs)});
addEventListener('paste',e=>{const fs=[...e.clipboardData.items].filter(i=>i.kind==='file').map(i=>i.getAsFile()).filter(Boolean);if(fs.length)add(fs)});
async function about(){let d;try{d=await(await fetch('/api/info')).json()}catch(e){return}
  if(d.error){$('status').innerHTML='<span class="err">'+esc(d.error)+'</span>';return}
  if(!d.ready&&!queue.length&&!busy){$('status').innerHTML='<span class="spin"></span>Loading the model… you can already add pictures';setTimeout(about,1500)}else if(!busy&&!queue.length)$('status').textContent='';
  INFO=d;aboutText()}
let INFO=null;
function aboutText(){const d=INFO;if(!d)return;
  const s=d.scores;$('aboutbody').innerHTML=`Trained ${d.trained} on ${d.pictures.train.toLocaleString()} pictures of ${d.characters.train.toLocaleString()} characters; targets are KazeYomi's locked results for each character.
  Scores below are for ${d.characters.test.toLocaleString()} characters from franchises the model never saw, from one picture each (0.50 = guessing, 1.00 = always right).
  <table><tr><th>What</th><th>Score</th></tr>
  <tr><td>Which pole of a trait the character has</td><td>${f2(s.which_pole_auc)}</td></tr>
  <tr><td>Trait pronounced vs absent</td><td>${f2(s.pronounced_auc)}</td></tr>
  <tr><td>${plain?'Character type':'Dere type'} pronounced vs absent</td><td>${f2(s.dere_auc)}</td></tr>
  <tr><td>The type that stands out most is the character's top type</td><td>${pct(s.top1_standout)}% (among the first three: ${pct(s.top3_standout)}%)</td></tr>
  <tr><td>The type with the highest score is the character's top type</td><td>${pct(s.top1)}% (always guessing the most common type: ${pct(s.top1_guess_most_common)}%)</td></tr>
  <tr><td>${plain?'Childlike design':'Loli scale'} vs hand labels</td><td>${s.loli_vs_reviewer!=null?f2(s.loli_vs_reviewer):'–'}</td></tr></table>
  A picture shows expression and looks, so traits like cheerful, sociable, reserved or cruel read fairly well, while conduct and ability (clever, capable, loyal, diligent) are close to guessing; the dot next to each row says which is which.
  Treat the result as a first impression of the design, not as the character's actual personality.`}
function wording(){document.body.classList.toggle('plain',plain);$('mode').checked=plain;
  $('mA').className=plain?'':'cur';$('mP').className=plain?'cur':'';
  $('intro').textContent=plain?"Upload a picture of one anime character. The model estimates the character's personality type, traits and how childlike the design is from that picture alone."
    :"Upload a picture of one anime character. The model estimates the character's archetypes (dere types), personality and loli scale from that picture alone.";
  for(const el of document.querySelectorAll('.res'))if(el._res)el.querySelector('.body').innerHTML=render(el._res);
  aboutText()}
$('mode').onchange=e=>{plain=e.target.checked;try{localStorage.setItem('wording',plain?'plain':'anime')}catch(_){}wording()};
wording();about();
</script></main></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8772)
    a = ap.parse_args()
    threading.Thread(target=load, daemon=True).start()
    print(f"picture -> profile: http://127.0.0.1:{a.port}/", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
