"""Small monitor page for the profile -> image training run.

Reads the trainer's log on every request; never touches the run itself.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/profile_image/monitor.py [--port 8771]
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import sys
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "data/logs/profile_image_train.log"
PID = ROOT / "data/logs/profile_image_train.pid"
RUN = ROOT / "data/experiments/profile_image/run"
SAMPLES = RUN / "samples"

STEP = re.compile(
    r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) step (\d+) \(shuffled (\d+)\) loss ([\d.eE+-]+|nan|inf) / ([\d.eE+-]+|nan|inf) "
    r"([\d.]+) steps/s \((\d+) img/s\) mem ([\d.]+) GB.*?([\d.]+) h used, ([\d.]+) h left \(~(\d+) more steps\)"
    r"(?:; val ([\d.eE+-]+) / ([\d.eE+-]+))?"
)
DATA = re.compile(r"(\d+) train crops of (\d+) characters")
EVENT = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (stopped|device|data refreshed|restored|.*fail).*", re.I)


def alive() -> bool:
    try:
        os.kill(int(PID.read_text().strip()), 0)
        return True
    except Exception:
        return False


def state() -> dict:
    steps, events, crops, chars = [], [], None, None
    if LOG.exists():
        for line in LOG.read_text(errors="replace").splitlines():
            m = STEP.match(line)
            if m:
                g = m.groups()
                steps.append({
                    "t": g[0], "step": int(g[1]), "sstep": int(g[2]),
                    "loss": float(g[3]), "sloss": float(g[4]),
                    "sps": float(g[5]), "ips": int(g[6]), "mem": float(g[7]),
                    "used": float(g[8]), "left": float(g[9]), "more": int(g[10]),
                    "val": float(g[11]) if g[11] else None,
                    "sval": float(g[12]) if g[12] else None,
                })
                continue
            d = DATA.search(line)
            if d:
                crops, chars = int(d.group(1)), int(d.group(2))
            e = EVENT.match(line)
            if e:
                events.append(line[:140])
    out = {"now": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "alive": alive(),
           "stop_file": (RUN / "STOP").exists(), "steps": steps, "events": events[-6:],
           "crops": crops, "chars": chars, "sheets": []}
    if steps:
        last = steps[-1]
        t = datetime.strptime(last["t"], "%Y-%m-%d %H:%M:%S")
        out["log_age_s"] = (datetime.now() - t).total_seconds()
        out["eta"] = (t + timedelta(hours=last["left"])).strftime("%a %b %-d, %H:%M")
    if SAMPLES.exists():
        for kind in ("main", "shuffled"):
            files = sorted(SAMPLES.glob(f"{kind}_step*.png"))
            if files:
                f = files[-1]
                out["sheets"].append({"kind": kind, "name": f.name,
                                      "time": datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")})
    return out


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Profile → image training</title>
<style>
:root{--bg:#fafaf8;--fg:#1c1c1a;--mut:#6b6b66;--card:#fff;--line:#e3e3de;--a:#2563eb;--b:#d97706;--ok:#15803d;--bad:#b91c1c}
@media(prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ececea;--mut:#9a9a94;--card:#1f1f1e;--line:#333330;--a:#6ea8fe;--b:#f0a94a;--ok:#4ade80;--bad:#f87171}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 -apple-system,system-ui,sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 20px 60px}
h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:0 0 8px}
.mut{color:var(--mut);font-size:13px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:18px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tile b{display:block;font-size:24px;font-variant-numeric:tabular-nums;margin-top:2px}
.tile span{color:var(--mut);font-size:12.5px}
.bar{height:8px;border-radius:4px;background:var(--line);overflow:hidden;margin-top:10px}.bar i{display:block;height:100%;background:var(--a)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:12px}
svg{width:100%;height:auto;display:block}svg text{fill:var(--mut);font-size:11px}
.leg{font-size:12.5px;color:var(--mut);margin-top:6px}.leg i{display:inline-block;width:14px;height:3px;vertical-align:middle;margin:0 5px 0 12px}
.ok{color:var(--ok)}.bad{color:var(--bad)}
img{max-width:100%;border-radius:6px;border:1px solid var(--line)}
pre{margin:0;font-size:12px;white-space:pre-wrap;color:var(--mut)}
.note{margin:12px 0}
</style></head><body><main>
<div style="margin-bottom:10px;font-size:14px"><a href="/" style="color:var(--fg);font-weight:600;text-decoration:none;border-bottom:2px solid var(--a);margin-right:16px">Generator training</a><a href="http://127.0.0.1:8772/" style="color:var(--mut);text-decoration:none">Picture → profile (upload)</a></div>
<h1>Profile → image training</h1>
<div class="mut" id="upd">loading…</div>
<div class="tiles" id="tiles"></div>
<div class="card note mut">A picture generator has no accuracy. The measure it trains on is the loss (lower is better):
<b>train</b> is the average over the last 200 steps on training pictures, <b>held-out</b> is the same loss on 512 validation
pictures from franchises it never trains on (every 2,000 steps). The test franchises are not scored during training; they are
used in the read-out afterwards. Whether the profile steers the picture is shown by the gap between the main model and the
shuffled-profile model, and by the sample sheets below.</div>
<div class="grid">
<div class="card"><h2>Main model (real profiles)</h2><div id="c1"></div><div class="leg"><i style="background:var(--a)"></i>train<i style="background:var(--b)"></i>held-out</div></div>
<div class="card"><h2>Reference (shuffled profiles)</h2><div id="c2"></div><div class="leg"><i style="background:var(--a)"></i>train<i style="background:var(--b)"></i>held-out</div></div>
<div class="card"><h2>Held-out loss: main vs shuffled, by pictures seen</h2><div id="c3"></div><div class="leg"><i style="background:var(--a)"></i>main<i style="background:var(--b)"></i>shuffled</div></div>
<div class="card"><h2>Speed (steps per second)</h2><div id="c4"></div></div>
</div>
<div class="card" style="margin-top:12px"><h2>Recent events</h2><pre id="ev"></pre></div>
<div class="card" style="margin-top:12px"><h2>Female / male control <span class="mut">added 2026-12-01, no retraining</span></h2>
<div class="mut" style="margin-bottom:8px">The generator always received female / male as an input, but followed it only loosely. Sampling now amplifies that input
(a second guidance term), like it does for the profile. Test at step 20,000, neutral profile, same starting noise in each column: rows 1–2 without
(female, male), rows 3–4 at strength 1.5, rows 5–6 at strength 3. The sample sheets below use strength 2 on their guided rows (the lower half, "w3")
from step 24,207 on; the upper half ("w1") stays unguided for comparison.</div><img src="extra/pres_guidance_test.png" onerror="this.parentNode.style.display='none'"></div>
<div id="sheets"></div>
<script>
const $=id=>document.getElementById(id);
function chart(el,series,opt={}){
  const W=520,H=250,L=46,R=10,T=10,B=28;
  const pts=series.flatMap(s=>s.p);if(!pts.length){el.innerHTML='<div class="mut">no data yet</div>';return}
  let x0=Math.min(...pts.map(p=>p[0])),x1=Math.max(...pts.map(p=>p[0]));if(x1===x0)x1=x0+1;
  let ys=pts.map(p=>p[1]).sort((a,b)=>a-b);
  let y0=ys[0],y1=opt.clip?ys[Math.floor(ys.length*0.97)]:ys[ys.length-1];
  const pad=(y1-y0)*0.08||0.01;y0-=pad;y1+=pad;if(opt.zero)y0=0;
  const X=x=>L+(x-x0)/(x1-x0)*(W-L-R),Y=y=>T+(1-(Math.min(y,y1)-y0)/(y1-y0))*(H-T-B);
  let s=`<svg viewBox="0 0 ${W} ${H}">`;
  for(let i=0;i<=4;i++){const y=y0+(y1-y0)*i/4;s+=`<line x1="${L}" x2="${W-R}" y1="${Y(y)}" y2="${Y(y)}" stroke="var(--line)"/><text x="${L-6}" y="${Y(y)+4}" text-anchor="end">${y.toFixed(opt.dec??3)}</text>`}
  for(let i=0;i<=4;i++){const x=x0+(x1-x0)*i/4;s+=`<text x="${X(x)}" y="${H-8}" text-anchor="middle">${x>=1000?(x/1000).toFixed(x1>=20000?0:1)+'k':x.toFixed(0)}</text>`}
  for(const q of series){if(!q.p.length)continue;
    s+=`<polyline fill="none" stroke="${q.c}" stroke-width="1.8" points="${q.p.map(p=>X(p[0]).toFixed(1)+','+Y(p[1]).toFixed(1)).join(' ')}"/>`;
    if(q.dots)for(const p of q.p)s+=`<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="2.6" fill="${q.c}"/>`}
  el.innerHTML=s+'</svg><div class="mut" style="text-align:center">'+(opt.xl||'steps')+'</div>';
}
function tile(l,v,sub,extra=''){return `<div class="card tile"><span>${l}</span><b>${v}</b><span>${sub||''}</span>${extra}</div>`}
function hm(h){const m=Math.round(h*60);return Math.floor(m/60)+' h '+String(m%60).padStart(2,'0')+' min'}
async function tick(){
  let d;try{d=await (await fetch('data')).json()}catch(e){$('upd').innerHTML='<span class="bad">monitor not reachable</span>';return}
  const S=d.steps,l=S[S.length-1];
  if(!l){$('upd').textContent='no steps logged yet';return}
  const stale=d.log_age_s>600;
  const st=!d.alive?'<span class="bad">not running</span>':stale?'<span class="bad">running, but no log line for '+Math.round(d.log_age_s/60)+' min</span>':'<span class="ok">running</span>';
  $('upd').innerHTML=`Last log line ${l.t} · page refreshed ${d.now} · ${st}${d.stop_file?' · stop requested':''}`;
  const left=d.alive?Math.max(0,l.left-(stale?0:d.log_age_s/3600)):l.left,frac=l.used/(l.used+l.left);
  const lv=[...S].reverse().find(r=>r.val!=null);
  $('tiles').innerHTML=
    tile('Remaining',hm(left),d.alive?'ends about '+d.eta:'paused; time is kept',`<div class="bar"><i style="width:${(frac*100).toFixed(1)}%"></i></div>`)+
    tile('Step',l.step.toLocaleString(),'of about '+(l.step+l.more).toLocaleString()+' · shuffled '+l.sstep.toLocaleString())+
    tile('Train loss',l.loss.toFixed(4),'shuffled '+l.sloss.toFixed(4))+
    tile('Held-out loss',lv?lv.val.toFixed(4):'–',lv?'shuffled '+lv.sval.toFixed(4)+' · step '+lv.step.toLocaleString():'')+
    tile('Speed',l.sps.toFixed(2)+' /s',l.ips+' pictures/s · '+l.mem+' GB')+
    tile('Training pictures',(d.crops||0).toLocaleString(),(d.chars||0).toLocaleString()+' characters');
  const A='var(--a)',B='var(--b)',V=S.filter(r=>r.val!=null);
  chart($('c1'),[{c:A,p:S.map(r=>[r.step,r.loss])},{c:B,dots:1,p:V.map(r=>[r.step,r.val])}],{clip:1});
  chart($('c2'),[{c:A,p:S.map(r=>[r.sstep,r.sloss])},{c:B,dots:1,p:V.map(r=>[r.sstep,r.sval])}],{clip:1});
  chart($('c3'),[{c:A,dots:1,p:V.map(r=>[r.step*16,r.val])},{c:B,dots:1,p:V.map(r=>[r.sstep*16,r.sval])}],{xl:'pictures seen by that model'});
  chart($('c4'),[{c:A,p:S.map(r=>[r.step,r.sps])}],{zero:1,dec:2});
  $('ev').textContent=d.events.join('\n');
  $('sheets').innerHTML=d.sheets.map(s=>`<div class="card" style="margin-top:12px"><h2>Latest sample sheet: ${s.kind} <span class="mut">${s.name} · ${s.time}</span></h2><img src="sheet/${s.name}"></div>`).join('');
}
tick();setInterval(tick,30000);
</script></main></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, ctype, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            self._send(200, "text/html; charset=utf-8", PAGE.encode())
        elif path == "/data":
            self._send(200, "application/json", json.dumps(state()).encode())
        elif path == "/extra/pres_guidance_test.png" and (RUN.parent / "pres_guidance_test.png").exists():
            self._send(200, "image/png", (RUN.parent / "pres_guidance_test.png").read_bytes())
        elif path.startswith("/sheet/"):
            name = path[len("/sheet/"):]
            f = SAMPLES / name
            if re.fullmatch(r"(main|shuffled)_step\d+\.png", name) and f.exists():
                self._send(200, "image/png", f.read_bytes())
            else:
                self._send(404, "text/plain", b"not found")
        else:
            self._send(404, "text/plain", b"not found")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8771)
    a = ap.parse_args()
    print(f"monitor on http://127.0.0.1:{a.port}/")
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
