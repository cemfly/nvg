#!/usr/bin/env python3
"""0.5 ile 0.6'yi ayni ham kayit uzerinde yan yana gosterir (PC'de). Kayit: tools/pi_06.ps1 -Adim kayit

  python tools/kiyas.py olcum/<klasor>/ham.npz        -> yanina kiyas.html (tarayicida oynat, kare kare gez)

Uc hat da ayni kareleri ayni sirayla gorur: fark yalniz yazilimdandir. 0.5'in ekrana bir kare geriden gelmesi (NCS2
is parcacigi) dahil. Sureler PC'nindir, Pi hakkinda bir sey soylemez.
"""
import base64
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nvg import raw  # noqa: E402
from nvg.config import Config  # noqa: E402

PAGE = """<!doctype html><meta charset="utf-8"><title>NVG kıyas</title>
<style>body{margin:0;background:#111;color:#ddd;font:14px system-ui}#s{display:flex;gap:12px;justify-content:center;flex-wrap:wrap;padding:12px}
figure{margin:0;text-align:center}canvas{width:min(30vw,440px);border-radius:50%;background:#000}#k{display:flex;gap:10px;align-items:center;padding:0 16px 12px}
input[type=range]{flex:1}button{font:inherit;padding:6px 14px}</style><div id="s"></div>
<div id="k"><button id="p">Durdur</button><button id="g">&lt;</button><button id="i">&gt;</button><input id="r" type="range" min="0"><span id="t"></span>
<label>hız <select id="h"><option>1<option>0.5<option>0.25</select></label></div><script>
const D=__DATA__,n=D.t.length,s=document.getElementById('s'),r=document.getElementById('r'),t=document.getElementById('t');let i=0,on=true,last=0;
const c=D.hat.map(h=>{const f=document.createElement('figure');f.innerHTML='<canvas width=240 height=240></canvas><figcaption>'+h.ad+'</figcaption>';s.append(f);return f.firstChild.getContext('2d')});
const im=D.hat.map(h=>h.k.map(b=>{const m=new Image();m.src='data:image/jpeg;base64,'+b;return m}));r.max=n-1;
function ciz(){im.forEach((a,j)=>a[i].complete&&c[j].drawImage(a[i],0,0));r.value=i;t.textContent=(i+1)+'/'+n+'  '+D.t[i].toFixed(2)+' sn  '+D.not[i]}
function don(now){const ds=(i?D.t[i]-D.t[i-1]:.066)*1000/document.getElementById('h').value;if(on&&now-last>=ds){last=now;i=(i+1)%n;ciz()}requestAnimationFrame(don)}
function dur(v){on=v;document.getElementById('p').textContent=v?'Durdur':'Oynat'}
document.getElementById('p').onclick=()=>dur(!on);document.getElementById('g').onclick=()=>{dur(false);i=(i+n-1)%n;ciz()};document.getElementById('i').onclick=()=>{dur(false);i=(i+1)%n;ciz()};
r.oninput=()=>{dur(false);i=+r.value;ciz()};onkeydown=e=>{if(e.key==' '){e.preventDefault();dur(!on)}if(e.key=='ArrowLeft')document.getElementById('g').click();if(e.key=='ArrowRight')document.getElementById('i').click()};requestAnimationFrame(don)</script>"""


def old_line(log):
    """0.5: 294K hafizali model, sonuc bir kare geriden"""
    from nvg import memory as M
    from nvg import pipeline as pl
    from nvg.ai import onnx_session
    cfg = Config(raw=True, memory=True)
    s = onnx_session(cfg.path(cfg.memory_model), 4)
    name = s.get_inputs()[0].name
    p = pl.Processor(cfg, log=log, memory=M.MemoryDenoiser(lambda x: s.run(None, {name: x})[0]))
    last, long = [None], [0.0]

    def step(dn, us, gain, dt):
        eg = us * gain
        long[0] = max(eg, .98 * long[0]) if us < 40000 else eg                     # kisa pozlamanin telafisi (nvg/camera.py)
        scale = min(2.0, max(1.0, long[0] / max(eg, 1)))
        out = p.lut_rgb[p.process(np.float32(raw.tone(dn * scale)), dt, scale)].copy()
        back, last[0] = last[0], out
        return (out if back is None else back), f"0.5 {p.mode}"
    return step


def new_line(log, net):
    from nvg.engine import load
    e = load(Config(raw=True, core=True, core_net=Config.core_net if net else "", core_ms=1e9, core_net_ms=1e9), log)
    if e is None or net and e.mode != "net":
        raise RuntimeError("0.6 " + ("agi" if net else "cekirdegi") + " acilamadi")

    def step(dn, us, gain, dt):
        return e.lut_rgb[e.process(dn, us, gain, dt)], f"kayma {e.core.speed:.1f} px" + (f", izleyici emin degil ({e.core.tracker.lost})" if e.core.tracker.lost else "")
    return step


def jpeg(rgb):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb)).save(b, "JPEG", quality=88)
    return base64.b64encode(b.getvalue()).decode()


def compare(path, lines=None, log=print):
    """ham.npz -> kiyas.html; doner: dosya yolu"""
    path = Path(path)
    with np.load(path) as z:
        dn, md = z["dn"], z["md"]
    lines = lines or (("0.5 (bugün Pi'deki)", old_line), ("0.6 ağsız", lambda f: new_line(f, False)), ("0.6 ağlı", lambda f: new_line(f, True)))
    t, out, notes = md[:, 0] - md[0, 0], [], []
    for name, make in lines:
        step, t0, jp, note = make(lambda *_: None), time.perf_counter(), [], []
        for i, x in enumerate(dn):
            rgb, n = step(np.float32(x), md[i, 1], md[i, 2], float(np.clip(t[i] - t[i - 1], 1e-3, 1)) if i else 1 / 15)
            jp.append(jpeg(rgb)), note.append(f"pozlama {md[i, 1] / 1000:.0f} ms, {md[i, 2]:.1f}x, {n}")
        out.append({"ad": name, "k": jp})
        notes = note
        log(f"{name}: {len(dn)} kare, PC'de {1000 * (time.perf_counter() - t0) / len(dn):.1f} ms/kare")
    page = path.with_name("kiyas.html")
    page.write_text(PAGE.replace("__DATA__", json.dumps({"t": [round(float(v), 3) for v in t], "not": notes, "hat": out}, ensure_ascii=False)), encoding="utf-8")
    log(f"yazildi: {page}")
    return page


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    compare(sys.argv[1])
