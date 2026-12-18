"""Build presentation/sunum.html: a self-contained slide viewer from src/ (deck.css + slides/*.html).
Images referenced as /_blob/<id> are replaced by base64 data from presentation/img."""
import base64, json, re
from pathlib import Path

HERE = Path(__file__).parent
SRC, IMG = HERE / "src", HERE / "img"
BLOBS = {
    "f7198660432aa6706b30f2b070b954eb": "qgis.jpg",
    "b538b82f4229bf58b6dba75a2e4ddcac": "listings_map.png",
    "21bab488ddfd5e5691f87c49d0163ec4": "lisa.png",
    "0e8b4831e68b0459c14386a424fb398a": "shap.png",
    "0189462a5d4a72f1258f205bfddb2374": "value_index.png",
    "4e93e6fcc738fe879dc646150516e972": "obs_pred.png",
    "8e8725dcdb6b7e4620f0c2940c67d080": "zoning_medians.png",
    "85626f2439b5fc53b40ad51763fd471a": "app_home.jpg",
    "4940b3be8733aa188b4b99da6e72b5b4": "app_scenario.jpg",
    "7c3a1f0e9d2b4c5a8e6f1a2b3c4d5e01": "kemence.png",
    "7c3a1f0e9d2b4c5a8e6f1a2b3c4d5e02": "cay_bardagi.png",
    "7c3a1f0e9d2b4c5a8e6f1a2b3c4d5e03": "cay_kiz.png",
    "7c3a1f0e9d2b4c5a8e6f1a2b3c4d5e04": "cay_hasadi.jpg",
}


def data_uri(name):
    mime = "image/jpeg" if name.endswith(".jpg") else "image/png"
    return f"data:{mime};base64," + base64.b64encode((IMG / name).read_bytes()).decode()


def build():
    deck = json.loads((SRC / "deck.json").read_text(encoding="utf-8"))
    css = (SRC / "deck.css").read_text(encoding="utf-8")
    slides = []
    for sid in deck["order"]:
        html = (SRC / "slides" / f"{sid}.html").read_text(encoding="utf-8")
        html = re.sub(r"/_blob/([0-9a-f]+)", lambda m: data_uri(BLOBS[m.group(1)]), html)
        slides.append(html)
    fonts = "".join(f'<link rel="stylesheet" href="{f["href"]}">' for f in deck["faces"].values())
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>{deck['title']}</title>{fonts}
<style>{css}
html,body{{margin:0;height:100%;background:#efe6cc;overflow:hidden}}
#stage{{position:absolute;left:50%;top:50%;width:1920px;height:1080px;transform-origin:0 0}}
#stage>section{{position:absolute;inset:0;width:1920px;height:1080px;visibility:hidden;opacity:0;transition:opacity .35s}}
#stage>section.on{{visibility:visible;opacity:1}}
#stage>section aside{{display:none}}
#bar{{position:fixed;bottom:10px;left:50%;transform:translateX(-50%);display:flex;gap:8px;align-items:center;
 font:600 14px Nunito,sans-serif;color:#3b3220;background:#fdf3d2;border-radius:999px;padding:6px 10px;
 box-shadow:0 2px 8px rgba(0,0,0,.25);opacity:.35;transition:opacity .2s}}
#bar:hover{{opacity:1}}
#bar button{{border:0;background:#f2cf68;color:#3b3220;border-radius:999px;padding:6px 14px;font:700 14px Nunito,sans-serif;cursor:pointer}}
#notes{{display:none;position:fixed;left:0;right:0;bottom:0;max-height:30%;overflow:auto;background:#fffaea;
 border-top:3px solid #d4a22c;padding:14px 24px 56px;font:16px/1.5 Nunito,sans-serif;color:#3b3220}}
body.shownotes #notes{{display:block}}
</style></head><body>
<div id="stage">{''.join(slides)}</div>
<div id="notes"></div>
<div id="bar"><button id="prev" title="Previous (←)">‹</button><span id="pos"></span>
<button id="next" title="Next (→)">›</button><button id="nt" title="Speaker notes (N)">Notes</button>
<button id="fs" title="Full screen (F)">⛶</button></div>
<script>
const S=[...document.querySelectorAll('#stage>section')],stage=document.getElementById('stage');
let i=Math.max(0,Math.min(S.length-1,(parseInt(location.hash.slice(1))||1)-1));
function fit(){{const k=Math.min(innerWidth/1920,innerHeight/1080);
 stage.style.transform=`scale(${{k}}) translate(-50%,-50%)`;}}
function show(n){{i=Math.max(0,Math.min(S.length-1,n));S.forEach((s,j)=>s.classList.toggle('on',j===i));
 document.getElementById('pos').textContent=(i+1)+' / '+S.length;history.replaceState(null,'','#'+(i+1));
 const a=S[i].querySelector('aside');document.getElementById('notes').textContent=a?a.textContent:'';}}
document.getElementById('prev').onclick=()=>show(i-1);document.getElementById('next').onclick=()=>show(i+1);
document.getElementById('nt').onclick=()=>document.body.classList.toggle('shownotes');
document.getElementById('fs').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
addEventListener('keydown',e=>{{if(['ArrowRight','PageDown',' '].includes(e.key))show(i+1);
 else if(['ArrowLeft','PageUp'].includes(e.key))show(i-1);else if(e.key==='Home')show(0);else if(e.key==='End')show(S.length-1);
 else if(e.key==='n'||e.key==='N')document.body.classList.toggle('shownotes');
 else if(e.key==='f'||e.key==='F')document.getElementById('fs').click();}});
stage.addEventListener('click',e=>{{if(e.clientX>innerWidth/2)show(i+1);else show(i-1);}});
addEventListener('resize',fit);fit();show(i);
</script></body></html>"""
    out = HERE / "sunum.html"
    out.write_text(page, encoding="utf-8")
    return out


if __name__ == "__main__":
    p = build()
    print(p, round(p.stat().st_size / 1e6, 1), "MB")
