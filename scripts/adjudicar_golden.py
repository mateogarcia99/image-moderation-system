"""Interfaz local de adjudicación humana del golden set.

Levanta un servidor local (biblioteca estándar, sin dependencias externas) para revisar cada imagen
con el contexto de las etiquetas del sistema actual (silver) y del LLM, y marcarla con dos botones
(infracción / no infracción). Cada decisión se persiste de inmediato en la columna `human_label` de
`golden_set/golden_labels.csv` mediante escritura atómica (archivo temporal + reemplazo).

La cola se restringe a los casos donde el LLM difiere del sistema actual, que son los candidatos a
falso positivo y falso negativo. El proceso puede interrumpirse y retomarse: lo no adjudicado queda
con `human_label` vacío.

Al iniciar se guarda una copia de resguardo del CSV antes de la primera escritura.

Uso:
    python scripts/adjudicar_golden.py   # abre http://127.0.0.1:8000 en el navegador
"""
from __future__ import annotations

import json
import pathlib
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import pandas as pd

# --- Rutas ---
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
GOLDEN = ROOT / "golden_set"
IMG_DIR = GOLDEN / "images"
LABELS_CSV = GOLDEN / "golden_labels.csv"
CAND_CSV = GOLDEN / "candidatos_golden.csv"
BACKUP_CSV = GOLDEN / "golden_labels_preadjudicacion.csv"

HOST, PORT = "127.0.0.1", 8000
HUMAN_COL = "human_label"          # valores: 'infraccion' / 'no_infraccion' / '' (pendiente)

# --- Carga y preparación del dataframe ---
df = pd.read_csv(LABELS_CSV, dtype=str, keep_default_na=False, na_filter=False)

# Contexto silver enriquecido (labels_detected, ocr_text) desde candidatos_golden.csv
if CAND_CSV.exists():
    cand = pd.read_csv(CAND_CSV, dtype=str, keep_default_na=False, na_filter=False)
    cols = [c for c in ["picture_url", "labels_detected", "ocr_text"] if c in cand.columns]
    df = df.merge(cand[cols], on="picture_url", how="left", suffixes=("", "_cand"))

for c in ["labels_detected", "ocr_text"]:
    if c not in df.columns:
        df[c] = ""

if HUMAN_COL not in df.columns:
    df[HUMAN_COL] = ""

# Backup por única vez antes de tocar el CSV
if not BACKUP_CSV.exists():
    df_backup = pd.read_csv(LABELS_CSV, dtype=str, keep_default_na=False, na_filter=False)
    df_backup.to_csv(BACKUP_CSV, index=False)

# Cola = SÓLO los casos donde gold (LLM) difiere de silver (los candidatos a FP/FN reales).
df["_desacuerdo"] = df.get("desacuerdo", "False").astype(str).str.lower().eq("true")
order = df.index[df["_desacuerdo"]].tolist()
_lock = threading.Lock()


def save_csv():
    """Guarda golden_labels.csv de forma atómica, sin columnas auxiliares."""
    out = df.drop(columns=[c for c in ["_desacuerdo"] if c in df.columns])
    tmp = LABELS_CSV.with_suffix(".csv.tmp")
    out.to_csv(tmp, index=False)
    tmp.replace(LABELS_CSV)


def counts():
    total = len(order)  # sólo los desacuerdos (la cola)
    done = int(sum(str(df.loc[i, HUMAN_COL]).strip() != "" for i in order))
    return {"total": total, "done": done, "pending": total - done}


def item_payload(pos: int) -> dict:
    """pos = posición dentro de la cola `order`."""
    pos = max(0, min(pos, len(order) - 1))
    idx = order[pos]
    r = df.loc[idx]
    return {
        "pos": pos,
        "idx": int(idx),
        "img_file": r["img_file"],
        "estrato": r.get("estrato", ""),
        "desacuerdo": bool(r["_desacuerdo"]),
        "silver": {
            "infraction": str(r.get("silver_infraction", "")),
            "labels": r.get("labels_detected", ""),
            "ocr": (r.get("ocr_text", "") or "")[:400],
        },
        "gold": {
            "infraction": str(r.get("llm_has_infraction", "")),
            "subtype": r.get("llm_subtype", ""),
            "confidence": r.get("llm_confidence", ""),
            "badges": r.get("llm_badges", ""),
            "promo_keywords": r.get("llm_promo_keywords", ""),
            "region": r.get("llm_region", ""),
            "reasoning": r.get("llm_analisis", ""),
            "observations": r.get("llm_observaciones", ""),
        },
        "human_label": r.get(HUMAN_COL, ""),
        "counts": counts(),
    }


def first_pending_pos() -> int:
    for p, idx in enumerate(order):
        if str(df.loc[idx, HUMAN_COL]).strip() == "":
            return p
    return 0


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):  # silenciar log ruidoso
        pass

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/":
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif u.path == "/api/item":
            if "pos" in q:
                pos = int(q["pos"][0])
            else:
                pos = first_pending_pos()
            self._send(200, item_payload(pos))
        elif u.path.startswith("/img/"):
            fname = u.path[len("/img/"):]
            fp = IMG_DIR / fname
            if fp.exists():
                self._send(200, fp.read_bytes(), "image/webp")
            else:
                self._send(404, b"not found", "text/plain")
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        length = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(length) or b"{}")
        if u.path == "/api/label":
            idx = int(data["idx"])
            label = data["label"]  # 'infraccion' | 'no_infraccion' | ''
            with _lock:
                df.at[idx, HUMAN_COL] = label
                save_csv()
            # devolver el siguiente item de la cola
            pos = int(data.get("pos", 0))
            nxt = min(pos + 1, len(order) - 1) if data.get("advance", True) else pos
            self._send(200, item_payload(nxt))
        else:
            self._send(404, {"error": "not found"})


PAGE = r"""<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Adjudicación golden</title>
<style>
  :root{color-scheme:dark light}
  *{box-sizing:border-box}
  body{margin:0;font:15px/1.5 system-ui,sans-serif;background:#0e1116;color:#e6e6e6}
  header{position:sticky;top:0;background:#161b22;padding:10px 16px;border-bottom:1px solid #2b2b2b;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
  .prog{font-weight:600}
  .bar{flex:1;height:8px;background:#2b2b2b;border-radius:5px;overflow:hidden;min-width:120px}
  .bar>div{height:100%;background:#3fb950;width:0%}
  main{display:grid;grid-template-columns:1fr 380px;gap:18px;padding:18px;max-width:1200px;margin:0 auto}
  @media(max-width:820px){main{grid-template-columns:1fr}}
  .imgwrap{background:#000;border-radius:10px;display:flex;align-items:center;justify-content:center;min-height:340px;overflow:hidden}
  img{max-width:100%;max-height:70vh;object-fit:contain}
  .panel{display:flex;flex-direction:column;gap:12px}
  .card{background:#161b22;border:1px solid #2b2b2b;border-radius:10px;padding:12px}
  .card h3{margin:0 0 6px;font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:#8b949e}
  .tag{display:inline-block;padding:2px 8px;border-radius:20px;font-size:12px;font-weight:600;margin:2px 4px 2px 0}
  .yes{background:#3d1418;color:#ff7b72;border:1px solid #6e2329}
  .no{background:#123021;color:#3fb950;border:1px solid #1c5a34}
  .muted{color:#8b949e}
  .kv{margin:3px 0}
  .kv b{color:#c9d1d9}
  .reason{max-height:180px;overflow:auto;font-size:13px;color:#c9d1d9}
  .btns{display:flex;gap:12px;position:sticky;bottom:0;padding-top:6px}
  button.act{flex:1;padding:16px;font-size:16px;font-weight:700;border:none;border-radius:10px;cursor:pointer}
  .binf{background:#da3633;color:#fff}
  .bno{background:#238636;color:#fff}
  .binf.sel{outline:3px solid #ff7b72}.bno.sel{outline:3px solid #7ee787}
  .nav{display:flex;gap:8px;align-items:center}
  .nav button{background:#21262d;color:#e6e6e6;border:1px solid #444;border-radius:7px;padding:6px 10px;cursor:pointer}
  .est{font-size:12px}
  .hint{font-size:12px;color:#8b949e}
  details summary{cursor:pointer;color:#58a6ff;font-size:13px}
</style></head><body>
<header>
  <span class="prog" id="prog">…</span>
  <div class="bar"><div id="barfill"></div></div>
  <div class="nav">
    <button onclick="go(-1)">◀ Prev</button>
    <button onclick="go(1)">Next ▶</button>
    <span class="est" id="est"></span>
  </div>
  <span class="hint">Atajos: ← NO infracción · → INFRACCIÓN · Bksp volver</span>
</header>
<main>
  <div class="imgwrap"><img id="img" alt=""></div>
  <div class="panel">
    <div class="card">
      <h3>Silver (sistema actual)</h3>
      <div class="kv" id="silver"></div>
    </div>
    <div class="card">
      <h3>Gold (LLM · Gemini)</h3>
      <div class="kv" id="gold"></div>
      <details><summary>ver razonamiento</summary>
        <div class="reason" id="reason"></div>
      </details>
    </div>
    <div class="card">
      <h3>Tu adjudicación <span id="cur"></span></h3>
      <div class="btns">
        <button class="act bno" id="bno" onclick="label('no_infraccion')">NO infracción</button>
        <button class="act binf" id="binf" onclick="label('infraccion')">INFRACCIÓN</button>
      </div>
    </div>
  </div>
</main>
<script>
let cur=null;
function badge(v){return v==='True'||v===true?'<span class="tag yes">infracción</span>':'<span class="tag no">no</span>'}
async function load(pos){
  const url=pos==null?'/api/item':('/api/item?pos='+pos);
  cur=await (await fetch(url)).json();
  render();
}
function render(){
  const it=cur;
  document.getElementById('img').src='/img/'+it.img_file+'?t='+it.idx;
  const s=it.silver;
  document.getElementById('silver').innerHTML=
    badge(s.infraction)+'<div class="kv"><b>labels:</b> '+(s.labels||'<span class=muted>—</span>')+'</div>'+
    '<div class="kv"><b>OCR:</b> <span class="muted">'+(s.ocr?s.ocr.replace(/</g,'&lt;'):'—')+'</span></div>';
  const g=it.gold;
  document.getElementById('gold').innerHTML=
    badge(g.infraction)+' <span class="muted">'+ (g.subtype||'') +' · conf '+(g.confidence||'')+'</span>'+
    '<div class="kv"><b>badges:</b> '+(g.badges||'—')+'</div>'+
    '<div class="kv"><b>promo:</b> '+(g.promo_keywords||'—')+'</div>'+
    '<div class="kv"><b>región:</b> <span class="muted">'+(g.region||'—')+'</span></div>';
  document.getElementById('reason').innerHTML='<b>obs:</b> '+(g.observations||'—')+'<br><br><b>análisis:</b> '+(g.reasoning||'—');
  const c=it.counts;
  document.getElementById('prog').textContent=c.done+' / '+c.total+' adjudicadas · '+c.pending+' pendientes';
  document.getElementById('barfill').style.width=(100*c.done/c.total)+'%';
  document.getElementById('est').textContent='#'+(it.pos+1)+' · '+it.estrato;
  document.getElementById('cur').innerHTML=it.human_label?('· '+badge(it.human_label==='infraccion')):'';
  document.getElementById('binf').classList.toggle('sel',it.human_label==='infraccion');
  document.getElementById('bno').classList.toggle('sel',it.human_label==='no_infraccion');
}
async function label(v){
  if(!cur)return;
  cur=await (await fetch('/api/label',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({idx:cur.idx,pos:cur.pos,label:v,advance:true})})).json();
  render();
}
function go(d){load(Math.max(0,cur.pos+d))}
document.addEventListener('keydown',e=>{
  if(e.key==='ArrowRight')label('infraccion');
  else if(e.key==='ArrowLeft')label('no_infraccion');
  else if(e.key==='Backspace'){e.preventDefault();go(-1)}
});
load();
</script></body></html>"""


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # evita UnicodeEncodeError en consola Windows (cp1252)
    except Exception:
        pass
    c = counts()
    print(f"Cola = SOLO desacuerdos gold!=silver: {c['total']} casos | ya adjudicados: {c['done']} | pendientes: {c['pending']}")
    print(f"Backup previo: {BACKUP_CSV.name}")
    print(f"\n  ->  Abrí http://{HOST}:{PORT}  (Ctrl+C para terminar)\n")
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    try:
        webbrowser.open(f"http://{HOST}:{PORT}")
    except Exception:
        pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nGuardado en", LABELS_CSV.name, "- ¡listo!")
        srv.shutdown()


if __name__ == "__main__":
    main()
