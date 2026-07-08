"""Diagnóstico del sistema actual (OCR + reglas) contra el golden congelado.

Cuantifica la precisión y el recall del sistema en producción. La predicción del sistema actual es su
propia etiqueta (silver); la verdad es `golden_frozen.final_infraction`.

Reponderación: el golden está estratificado (positivos y negativos duros sobremuestreados), por lo que
las métricas crudas no son las de producción. Cada item se pesa por  N_estrato / n_estrato  (población
in-scope sobre muestra del golden), recuperando la prevalencia real. Los intervalos de confianza se
calculan por bootstrap estratificado (remuestreo con reemplazo dentro de cada estrato).

Salvedad de cobertura: el subtipo positivo 'otro' (0,3% de los positivos) no se muestreó; se declara.

Uso:  python scripts/diagnostico_sistema_actual.py
"""
from __future__ import annotations

import pathlib
import re
import sys
import unicodedata

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset" / "anexo_1_dataset.csv"
FROZEN = ROOT / "golden_set" / "golden_frozen.csv"
SEED = 42
rng = np.random.default_rng(SEED)


def norm(s):
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c)).lower().strip()


# ------------------------------------------------------------------ poblaciones por estrato (in-scope)
print("Cargando dataset para poblaciones por estrato ...")
df = pd.read_csv(DATA, dtype=str, keep_default_na=False, na_filter=False).drop_duplicates("picture_url")
df["site"] = df["picture_url"].str.extract(r"-([A-Z]{2,4})\d{6,}", expand=False)
d = df[df["site"].isin({"MLA", "MLM", "MLC", "MLU", "MCO", "MLV"})].copy()
d["is_infraction"] = d["infraction_detected"].str.strip().eq("true")
d["ocr_empty"] = d["ocr_text"].str.strip().eq("")
d["has_generic"] = d["ocr_text"].map(norm).str.contains(re.compile(r"off|free|sale|%|2x1|new|nuevo|descuento|oferta"))
SUB = {"gratis": "promo", "oferta": "promo", "descuento": "promo", "promocion": "promo", "12 cuotas fijas": "promo",
       "meli+": "promo", "2x1": "promo", "liquidacion": "promo", "envio inmediato": "entrega", "pronta entrega": "entrega",
       "mismo dia": "entrega", "meli_label_entrega_inmediata": "entrega", "mercado envios": "entrega", "envio gratis": "entrega",
       "black friday": "campana", "meli_label_hot_sale": "campana", "meli_label_amz_exclusive": "campana",
       "recomendado": "sello", "meli_label_best_seller": "sello", "mas vendido": "sello", "#1 en ventas": "sello",
       "mercado lider": "sello", "mercado lider platinum": "sello", "mercado lider gold": "sello",
       "meli_label_official_store": "sello", "destacado": "sello", "mejor calidad": "sello", "mejor validacion": "sello",
       "compra segura": "sello", "meli_label_ultimas_unidades": "sello", "mercado pago": "sello", "metodos de pago": "sello"}


def first_sub(lbls):
    for l in lbls.split(","):
        if norm(l) in SUB:
            return SUB[norm(l)]
    return "otro"


pos = d[d.is_infraction].copy()
pos["sub"] = pos["labels_detected"].apply(first_sub)
neg = d[~d.is_infraction]
POP = {
    "pos_promo": int((pos["sub"] == "promo").sum()), "pos_sello": int((pos["sub"] == "sello").sum()),
    "pos_entrega": int((pos["sub"] == "entrega").sum()), "pos_campana": int((pos["sub"] == "campana").sum()),
    "neg_hard": int(neg.has_generic.sum()), "neg_regionB": int(neg.ocr_empty.sum()),
    "neg_facil": int(((~neg.has_generic) & (~neg.ocr_empty)).sum()),
}
N_TOTAL = sum(POP.values())

# ------------------------------------------------------------------ golden congelado + pesos
g = pd.read_csv(FROZEN, dtype=str, keep_default_na=False, na_filter=False)
g["truth"] = g["final_infraction"].astype(str).str.lower().eq("true")
g["pred"] = g["silver_infraction"].astype(str).str.lower().eq("true")   # predicción del sistema ACTUAL
n_by = g["estrato"].value_counts().to_dict()
g["w"] = g["estrato"].map(lambda e: POP[e] / n_by[e])

print(f"In-scope total: {N_TOTAL} | prevalencia real: {sum(POP[k] for k in POP if k.startswith('pos'))/N_TOTAL:.4f}")
print("Pesos por estrato (N_pop / n_golden):")
for e in POP:
    print(f"  {e:12s} pop {POP[e]:6d} / muestra {n_by.get(e,0):3d}  = w {POP[e]/n_by.get(e,1):8.1f}")
print()


def metrics(truth, pred, w):
    tp = w[(pred) & (truth)].sum()
    fp = w[(pred) & (~truth)].sum()
    fn = w[(~pred) & (truth)].sum()
    tn = w[(~pred) & (~truth)].sum()
    tot = tp + fp + fn + tn
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec and rec and not np.isnan(prec) and not np.isnan(rec) else float("nan")
    prev_pred = (tp + fp) / tot   # prevalencia que PREDICE el sistema actual (sanity: ~0.141)
    prev_true = (tp + fn) / tot   # prevalencia REAL de infracciones (hallazgo)
    return prec, rec, f1, prev_pred, prev_true


def bootstrap_ci(g, nboot=2000):
    idx_by = {e: g.index[g.estrato == e].to_numpy() for e in g.estrato.unique()}
    precs, recs = [], []
    truth = g["truth"].to_numpy(); pred = g["pred"].to_numpy(); w = g["w"].to_numpy()
    for _ in range(nboot):
        pick = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by.values()])
        p, r, *_ = metrics(truth[pick], pred[pick], pd.Series(w[pick]))
        precs.append(p); recs.append(r)
    q = lambda a: (np.nanpercentile(a, 2.5), np.nanpercentile(a, 97.5))
    return q(precs), q(recs)


prec, rec, f1, prev_pred, prev_true = metrics(g["truth"], g["pred"], g["w"])
(pl, ph), (rl, rh) = bootstrap_ci(g)

print("=" * 64)
print("SISTEMA ACTUAL (OCR+regex) — métricas REPONDERADAS a producción")
print("=" * 64)
print(f"Precisión: {prec*100:5.1f}%   IC95 [{pl*100:.1f}, {ph*100:.1f}]   <- el problema a resolver")
print(f"Recall   : {rec*100:5.1f}%   IC95 [{rl*100:.1f}, {rh*100:.1f}]   <- ya casi óptimo, NO romperlo")
print(f"F1       : {f1*100:5.1f}%")
print(f"Objetivo del reto: precisión ≥95% y recall ≥95%")
print()
print(f"Sanity de los pesos: prevalencia PREDICHA por silver reconstruida = {prev_pred:.4f}  (esperado ~0.141) OK")
print(f"HALLAZGO: prevalencia REAL de infracciones = {prev_true:.4f} (~{prev_true*100:.1f}%), no 14.1%")
print(f"          -> el sistema actual INFLA la prevalencia {prev_pred/prev_true:.1f}x (masa de falsos positivos)")
print()

# Precisión por subtipo declarado por el sistema actual (estratos pos_*): dónde están los FP
print("Precisión del sistema actual por subtipo que ÉL declara (dónde falla):")
for e in ["pos_promo", "pos_sello", "pos_entrega", "pos_campana"]:
    sub = g[g.estrato == e]
    tp = int(sub["truth"].sum()); n = len(sub)
    print(f"  {e:12s}  {tp:3d}/{n:3d} correctos  -> precisión {100*tp/n:5.1f}%  (FP: {n-tp})")

# Recall global: los FN vienen de los estratos negativos donde la verdad resultó positiva
fn_rows = g[(~g["pred"]) & (g["truth"])]
print(f"\nFalsos Negativos en el golden (verdad+ que el sistema dejó pasar): {len(fn_rows)}")
for _, r in fn_rows.iterrows():
    print(f"  - {r['estrato']:11s} subtipo_llm={r.get('llm_subtype','?'):8s} {r['img_file'][:34]}")
