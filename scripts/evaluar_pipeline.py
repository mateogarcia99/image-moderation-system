"""Evaluación end-to-end del pipeline propuesto, reponderada a producción, frente al sistema actual.

Usa las predicciones out-of-fold que guarda el notebook 04 (`artifacts/ocr_final_table_frozen.pkl`) y las
compara con la misma reponderación por estrato y el mismo bootstrap estratificado que el diagnóstico del
sistema actual, de modo que las métricas sean directamente comparables.

Uso:  python scripts/evaluar_pipeline.py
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
OOF = ROOT / "artifacts" / "ocr_final_table_frozen.pkl"
SEED = 42
rng = np.random.default_rng(SEED)


def norm(s):
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c)).lower().strip()


# ----- poblaciones por estrato (in-scope) -----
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
pos["s"] = pos["labels_detected"].apply(first_sub)
neg = d[~d.is_infraction]
POP = {"pos_promo": int((pos["s"] == "promo").sum()), "pos_sello": int((pos["s"] == "sello").sum()),
       "pos_entrega": int((pos["s"] == "entrega").sum()), "pos_campana": int((pos["s"] == "campana").sum()),
       "neg_hard": int(neg.has_generic.sum()), "neg_regionB": int(neg.ocr_empty.sum()),
       "neg_facil": int(((~neg.has_generic) & (~neg.ocr_empty)).sum())}

# ----- golden congelado (silver + verdad) + OOF de nuestro pipeline -----
g = pd.read_csv(FROZEN, dtype=str, keep_default_na=False, na_filter=False)
g["truth"] = g["final_infraction"].str.lower().eq("true").astype(int)
g["silver"] = g["silver_infraction"].str.lower().eq("true").astype(int)
oof = pd.read_pickle(OOF)[["img_file", "oof_pred"]]   # estrato lo toma de golden_frozen
g = g.merge(oof, on="img_file", how="inner")
n_by = g["estrato"].value_counts().to_dict()
g["w"] = g["estrato"].map(lambda e: POP[e] / n_by[e])


def metrics(truth, pred, w):
    tp = w[(pred == 1) & (truth == 1)].sum()
    fp = w[(pred == 1) & (truth == 0)].sum()
    fn = w[(pred == 0) & (truth == 1)].sum()
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec and rec and not np.isnan(prec) and not np.isnan(rec) else float("nan")
    return prec, rec, f1


def boot(g, pred_col, nboot=2000):
    idx_by = {e: g.index[g.estrato == e].to_numpy() for e in g.estrato.unique()}
    truth = g["truth"].to_numpy(); pred = g[pred_col].to_numpy(); w = g["w"].to_numpy()
    P, R = [], []
    for _ in range(nboot):
        pick = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by.values()])
        p, r, _ = metrics(truth[pick], pred[pick], pd.Series(w[pick]))
        P.append(p); R.append(r)
    q = lambda a: (np.nanpercentile(a, 2.5), np.nanpercentile(a, 97.5))
    return q(P), q(R)


def report(name, pred_col):
    p, r, f1 = metrics(g["truth"].to_numpy(), g[pred_col].to_numpy(), g["w"])
    (pl, ph), (rl, rh) = boot(g, pred_col)
    print(f"{name}")
    print(f"  Precisión: {p*100:5.1f}%  IC95 [{pl*100:.1f}, {ph*100:.1f}]")
    print(f"  Recall   : {r*100:5.1f}%  IC95 [{rl*100:.1f}, {rh*100:.1f}]")
    print(f"  F1       : {f1*100:5.1f}%\n")


print("=" * 66)
print("COMPARACIÓN REPONDERADA A PRODUCCIÓN — sistema actual vs pipeline propuesto")
print("=" * 66)
report("Sistema ACTUAL (OCR + reglas / silver)", "silver")
report("Pipeline PROPUESTO (badge + OCR-contexto, OOF)", "oof_pred")
print("Objetivo del reto: precisión ≥ 95% y recall ≥ 95%.")
