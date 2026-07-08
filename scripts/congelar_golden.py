"""Congela el golden set: construye la etiqueta de VERDAD y reporta el acuerdo LLM-humano.

Regla de la etiqueta final (`final_infraction`):
  - En los casos donde el LLM difiere del sistema actual (adjudicados manualmente) vale la etiqueta humana.
  - En los casos donde ambos coinciden vale la etiqueta del LLM (idéntica a la del sistema actual).
    Fundamento: en el subconjunto difícil (los desacuerdos) el acuerdo humano-LLM es de ~95%; en el
    subconjunto fácil (los acuerdos) la confiabilidad del LLM es mayor, por lo que se acepta con un
    margen medido.

Los tags granulares de verdad (para los detectores especialistas) se toman de la salida del LLM.

Salida: golden_set/golden_frozen.csv (la verdad congelada + tags + fuente de cada etiqueta).

Uso:  python scripts/congelar_golden.py
"""
from __future__ import annotations

import pathlib
import sys

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = pathlib.Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "golden_set"
LABELS_CSV = GOLDEN / "golden_labels.csv"
CAND_CSV = GOLDEN / "candidatos_golden.csv"
FROZEN_CSV = GOLDEN / "golden_frozen.csv"

g = pd.read_csv(LABELS_CSV, dtype=str, keep_default_na=False, na_filter=False)

# Contexto silver (labels_detected, ocr_text, site) desde candidatos
if CAND_CSV.exists():
    cand = pd.read_csv(CAND_CSV, dtype=str, keep_default_na=False, na_filter=False)
    keep = [c for c in ["picture_url", "site", "labels_detected", "ocr_text", "phash"] if c in cand.columns]
    g = g.merge(cand[keep], on="picture_url", how="left", suffixes=("", "_c"))

# --- Booleanos de trabajo ---
b = lambda s: g[s].astype(str).str.lower().eq("true")
g["silver"] = b("silver_infraction")
g["llm"] = b("llm_has_infraction")
g["dis"] = b("desacuerdo")
g["human_raw"] = g["human_label"].astype(str).str.strip()
has_human = g["human_raw"] != ""

# --- Etiqueta final de verdad ---
# humano si fue adjudicado; si no, LLM.
g["final_infraction"] = g["llm"]
g.loc[has_human, "final_infraction"] = g.loc[has_human, "human_raw"].eq("infraccion")
g["label_source"] = "llm_agree"
g.loc[has_human, "label_source"] = "human"

# --- Reporte de acuerdo (la métrica que licencia el golden) ---
n_dis = int(g["dis"].sum())
adj = g[has_human]
n_adj = len(adj)
agree_llm = int((adj["final_infraction"] == adj["llm"]).sum())
agree_silver = int((adj["final_infraction"] == adj["silver"]).sum())

print("=" * 64)
print("CONGELADO DEL GOLDEN SET")
print("=" * 64)
print(f"Total golden: {len(g)}  |  desacuerdos: {n_dis}  |  adjudicados a mano: {n_adj}")
if n_dis and n_adj < n_dis:
    print(f"  Advertencia: faltan adjudicar {n_dis - n_adj} desacuerdos (usan LLM por defecto).")
print()
print("Acuerdo en el slice DIFÍCIL (desacuerdos adjudicados):")
print(f"  humano == LLM   : {agree_llm}/{n_adj}  = {round(100*agree_llm/max(n_adj,1),1)}%   <- licencia del etiquetador")
print(f"  humano == silver: {agree_silver}/{n_adj}  = {round(100*agree_silver/max(n_adj,1),1)}%   <- qué tan mal está el sistema actual acá")
print()

# Confirmaciones de FP/FN del sistema actual (silver)
fp_conf = int(((adj["silver"]) & (~adj["final_infraction"])).sum())    # silver+ pero verdad = no -> FP real confirmado
fn_conf = int(((~adj["silver"]) & (adj["final_infraction"])).sum())    # silver- pero verdad = sí -> FN real confirmado
print(f"Falsos Positivos del sistema actual CONFIRMADOS por humano: {fp_conf}")
print(f"Falsos Negativos del sistema actual CONFIRMADOS por humano: {fn_conf}")
print()

# --- Distribución de la verdad ---
print("Verdad final (final_infraction):")
print(g["final_infraction"].value_counts().rename({True: "infracción", False: "no"}).to_string())
print()
print("Verdad por estrato:")
print(g.groupby("estrato")["final_infraction"].agg(["sum", "count"]).to_string())

# --- Guardar frozen ---
out_cols = [
    "picture_url", "img_file", "site", "estrato",
    "final_infraction", "label_source",
    "silver_infraction", "llm_has_infraction", "human_label",
    "llm_subtype", "llm_badges", "llm_promo_keywords", "llm_confidence",
    "llm_region", "llm_text_spans", "labels_detected", "ocr_text", "phash",
]
out_cols = [c for c in out_cols if c in g.columns]
frozen = g[out_cols].copy()
frozen.to_csv(FROZEN_CSV, index=False)
print()
print(f"-> Golden congelado en {FROZEN_CSV.name}  ({len(frozen)} filas, {len(out_cols)} columnas)")
