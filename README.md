# Sistema de moderación de imágenes con overlay promocional

Prueba de concepto de un sistema que detecta imágenes de publicaciones cuyo vendedor **superpuso** texto o
badges promocionales sobre la foto del producto: descuentos, promesas de envío, badges de campaña, o sellos
que imitan etiquetas oficiales del marketplace.

El reporte técnico completo (diagnóstico, diseño del golden set, verificación humana, enfoque de solución y
resultados) está en **[`documentacion/00_reporte_tecnico.md`](documentacion/00_reporte_tecnico.md)**.

## Estructura del repositorio

```
image-moderation-system/
├── documentacion/
│   └── 00_reporte_tecnico.md          # Reporte técnico (documento principal)
├── notebooks/
│   ├── 01_analisis_exploratorio.ipynb            # Análisis del dataset
│   ├── 02_generacion_golden_set.ipynb            # Golden set: muestreo + dedup + etiquetado LLM
│   ├── 03_detector_badges.ipynb                  # Especialista 1: detector de badges/sellos
│   └── 04_preprocesamiento_ocr_y_clasificador.ipynb  # Especialista 2: OCR + clasificador de contexto
├── scripts/
│   ├── adjudicar_golden.py            # Interfaz local de adjudicación humana
│   ├── congelar_golden.py             # Construye la etiqueta de verdad y congela el golden
│   ├── diagnostico_sistema_actual.py  # Métricas del sistema actual, reponderadas
│   └── evaluar_pipeline.py            # Métricas del pipeline propuesto vs. el sistema actual
├── golden_set/
│   ├── candidatos_golden.csv          # Pool muestreado y deduplicado
│   ├── golden_labels.csv              # Etiquetas del LLM + adjudicación humana
│   ├── golden_frozen.csv              # Golden congelado con la etiqueta de verdad
│   └── images/                        # Imágenes descargadas (no versionadas)
├── artifacts/                         # Modelos entrenados y features cacheadas
├── dataset/
│   └── anexo_1_dataset.csv            # Dataset de entrada (~78 MB, no versionado)
├── requirements.txt
└── README.md
```

## Puesta en marcha

```powershell
# Windows (PowerShell)
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

El código está probado sobre Python 3.13. Para el etiquetado del golden set (notebook 02) se necesita una
API key de Gemini en un archivo `.env` (`GOOGLE_API_KEY=...`); ver `.env.example`.

## Orden de ejecución

1. `notebooks/01_analisis_exploratorio.ipynb` — análisis del dataset.
2. `notebooks/02_generacion_golden_set.ipynb` — construcción del golden set (requiere la API key).
3. `scripts/adjudicar_golden.py` → `scripts/congelar_golden.py` — verificación humana y congelado.
4. `scripts/diagnostico_sistema_actual.py` — línea de base del sistema actual.
5. `notebooks/03_detector_badges.ipynb` → `notebooks/04_preprocesamiento_ocr_y_clasificador.ipynb` — los
   dos detectores especialistas.
6. `scripts/evaluar_pipeline.py` — evaluación end-to-end reponderada del pipeline propuesto.
