# image-moderation-system

POC de un sistema de **moderación de imágenes** para MercadoLibre: detecta imágenes de
publicaciones que infringen la política de contenido por **textos/badges promocionales
superpuestos** (promociones, promesas de entrega, badges de campaña o sellos que imitan
etiquetas oficiales de Meli). 

## Estructura del repositorio

```
image-moderation-system/
├── README.md
├── dataset/
│   └── anexo_1_dataset.csv            # Anexo 1 (~78 MB, no versionado)
├── notebooks/
│   └── 01_analsis_exploratorio.ipynb  # EDA
└── venv/                              # Entorno Python 3.13 (no versionado)
```

## Setup

```bash
# Windows (PowerShell)
python -m venv venv
venv\Scripts\Activate.ps1
pip install pandas numpy matplotlib seaborn ipykernel nbformat nbconvert langdetect
```

Todo el código se ejecuta sobre este `venv` (Python 3.13.6).


