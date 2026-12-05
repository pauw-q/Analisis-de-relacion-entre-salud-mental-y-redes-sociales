# Redes sociales y salud mental · Análisis exploratorio (`smmh.csv`)

Proyecto desarrollado para la unidad de aprendizaje **Administración de Proyectos de TI** (**ESCOM-IPN · Grupo 7AV1**). El repositorio contiene un flujo reproducible de limpieza, análisis estadístico, agrupamiento (*clustering*) y visualización interactiva mediante un dashboard en **Streamlit**.

> **Alcance metodológico:** Este es un estudio **exploratorio** que identifica patrones y asociaciones estadísticas entre hábitos de uso de redes sociales e indicadores autorreportados de bienestar mental. Sus resultados **no establecen causalidad ni constituyen un diagnóstico clínico**.

## Fuente de datos original
* **Dataset:** *The Effects of Social Media on Mental Health*
* **Plataforma y autor:** Kaggle (`shabdamocharla`) — [Ver dataset original](https://www.kaggle.com/datasets/shabdamocharla/social-media-mental-health)
* **Dimensiones:** 479 registros × 20 variables (`data/smmh.csv`).
* **Contenido del conjunto de datos:** Respuestas de encuesta que recopilan información demográfica (edad, género, ocupación y estado civil), plataformas utilizadas, tiempo promedio diario en redes sociales e ítems en escala Likert sobre distracción, inquietud, comparación social, validación y calidad del sueño.

## Procesamiento y reglas de negocio (`smmh_utils.py`)
Para garantizar la consistencia del análisis entre el notebook (`analisis_smmh.ipynb`) y la aplicación web (`app_streamlit.py`), el módulo central permite configurar:
* **`EXCLUIR_INCONSISTENTES`:** Filtra los 3 registros que declaran no utilizar redes sociales pero reportan plataformas activas y horas de uso.
* **`INDICES`:** Agrupa los reactivos individuales de la encuesta en índices compuestos de salud mental para facilitar pruebas estadísticas y segmentación.
* **`EDAD_MAX_PLAUSIBLE`:** Define el umbral superior de edad válida para depurar valores atípicos en el análisis demográfico.

## Estructura
```
smmh_proyecto/
├─ data/smmh.csv            # dataset original (479 × 20)
├─ smmh_utils.py            # limpieza, índices, pruebas estadísticas y clustering (lo usan notebook y dashboard)
├─ analisis_smmh.ipynb      # notebook con todo el análisis (ya trae resultados ejecutados)
├─ app_streamlit.py         # dashboard interactivo
└─ requirements.txt
```

## Puesta en marcha en Visual Studio Code
1. Abre la **carpeta** `smmh_proyecto` (Archivo → Abrir carpeta). Instala las extensiones *Python* y *Jupyter*.
2. Terminal integrada (Ctrl + `):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
3. **Notebook:** abre `analisis_smmh.ipynb`, elige el kernel `.venv` (arriba a la derecha) y ejecuta *Run All*.
   Al final guarda tablas en `salidas/`.
4. **Dashboard:** en la terminal con el entorno activo:
   ```bash
   streamlit run app_streamlit.py
   ```
   Se abre en http://localhost:8501.

## Decisiones editables (`smmh_utils.py`)
* `EXCLUIR_INCONSISTENTES` (True/False): excluir los 3 registros que dicen no usar redes pero reportan plataformas y horas.
* `INDICES`: qué ítems componen cada índice.
* `EDAD_MAX_PLAUSIBLE`: edad máxima considerada válida.
