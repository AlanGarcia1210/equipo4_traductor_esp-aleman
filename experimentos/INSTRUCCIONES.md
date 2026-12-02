# Instrucciones de reproducción de experimentos

Esta carpeta contiene los datos de evaluación, configuraciones, registros CSV, tablas, gráficas y scripts necesarios para reproducir los cinco experimentos del sistema de traducción automática Español -> Alemán optimizado mediante Alimentación Bacteriana (BFO).

## 1. Requisitos y versiones

Instalar las dependencias exactas registradas en el archivo raíz `requirements.txt`:

```bash
pip install -r requirements.txt
```

Métricas evaluadas con **SacreBLEU 2.6.0**:
- `BLEU`: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`
- `chrF`: `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`

## 2. Procedencia del corpus y modelo base

- **Corpus paralelo:** Tatoeba (`de-es`, versión `v2026-07-08`), obtenido de OPUS (https://opus.nlpl.eu/).
  - URL de descarga: `https://object.pouta.csc.fi/OPUS-Tatoeba/v2026-07-08/moses/de-es.txt.zip`
  - Licencia: `CC-BY 2.0 FR`
  - Particiones limpias y deduplicadas (`seed=42`): `datos_evaluacion/train.csv` (1,600), `val.csv` (200) y `test.csv` (200).
- **Pesos preentrenados iniciales:** `Helsinki-NLP/opus-mt-es-de` (arquitectura MarianMT) disponibles en Hugging Face Hub. El script `src/entrenar_modelo.py` los descarga y ajusta automáticamente guardando el modelo en `modelos/modelo_base/`.

## 3. Orden de ejecución para regenerar todos los resultados

Ejecutar los scripts desde la raíz del repositorio:

1. Preparación y partición del corpus (80 % / 10 % / 10 %):
```bash
python src/corpus.py
```

2. Ajuste fino (fine-tuning) del modelo base:
```bash
python src/entrenar_modelo.py
```

3. Experimento 1 (Modelo base en conjunto de prueba):
```bash
python src/ejecutar_exp1.py
```

4. Experimento 2 (Optimización con BFO en 3 semillas sobre validación + gráficas):
```bash
python src/ejecutar_exp2.py
```

5. Experimento 3 (Comparación Base vs. Optimizada en conjunto de prueba):
```bash
python src/ejecutar_exp3.py
```

6. Experimentos 4 y 5 (Comparación con Google Translate y selección de 5 ejemplos cualitativos):
```bash
python src/ejecutar_exp4_5.py
```

## 4. Verificación directa de métricas sobre las traducciones guardadas

```bash
python experimentos/evaluar_metricas.py --archivo experimentos/datos_evaluacion/traducciones_base_test.csv
python experimentos/evaluar_metricas.py --archivo experimentos/datos_evaluacion/traducciones_optimizado_test.csv
python experimentos/evaluar_metricas.py --archivo experimentos/datos_evaluacion/traducciones_externo_google_test.csv
```
