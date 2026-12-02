# Sistema de traducción automática del español al alemán mediante optimización por alimentación bacteriana (BFO)

Proyecto Final Integrador — Tecnologías del Lenguaje Natural y Algoritmos Bioinspirados  
**Unidad Profesional Interdisciplinaria de Ingeniería Campus Zacatecas (UPIIZ) — Instituto Politécnico Nacional (IPN)**

## Equipo 4 — Integrantes
- **José Emiliano Castro Hernández** (`jcastroh2100@alumno.ipn.mx`)
- **Alan Hiram García Beltrán** (`agarciab2406@alumno.ipn.mx`)
- **Ricardo Iván Juárez Dávila** (`rjuarezd2400@alumno.ipn.mx`)
- **Alejandro Ramírez Alaniz** (`aramireza2100@alumno.ipn.mx`)

## Objetivo
Desarrollar un sistema funcional de traducción automática neuronal del **español al alemán** mediante el ajuste fino (*fine-tuning*) del modelo preentrenado **MarianMT** (`Helsinki-NLP/opus-mt-es-de`) sobre el corpus paralelo **Tatoeba (OPUS)**, e integrar una implementación propia del algoritmo bioinspirado **Bacterial Foraging Optimization (BFO)** para optimizar los parámetros de decodificación (`num_beams`, `length_penalty` y `repetition_penalty`) minimizando $f(\theta) = 100 - \text{chrF}_{\text{val}}(\theta)$ exclusivamente sobre el conjunto de validación.

## Estructura del repositorio
```text
├── docs/                   # Artículo IEEE en PDF y presentación final
├── experimentos/           # Particiones/datos permitidos, JSON, CSV, tablas, gráficas y evaluar_metricas.py
├── src/                    # Código fuente: corpus.py, entrenar_modelo.py, traductor.py, bfo.py, experimentos y app.py
├── requirements.txt        # Dependencias de Python
├── .gitignore              # Exclusión de pesos pesados del modelo y archivos temporales
└── README.md               # Documentación del proyecto



### Ejecución rápida en Google Colab (GPU T4)
Para probar el sistema completo en un entorno limpio de Google Colab (seleccionando *Entorno de ejecución → T4 GPU*):

```bash
!git clone [https://github.com/AlanGarcia1210/equipo4_traductor_esp-aleman.git](https://github.com/AlanGarcia1210/equipo4_traductor_esp-aleman.git)
%cd equipo4_traductor_esp-aleman
!pip install -q -r requirements.txt
!python src/corpus.py
!python src/entrenar_modelo.py
!python src/app.py --share
