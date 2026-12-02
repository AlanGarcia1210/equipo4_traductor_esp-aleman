import os
import sys
import json
import torch
import pandas as pd

sys.path.insert(0, os.getcwd())
from src.traductor import TraductorESDE
from experimentos.evaluar_metricas import evaluar_corpus

DATOS_DIR = "experimentos/datos_evaluacion"
CONFIG_DIR = "experimentos/configuraciones"
REGISTROS_DIR = "experimentos/registros"
TABLAS_DIR = "experimentos/tablas"


def main():
    with open(os.path.join(CONFIG_DIR, "config_base.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    df_test = pd.read_csv(os.path.join(DATOS_DIR, "test.csv"))
    textos_es = df_test["es"].astype(str).tolist()
    referencias_de = df_test["de"].astype(str).tolist()

    traductor = TraductorESDE(ruta_modelo="modelos/modelo_base")
    print(f"Evaluando modelo base en {len(textos_es)} oraciones de prueba ({traductor.device})...")

    traducciones_de, tiempo_s = traductor.traducir_lote(
        textos_es,
        num_beams=cfg["num_beams"],
        length_penalty=cfg["length_penalty"],
        repetition_penalty=cfg["repetition_penalty"],
        batch_size=cfg["batch_size_inferencia"],
        max_new_tokens=cfg["max_new_tokens"],
    )

    # Guardar traducciones en el orden exacto de las referencias
    df_salida = pd.DataFrame({
        "id": df_test["id"],
        "es": textos_es,
        "de_ref": referencias_de,
        "de_pred": traducciones_de,
    })
    ruta_trad = os.path.join(DATOS_DIR, "traducciones_base_test.csv")
    df_salida.to_csv(ruta_trad, index=False, encoding="utf-8")

    # Calcular métricas con SacreBLEU
    metricas = evaluar_corpus(traducciones_de, referencias_de)

    # Tabla resumen del Experimento 1
    df_tabla = pd.DataFrame([{
        "Modelo": "Base",
        "BLEU": metricas["bleu"],
        "chrF": metricas["chrf"],
        "Tiempo de inferencia (s)": tiempo_s,
    }])
    ruta_tabla = os.path.join(TABLAS_DIR, "exp1_modelo_base.csv")
    df_tabla.to_csv(ruta_tabla, index=False, encoding="utf-8")

    # Registro completo de ejecución
    registro = {
        "experimento": "Experimento 1 - Desempeño del modelo base",
        "configuracion": cfg,
        "metricas_prueba": metricas,
        "tiempo_inferencia_s": tiempo_s,
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "archivo_traducciones": ruta_trad,
    }
    ruta_reg = os.path.join(REGISTROS_DIR, "exp1_registro.json")
    with open(ruta_reg, "w", encoding="utf-8") as f:
        json.dump(registro, f, ensure_ascii=False, indent=2)

    print("\n=== RESULTADOS EXPERIMENTO 1 (MODELO BASE EN PRUEBA) ===")
    print(df_tabla.to_string(index=False))
    print("\nFirmas SacreBLEU:")
    print("  BLEU:", metricas["bleu_signature"])
    print("  chrF:", metricas["chrf_signature"])
    print("\nPrimeros 3 ejemplos generados:")
    for i in range(3):
        print(f"  [{i+1}] ES:   {textos_es[i]}")
        print(f"      REF:  {referencias_de[i]}")
        print(f"      BASE: {traducciones_de[i]}")


if __name__ == "__main__":
    main()
