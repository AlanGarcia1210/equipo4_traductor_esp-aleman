import os
import sys
import json
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.getcwd())
from src.traductor import TraductorESDE
from experimentos.evaluar_metricas import evaluar_corpus

DATOS_DIR = "experimentos/datos_evaluacion"
CONFIG_DIR = "experimentos/configuraciones"
REGISTROS_DIR = "experimentos/registros"
TABLAS_DIR = "experimentos/tablas"


def main():
    with open(os.path.join(CONFIG_DIR, "config_base.json"), "r", encoding="utf-8") as f:
        cfg_base = json.load(f)
    with open(os.path.join(CONFIG_DIR, "config_optimizada.json"), "r", encoding="utf-8") as f:
        cfg_opt = json.load(f)

    df_test = pd.read_csv(os.path.join(DATOS_DIR, "test.csv"))
    textos_es = df_test["es"].astype(str).tolist()
    refs_de = df_test["de"].astype(str).tolist()

    traductor = TraductorESDE(ruta_modelo="modelos/modelo_base")
    hardware = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    # Calentamiento breve en GPU para tiempos comparables
    _ = traductor.traducir_texto("Hola mundo.", num_beams=2)

    trads_base, tiempo_base = traductor.traducir_lote(
        textos_es,
        num_beams=cfg_base["num_beams"],
        length_penalty=cfg_base["length_penalty"],
        repetition_penalty=cfg_base["repetition_penalty"],
        batch_size=cfg_base["batch_size_inferencia"],
        max_new_tokens=cfg_base["max_new_tokens"],
    )
    met_base = evaluar_corpus(trads_base, refs_de)

    trads_opt, tiempo_opt = traductor.traducir_lote(
        textos_es,
        num_beams=cfg_opt["num_beams"],
        length_penalty=cfg_opt["length_penalty"],
        repetition_penalty=cfg_opt["repetition_penalty"],
        batch_size=cfg_opt["batch_size_inferencia"],
        max_new_tokens=cfg_opt["max_new_tokens"],
    )
    met_opt = evaluar_corpus(trads_opt, refs_de)

    pd.DataFrame({
        "id": df_test["id"], "es": textos_es, "de_ref": refs_de, "de_pred": trads_base
    }).to_csv(os.path.join(DATOS_DIR, "traducciones_base_test.csv"), index=False, encoding="utf-8")

    pd.DataFrame({
        "id": df_test["id"], "es": textos_es, "de_ref": refs_de, "de_pred": trads_opt
    }).to_csv(os.path.join(DATOS_DIR, "traducciones_optimizado_test.csv"), index=False, encoding="utf-8")

    dif_bleu = round(met_opt["bleu"] - met_base["bleu"], 4)
    dif_chrf = round(met_opt["chrf"] - met_base["chrf"], 4)
    dif_tiempo = round(tiempo_opt - tiempo_base, 4)

    df_exp3 = pd.DataFrame([
        {"Configuración": "Base", "BLEU": met_base["bleu"], "chrF": met_base["chrf"], "Tiempo (s)": tiempo_base},
        {"Configuración": "Optimizada (BFO)", "BLEU": met_opt["bleu"], "chrF": met_opt["chrf"], "Tiempo (s)": tiempo_opt},
        {"Configuración": "Diferencia (Opt - Base)", "BLEU": dif_bleu, "chrF": dif_chrf, "Tiempo (s)": dif_tiempo},
    ])
    df_exp3.to_csv(os.path.join(TABLAS_DIR, "exp3_comparacion_base_vs_optimizada.csv"), index=False, encoding="utf-8")

    df_exp2_res = pd.read_csv(os.path.join(TABLAS_DIR, "exp2_resumen_3_ejecuciones.csv"))
    chrfs_val = df_exp2_res["Mejor chrF en validación"].to_numpy(dtype=float)

    reg_exp3 = {
        "experimento": "Experimento 3 - Comparación antes y después de optimizar",
        "hardware": hardware,
        "modelo_base": {"config": cfg_base, "metricas_prueba": met_base, "tiempo_s": tiempo_base},
        "modelo_optimizado": {"config": cfg_opt, "metricas_prueba": met_opt, "tiempo_s": tiempo_opt},
        "diferencias_absolutas": {"bleu": dif_bleu, "chrf": dif_chrf, "tiempo_s": dif_tiempo},
        "oraciones_con_cambio_en_prueba": int(sum(b != o for b, o in zip(trads_base, trads_opt))),
        "estadistica_validacion_3_ejecuciones": {
            "promedio_mejor_chrf": round(float(np.mean(chrfs_val)), 4),
            "desviacion_estandar_chrf": round(float(np.std(chrfs_val, ddof=1)), 4),
        },
    }
    with open(os.path.join(REGISTROS_DIR, "exp3_registro.json"), "w", encoding="utf-8") as f:
        json.dump(reg_exp3, f, ensure_ascii=False, indent=2)

    print(df_exp3.to_string(index=False))


if __name__ == "__main__":
    main()
