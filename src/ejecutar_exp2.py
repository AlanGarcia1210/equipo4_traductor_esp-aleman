import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sacrebleu.metrics import CHRF

sys.path.insert(0, os.getcwd())
from src.traductor import TraductorESDE
from src.bfo import OptimizadorBFO

DATOS_DIR = "experimentos/datos_evaluacion"
CONFIG_DIR = "experimentos/configuraciones"
REGISTROS_DIR = "experimentos/registros"
GRAFICAS_DIR = "experimentos/graficas"
TABLAS_DIR = "experimentos/tablas"


def crear_evaluador_validacion(traductor, textos_es, referencias_de, batch_size=64):
    """Construye f(x) = 100 - chrF(x) exclusivamente sobre el conjunto de validación."""
    metrica_chrf = CHRF()
    cache = {}

    def evaluar(params: dict) -> tuple[float, float, float]:
        clave = (
            int(params["num_beams"]),
            round(float(params["length_penalty"]), 3),
            round(float(params["repetition_penalty"]), 3),
        )
        if clave in cache:
            obj_c, chrf_c = cache[clave]
            return obj_c, chrf_c, 0.0

        traducciones, duracion = traductor.traducir_lote(
            textos_es,
            num_beams=clave[0],
            length_penalty=clave[1],
            repetition_penalty=clave[2],
            batch_size=batch_size,
            max_new_tokens=128,
        )
        chrf_val = float(metrica_chrf.corpus_score(traducciones, [referencias_de]).score)
        objetivo = 100.0 - chrf_val
        cache[clave] = (objetivo, chrf_val)
        return objetivo, chrf_val, duracion

    return evaluar


def generar_graficas(df_todo: pd.DataFrame, semillas: list[int]):
    """Genera curvas de convergencia individuales y la gráfica comparativa de las 3 semillas."""
    os.makedirs(GRAFICAS_DIR, exist_ok=True)
    colores = ["#1f77b4", "#d62728", "#2ca02c"]
    marcadores = ["o", "s", "^"]

    # Gráficas individuales
    for idx, sem in enumerate(semillas, start=1):
        df_sub = df_todo[df_todo["ejecucion"] == idx]
        curva = df_sub.groupby("iteracion")["mejor_acumulado"].min().reset_index()

        plt.figure(figsize=(6.5, 4.2), dpi=200)
        plt.plot(
            curva["iteracion"],
            curva["mejor_acumulado"],
            marker=marcadores[idx - 1],
            color=colores[idx - 1],
            linewidth=2,
            label=f"Ejecución {idx} (semilla {sem})",
        )
        plt.title(f"Convergencia BFO - Ejecución {idx} (Semilla {sem})")
        plt.xlabel("Iteración quimiotáctica")
        plt.ylabel("Mejor valor acumulado f(x) = 100 - chrF")
        plt.xticks(curva["iteracion"])
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(GRAFICAS_DIR, f"convergencia_bfo_ejecucion_{idx}.png"))
        plt.close()

    # Gráfica comparativa de las 3 ejecuciones
    plt.figure(figsize=(7.2, 4.6), dpi=220)
    for idx, sem in enumerate(semillas, start=1):
        df_sub = df_todo[df_todo["ejecucion"] == idx]
        curva = df_sub.groupby("iteracion")["mejor_acumulado"].min().reset_index()
        plt.plot(
            curva["iteracion"],
            curva["mejor_acumulado"],
            marker=marcadores[idx - 1],
            color=colores[idx - 1],
            linewidth=2,
            label=f"Ejecución {idx} (semilla {sem})",
        )

    plt.title("Comparación de convergencia BFO en validación (3 semillas)")
    plt.xlabel("Iteración quimiotáctica")
    plt.ylabel("Mejor valor acumulado f(x) = 100 - chrF")
    plt.xticks(sorted(df_todo["iteracion"].unique()))
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFICAS_DIR, "convergencia_bfo_comparativa.png"))
    plt.close()


def main():
    semillas = [42, 123, 2026]
    limites = {
        "num_beams": (2.0, 8.0),
        "length_penalty": (0.6, 1.8),
        "repetition_penalty": (1.0, 1.5),
    }
    hiperparams_bfo = {
        "S": 6,
        "Nc": 3,
        "Ns": 2,
        "Nre": 2,
        "Ned": 2,
        "Ped": 0.25,
        "C": 0.18,
        "d_attract": 0.05,
        "w_attract": 0.2,
        "h_repellant": 0.05,
        "w_repellant": 10.0,
    }

    # Cargar EXCLUSIVAMENTE datos de validación
    df_val = pd.read_csv(os.path.join(DATOS_DIR, "val.csv"))
    textos_val = df_val["es"].astype(str).tolist()
    refs_val = df_val["de"].astype(str).tolist()

    traductor = TraductorESDE(ruta_modelo="modelos/modelo_base")
    print(f"Iniciando Experimento 2 (BFO) sobre {len(textos_val)} oraciones de validación ({traductor.device})...")

    # Evaluar referencia del modelo base en validación (solo informativo para contraste en validación)
    with open(os.path.join(CONFIG_DIR, "config_base.json"), "r", encoding="utf-8") as f:
        cfg_base = json.load(f)

    evaluar_val = crear_evaluador_validacion(traductor, textos_val, refs_val, batch_size=64)
    obj_base_val, chrf_base_val, _ = evaluar_val(cfg_base)
    print(f"Referencia Modelo Base en validación: f(x)={obj_base_val:.4f} | chrF={chrf_base_val:.4f}")

    todos_registros = []
    resumen_ejecuciones = []
    mejor_global = None

    for idx, sem in enumerate(semillas, start=1):
        bfo = OptimizadorBFO(limites=limites, funcion_objetivo=evaluar_val, **hiperparams_bfo)
        res = bfo.optimizar(ejecucion_id=idx, semilla=sem)

        df_run = pd.DataFrame(res["registros"])
        df_run.to_csv(
            os.path.join(REGISTROS_DIR, f"exp2_bfo_ejecucion_{idx}_seed_{sem}.csv"),
            index=False,
            encoding="utf-8",
        )
        todos_registros.extend(res["registros"])

        resumen_ejecuciones.append({
            "Ejecución": idx,
            "Semilla": sem,
            "Mejor chrF en validación": res["mejor_chrf_validacion"],
            "Mejor f(x) en validación": res["mejor_objetivo"],
            "Iteraciones": res["iteraciones"],
            "Duración (s)": res["duracion_s"],
            "num_beams": res["mejores_parametros"]["num_beams"],
            "length_penalty": res["mejores_parametros"]["length_penalty"],
            "repetition_penalty": res["mejores_parametros"]["repetition_penalty"],
        })

        if mejor_global is None or res["mejor_objetivo"] < mejor_global["mejor_objetivo"]:
            mejor_global = res

    df_todo = pd.DataFrame(todos_registros)
    df_todo.to_csv(
        os.path.join(REGISTROS_DIR, "exp2_bfo_registros_completos.csv"),
        index=False,
        encoding="utf-8",
    )

    df_resumen = pd.DataFrame(resumen_ejecuciones)
    df_resumen.to_csv(
        os.path.join(TABLAS_DIR, "exp2_resumen_3_ejecuciones.csv"),
        index=False,
        encoding="utf-8",
    )

    # Estadísticas sobre los mejores valores de validación en las 3 ejecuciones
    chrfs_val = df_resumen["Mejor chrF en validación"].to_numpy(dtype=float)
    promedio_chrf = round(float(np.mean(chrfs_val)), 4)
    desv_std_chrf = round(float(np.std(chrfs_val, ddof=1)), 4)

    # Guardar configuración final seleccionada exclusivamente con validación
    config_opt = {
        "nombre": "Modelo optimizado por BFO (seleccionado en validación)",
        "num_beams": int(mejor_global["mejores_parametros"]["num_beams"]),
        "length_penalty": float(mejor_global["mejores_parametros"]["length_penalty"]),
        "repetition_penalty": float(mejor_global["mejores_parametros"]["repetition_penalty"]),
        "max_new_tokens": 128,
        "batch_size_inferencia": 32,
        "origen_seleccion": {
            "ejecucion": mejor_global["ejecucion"],
            "semilla": mejor_global["semilla"],
            "mejor_chrf_validacion": mejor_global["mejor_chrf_validacion"],
            "mejor_objetivo_validacion": mejor_global["mejor_objetivo"],
        },
    }
    with open(os.path.join(CONFIG_DIR, "config_optimizada.json"), "w", encoding="utf-8") as f:
        json.dump(config_opt, f, ensure_ascii=False, indent=2)

    # Guardar metadatos del presupuesto experimental de BFO
    meta_exp2 = {
        "experimento": "Experimento 2 - Optimización bioinspirada con BFO",
        "limites_busqueda": limites,
        "parametros_bfo": hiperparams_bfo,
        "semillas": semillas,
        "chrf_base_validacion": round(float(chrf_base_val), 4),
        "promedio_mejor_chrf_validacion": promedio_chrf,
        "desviacion_estandar_chrf_validacion": desv_std_chrf,
        "configuracion_seleccionada": config_opt,
    }
    with open(os.path.join(REGISTROS_DIR, "exp2_metadatos_bfo.json"), "w", encoding="utf-8") as f:
        json.dump(meta_exp2, f, ensure_ascii=False, indent=2)

    generar_graficas(df_todo, semillas)

    print("\n=== RESUMEN EXPERIMENTO 2 (3 EJECUCIONES BFO EN VALIDACIÓN) ===")
    print(df_resumen.to_string(index=False))
    print(f"\nPromedio mejor chrF validación: {promedio_chrf:.4f} ± {desv_std_chrf:.4f} (std)")
    print("Configuración final seleccionada:", config_opt["num_beams"], config_opt["length_penalty"], config_opt["repetition_penalty"])
    print("Gráficas guardadas en:", GRAFICAS_DIR)


if __name__ == "__main__":
    main()
