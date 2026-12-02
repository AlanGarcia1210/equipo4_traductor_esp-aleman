import os
import sys
import json
import time
from datetime import datetime
import requests
import pandas as pd

sys.path.insert(0, os.getcwd())
from experimentos.evaluar_metricas import evaluar_corpus

DATOS_DIR = "experimentos/datos_evaluacion"
REGISTROS_DIR = "experimentos/registros"
TABLAS_DIR = "experimentos/tablas"


def _llamar_google_gtx(texto: str) -> str:
    """Consulta el endpoint público gtx de Google Translate."""
    url = "https://translate.googleapis.com/translate_a/single"
    params = {
        "client": "gtx",
        "sl": "es",
        "tl": "de",
        "dt": "t",
        "q": texto,
    }
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, params=params, headers=headers, timeout=20)
    if resp.status_code == 429:
        raise RuntimeError("HTTP 429: Límite de peticiones alcanzado en esta IP.")
    resp.raise_for_status()
    data = resp.json()
    return "".join(seg[0] for seg in data[0] if seg and seg[0])


def traducir_google_lotes(textos_es: list[str], tam_lote: int = 10, pausa: float = 1.0) -> list[str]:
    """Traduce en lotes de 10 oraciones (solo 20 peticiones para 200 oraciones)
    verificando alineación exacta 1 a 1."""
    resultados = []
    total = len(textos_es)

    for inicio in range(0, total, tam_lote):
        lote = textos_es[inicio : inicio + tam_lote]
        bloque = "\n".join(lote)

        trad_bloque = _llamar_google_gtx(bloque)
        lineas = [l.strip() for l in trad_bloque.split("\n") if l.strip()]

        if len(lineas) == len(lote):
            resultados.extend(lineas)
        else:
            # Si cambia el número de saltos de línea, traducir individualmente ese lote
            for oracion in lote:
                resultados.append(_llamar_google_gtx(oracion).strip())
                time.sleep(0.3)

        progreso = min(inicio + tam_lote, total)
        if progreso % 50 == 0 or progreso == total:
            print(f"  Google Translate: {progreso}/{total} oraciones traducidas...")
        time.sleep(pausa)

    return resultados


def seleccionar_5_ejemplos_cualitativos(df: pd.DataFrame) -> pd.DataFrame:
    """Selecciona 5 oraciones con longitudes y estructuras variadas,
    priorizando casos donde el modelo base y el optimizado difieren."""
    df_tmp = df.copy()
    df_tmp["n_palabras"] = df_tmp["es"].str.split().str.len()
    df_tmp["difiere"] = df_tmp["de_base"].str.strip() != df_tmp["de_optimizado"].str.strip()
    df_tmp["es_pregunta"] = df_tmp["es"].str.contains(r"\?|¿", regex=True)

    candidatos = df_tmp[df_tmp["difiere"]].copy()
    if len(candidatos) < 5:
        candidatos = df_tmp.copy()

    seleccionados_idx = []

    def elegir_primero(subdf):
        for idx in subdf.index:
            if idx not in seleccionados_idx:
                seleccionados_idx.append(idx)
                return True
        return False

    # 1. Oración corta
    elegir_primero(candidatos.sort_values("n_palabras"))
    # 2. Oración interrogativa
    elegir_primero(candidatos[candidatos["es_pregunta"]].sort_values("n_palabras"))
    # 3. Oración mediana (~10 palabras)
    med = candidatos.iloc[(candidatos["n_palabras"] - 10).abs().argsort()]
    elegir_primero(med)
    # 4. Oración larga
    elegir_primero(candidatos.sort_values("n_palabras", ascending=False))
    # 5. Oración compuesta (con coma)
    comp = candidatos[candidatos["es"].str.contains(",", regex=False)].sort_values(
        "n_palabras", ascending=False
    )
    elegir_primero(comp)

    for idx in candidatos.index:
        if len(seleccionados_idx) == 5:
            break
        if idx not in seleccionados_idx:
            seleccionados_idx.append(idx)

    cols = ["id", "es", "de_ref", "de_base", "de_optimizado", "de_externo"]
    return df_tmp.loc[seleccionados_idx, cols].reset_index(drop=True)


def main():
    df_base = pd.read_csv(os.path.join(DATOS_DIR, "traducciones_base_test.csv"))
    df_opt = pd.read_csv(os.path.join(DATOS_DIR, "traducciones_optimizado_test.csv"))

    textos_es = df_base["es"].astype(str).tolist()
    refs_de = df_base["de_ref"].astype(str).tolist()
    trads_base = df_base["de_pred"].astype(str).tolist()
    trads_opt = df_opt["de_pred"].astype(str).tolist()

    met_base = evaluar_corpus(trads_base, refs_de)
    met_opt = evaluar_corpus(trads_opt, refs_de)

    ruta_manual = os.path.join(DATOS_DIR, "traducciones_externo_manual.txt")
    fecha_consulta = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    nombre_externo = "Google Translate"

    if os.path.exists(ruta_manual):
        print(f"Cargando traducciones externas desde archivo manual: {ruta_manual}")
        with open(ruta_manual, "r", encoding="utf-8") as f:
            trads_ext = [line.strip() for line in f if line.strip()]
        if len(trads_ext) != len(textos_es):
            raise ValueError(
                f"El archivo manual tiene {len(trads_ext)} líneas, pero se esperaban {len(textos_es)}."
            )
    else:
        print("=== EXPERIMENTO 5: Consultando Google Translate por lotes ===")
        try:
            trads_ext = traducir_google_lotes(textos_es, tam_lote=10, pausa=1.0)
        except Exception as e:
            ruta_export = os.path.join(DATOS_DIR, "test_es_para_externo.txt")
            with open(ruta_export, "w", encoding="utf-8") as f:
                f.write("\n".join(textos_es))
            print(f"\nNo fue posible consultar Google Translate desde esta IP de Colab: {e}")
            print(f"Se exportaron las 200 oraciones en: {ruta_export}")
            print(
                "Plan B rápido: traduce ese archivo en Google Translate o DeepL web, "
                f"guarda las 200 líneas traducidas en '{ruta_manual}' y vuelve a ejecutar este script."
            )
            return

    met_ext = evaluar_corpus(trads_ext, refs_de)

    df_ext_out = pd.DataFrame({
        "id": df_base["id"],
        "es": textos_es,
        "de_ref": refs_de,
        "de_pred": trads_ext,
    })
    df_ext_out.to_csv(
        os.path.join(DATOS_DIR, "traducciones_externo_google_test.csv"),
        index=False,
        encoding="utf-8",
    )

    df_exp5 = pd.DataFrame([
        {"Sistema": "Modelo propio base (MarianMT ajustado)", "BLEU": met_base["bleu"], "chrF": met_base["chrf"]},
        {"Sistema": "Modelo propio optimizado (MarianMT + BFO)", "BLEU": met_opt["bleu"], "chrF": met_opt["chrf"]},
        {"Sistema": f"Traductor externo ({nombre_externo})", "BLEU": met_ext["bleu"], "chrF": met_ext["chrf"]},
    ])
    df_exp5.to_csv(
        os.path.join(TABLAS_DIR, "exp5_comparacion_traductor_externo.csv"),
        index=False,
        encoding="utf-8",
    )

    reg_exp5 = {
        "experimento": "Experimento 5 - Comparación con traductor existente",
        "traductor_externo": nombre_externo,
        "fecha_consulta": fecha_consulta,
        "num_oraciones_evaluadas": len(textos_es),
        "metricas_externo": met_ext,
        "tabla_comparativa": df_exp5.to_dict(orient="records"),
    }
    with open(os.path.join(REGISTROS_DIR, "exp5_registro.json"), "w", encoding="utf-8") as f:
        json.dump(reg_exp5, f, ensure_ascii=False, indent=2)

    print("\n=== TABLA EXPERIMENTO 5 (COMPARACIÓN CON TRADUCTOR EXTERNO) ===")
    print(f"Sistema externo: {nombre_externo} | Fecha: {fecha_consulta}")
    print(df_exp5.to_string(index=False))

    # Experimento 4: 5 ejemplos cualitativos
    df_combinado = pd.DataFrame({
        "id": df_base["id"],
        "es": textos_es,
        "de_ref": refs_de,
        "de_base": trads_base,
        "de_optimizado": trads_opt,
        "de_externo": trads_ext,
    })
    df_exp4 = seleccionar_5_ejemplos_cualitativos(df_combinado)
    df_exp4.to_csv(
        os.path.join(TABLAS_DIR, "exp4_comparacion_cualitativa.csv"),
        index=False,
        encoding="utf-8",
    )

    print("\n=== EXPERIMENTO 4: 5 EJEMPLOS PARA ANÁLISIS CUALITATIVO ===")
    for idx, row in df_exp4.iterrows():
        print(f"\nEjemplo {idx + 1} (ID {row['id']}):")
        print(f"  ES (original):   {row['es']}")
        print(f"  DE (referencia): {row['de_ref']}")
        print(f"  DE (base):       {row['de_base']}")
        print(f"  DE (BFO opt):    {row['de_optimizado']}")
        print(f"  DE (externo):    {row['de_externo']}")


if __name__ == "__main__":
    main()
