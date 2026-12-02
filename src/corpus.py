import os
import re
import json
import zipfile
import unicodedata
import requests
import pandas as pd
from sklearn.model_selection import train_test_split

DATOS_DIR = "experimentos/datos_evaluacion"
OPUS_API_URL = (
    "https://opus.nlpl.eu/opusapi/"
    "?corpus=Tatoeba&source=de&target=es&preprocessing=moses&version=latest"
)


def normalizar_texto(texto: str) -> str:
    """Limpia espacios, caracteres de control y normaliza Unicode a NFC."""
    if not isinstance(texto, str):
        return ""
    texto = unicodedata.normalize("NFC", texto)
    texto = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def clave_deduplicacion(texto: str) -> str:
    """Genera una firma normalizada (sin mayúsculas, acentos ni puntuación)
    para detectar variantes equivalentes y evitar fugas entre particiones."""
    texto = unicodedata.normalize("NFKD", texto.lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    texto = re.sub(r"[^\w\s]", "", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def descargar_tatoeba_opus(destino_zip: str) -> dict:
    """Consulta la API de OPUS para obtener metadatos oficiales y descargar el corpus."""
    print("Consultando API oficial de OPUS (Tatoeba de-es)...")
    resp = requests.get(OPUS_API_URL, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    corpora = data.get("corpora", [])
    candidatos = [c for c in corpora if str(c.get("url", "")).endswith(".zip")]
    if not candidatos:
        raise RuntimeError("No se encontró un paquete Moses .zip en OPUS para Tatoeba de-es.")

    # Priorizar la versión marcada como latest
    seleccion = next((c for c in candidatos if str(c.get("latest")).lower() == "true"), candidatos[0])
    url_descarga = seleccion["url"]

    print(f"Descargando desde: {url_descarga}")
    with requests.get(url_descarga, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(destino_zip, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

    return {
        "nombre": "Tatoeba (OPUS)",
        "fuente": "OPUS - The Open Parallel Corpus (https://opus.nlpl.eu/)",
        "version": seleccion.get("version", "latest"),
        "url_descarga": url_descarga,
        "licencia": seleccion.get("license") or "CC-BY 2.0 FR (Tatoeba / OPUS)",
    }


def extraer_pares(ruta_zip: str) -> pd.DataFrame:
    """Extrae los archivos paralelos .es y .de del paquete Moses."""
    with zipfile.ZipFile(ruta_zip, "r") as zf:
        archivos = zf.namelist()
        archivo_es = next((a for a in archivos if a.endswith(".es")), None)
        archivo_de = next((a for a in archivos if a.endswith(".de")), None)
        if not archivo_es or not archivo_de:
            raise RuntimeError(f"No se encontraron archivos .es y .de en el ZIP: {archivos}")

        with zf.open(archivo_es) as f_es, zf.open(archivo_de) as f_de:
            lineas_es = [line.decode("utf-8", errors="ignore").strip() for line in f_es]
            lineas_de = [line.decode("utf-8", errors="ignore").strip() for line in f_de]

    if len(lineas_es) != len(lineas_de):
        raise ValueError("Los archivos paralelos .es y .de tienen distinta cantidad de líneas.")

    return pd.DataFrame({"es": lineas_es, "de": lineas_de})


def limpiar_y_dividir(
    df_raw: pd.DataFrame,
    n_muestra: int = 2000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Aplica limpieza, filtros de calidad, deduplicación antifuga y división 80/10/10."""
    conteos = {"originales": int(len(df_raw))}

    df = df_raw.copy()
    df["es"] = df["es"].apply(normalizar_texto)
    df["de"] = df["de"].apply(normalizar_texto)

    # 1. Eliminar vacíos y pares idénticos entre idiomas
    df = df[(df["es"] != "") & (df["de"] != "")]
    df = df[df["es"].str.lower() != df["de"].str.lower()]
    conteos["tras_vacios_e_identicos"] = int(len(df))

    # 2. Filtrar longitud en palabras y proporción de longitud
    palabras_es = df["es"].str.split().str.len()
    palabras_de = df["de"].str.split().str.len()
    ratio = palabras_es / palabras_de.replace(0, 1)

    mask_calidad = (
        (palabras_es >= 4) & (palabras_es <= 35) &
        (palabras_de >= 4) & (palabras_de <= 35) &
        (ratio >= 0.4) & (ratio <= 2.5)
    )
    df = df[mask_calidad].copy()
    conteos["tras_filtros_longitud"] = int(len(df))

    # 3. Eliminación estricta de duplicados y variantes equivalentes
    df["clave_es"] = df["es"].apply(clave_deduplicacion)
    df["clave_de"] = df["de"].apply(clave_deduplicacion)
    df = df[(df["clave_es"] != "") & (df["clave_de"] != "")]
    df = df.drop_duplicates(subset=["clave_es"]).drop_duplicates(subset=["clave_de"])
    conteos["tras_deduplicacion_estricta"] = int(len(df))

    # 4. Muestreo reproducible del subconjunto de trabajo
    if len(df) < n_muestra:
        n_muestra = len(df)
    df_trabajo = df.sample(n=n_muestra, random_state=seed).reset_index(drop=True)
    df_trabajo["id"] = range(1, len(df_trabajo) + 1)
    df_trabajo = df_trabajo[["id", "es", "de", "clave_es", "clave_de"]]
    conteos["subconjunto_trabajo"] = int(len(df_trabajo))

    # 5. Partición independiente 80% entrenamiento, 10% validación, 10% prueba
    df_train, df_temp = train_test_split(df_trabajo, test_size=0.20, random_state=seed)
    df_val, df_test = train_test_split(df_temp, test_size=0.50, random_state=seed)

    # Verificación formal de fuga cero entre particiones
    assert set(df_train["clave_es"]).isdisjoint(set(df_val["clave_es"])), "Fuga ES train-val"
    assert set(df_train["clave_es"]).isdisjoint(set(df_test["clave_es"])), "Fuga ES train-test"
    assert set(df_val["clave_es"]).isdisjoint(set(df_test["clave_es"])), "Fuga ES val-test"
    assert set(df_train["clave_de"]).isdisjoint(set(df_test["clave_de"])), "Fuga DE train-test"

    cols = ["id", "es", "de"]
    df_train = df_train[cols].reset_index(drop=True)
    df_val = df_val[cols].reset_index(drop=True)
    df_test = df_test[cols].reset_index(drop=True)

    conteos["entrenamiento"] = int(len(df_train))
    conteos["validacion"] = int(len(df_val))
    conteos["prueba"] = int(len(df_test))

    return df_train, df_val, df_test, conteos


def main():
    os.makedirs(DATOS_DIR, exist_ok=True)
    ruta_zip = os.path.join(DATOS_DIR, "tatoeba_de_es.zip")

    info_fuente = descargar_tatoeba_opus(ruta_zip)
    df_raw = extraer_pares(ruta_zip)
    df_train, df_val, df_test, conteos = limpiar_y_dividir(df_raw, n_muestra=2000, seed=42)

    df_train.to_csv(os.path.join(DATOS_DIR, "train.csv"), index=False, encoding="utf-8")
    df_val.to_csv(os.path.join(DATOS_DIR, "val.csv"), index=False, encoding="utf-8")
    df_test.to_csv(os.path.join(DATOS_DIR, "test.csv"), index=False, encoding="utf-8")

    # Eliminar el ZIP bruto para mantener ligero el repositorio
    if os.path.exists(ruta_zip):
        os.remove(ruta_zip)

    ejemplos = df_train.head(5)[["es", "de"]].to_dict(orient="records")
    metadatos = {
        "fuente": info_fuente,
        "semilla_division": 42,
        "reglas_limpieza": [
            "Normalización Unicode NFC y eliminación de caracteres de control.",
            "Eliminación de pares vacíos o idénticos en ambos idiomas.",
            "Filtro de longitud entre 4 y 35 palabras por oración y relación de longitud [0.4, 2.5].",
            "Eliminación estricta de duplicados y variantes equivalentes (minúsculas, sin acentos ni puntuación) en ES y DE.",
            "Verificación automática de intersección vacía entre entrenamiento, validación y prueba."
        ],
        "conteos": conteos,
        "cinco_ejemplos_entrenamiento": ejemplos,
    }

    ruta_meta = os.path.join(DATOS_DIR, "metadatos_corpus.json")
    with open(ruta_meta, "w", encoding="utf-8") as f:
        json.dump(metadatos, f, ensure_ascii=False, indent=2)

    print("\n=== RESUMEN DEL CORPUS ===")
    print(json.dumps(metadatos, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
