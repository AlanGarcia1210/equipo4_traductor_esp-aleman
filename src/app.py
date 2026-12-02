import os
import sys
import json
import argparse
import gradio as gr

sys.path.insert(0, os.getcwd())
from src.traductor import TraductorESDE

CONFIG_DIR = "experimentos/configuraciones"
RUTA_MODELO = "modelos/modelo_base"


def cargar_configuraciones():
    with open(os.path.join(CONFIG_DIR, "config_base.json"), "r", encoding="utf-8") as f:
        cfg_base = json.load(f)
    with open(os.path.join(CONFIG_DIR, "config_optimizada.json"), "r", encoding="utf-8") as f:
        cfg_opt = json.load(f)
    return cfg_base, cfg_opt


print("Cargando modelo MarianMT ajustado (Español -> Alemán)...")
traductor = TraductorESDE(ruta_modelo=RUTA_MODELO)
CFG_BASE, CFG_OPT = cargar_configuraciones()


def formatear_config(cfg: dict) -> str:
    lp = cfg["length_penalty"] if cfg["num_beams"] > 1 else "N/A (greedy)"
    return (
        f"Configuración: {cfg['nombre']}\n"
        f"Modelo: MarianMT (Helsinki-NLP/opus-mt-es-de ajustado)\n"
        f"Dispositivo: {traductor.device.upper()}\n"
        f"Parámetros -> num_beams={cfg['num_beams']} | "
        f"length_penalty={lp} | repetition_penalty={cfg['repetition_penalty']}"
    )


def ejecutar_traduccion(texto_es: str, modo: str):
    texto_limpio = (texto_es or "").strip()
    if not texto_limpio:
        return "Alemán (de)", "", "Ingresa una oración o párrafo en español para traducir."

    if modo == "Optimizada por BFO":
        cfg = CFG_OPT
        trads, t_s = traductor.traducir_lote(
            [texto_limpio],
            num_beams=cfg["num_beams"],
            length_penalty=cfg["length_penalty"],
            repetition_penalty=cfg["repetition_penalty"],
            batch_size=1,
            max_new_tokens=cfg["max_new_tokens"],
        )
        info = f"{formatear_config(cfg)}\nTiempo de inferencia: {t_s:.4f} s"
        return "Alemán (de)", trads[0], info

    if modo == "Modelo base (inicial)":
        cfg = CFG_BASE
        trads, t_s = traductor.traducir_lote(
            [texto_limpio],
            num_beams=cfg["num_beams"],
            length_penalty=cfg["length_penalty"],
            repetition_penalty=cfg["repetition_penalty"],
            batch_size=1,
            max_new_tokens=cfg["max_new_tokens"],
        )
        info = f"{formatear_config(cfg)}\nTiempo de inferencia: {t_s:.4f} s"
        return "Alemán (de)", trads[0], info

    # Modo comparativo (Base vs BFO)
    trads_b, t_b = traductor.traducir_lote(
        [texto_limpio],
        num_beams=CFG_BASE["num_beams"],
        length_penalty=CFG_BASE["length_penalty"],
        repetition_penalty=CFG_BASE["repetition_penalty"],
        batch_size=1,
        max_new_tokens=CFG_BASE["max_new_tokens"],
    )
    trads_o, t_o = traductor.traducir_lote(
        [texto_limpio],
        num_beams=CFG_OPT["num_beams"],
        length_penalty=CFG_OPT["length_penalty"],
        repetition_penalty=CFG_OPT["repetition_penalty"],
        batch_size=1,
        max_new_tokens=CFG_OPT["max_new_tokens"],
    )
    salida_comp = (
        f"[Optimizada por BFO]: {trads_o[0]}\n\n"
        f"[Modelo base]: {trads_b[0]}"
    )
    info_comp = (
        f"Comparación activa ({traductor.device.upper()})\n"
        f"• Optimizada BFO -> num_beams={CFG_OPT['num_beams']}, "
        f"length_penalty={CFG_OPT['length_penalty']}, "
        f"repetition_penalty={CFG_OPT['repetition_penalty']} ({t_o:.4f} s)\n"
        f"• Base -> num_beams={CFG_BASE['num_beams']}, "
        f"repetition_penalty={CFG_BASE['repetition_penalty']} ({t_b:.4f} s)"
    )
    return "Alemán (de)", salida_comp, info_comp


def construir_interfaz():
    ejemplos_nuevos = [
        ["Mañana presentaré mi proyecto final de inteligencia artificial en la universidad.", "Optimizada por BFO"],
        ["¿Podrías recomendarme un buen libro para aprender a programar en Python?", "Optimizada por BFO"],
        ["Aunque el clima estaba muy frío, decidimos caminar por el centro histórico.", "Comparar Base vs. BFO"],
    ]

    with gr.Blocks(title="Traductor Español → Alemán (BFO)") as demo:
        gr.Markdown(
            "# Traductor Automático Español → Alemán (Optimizado con BFO)\n"
            "**Equipo 4** · Tecnologías del Lenguaje Natural y Algoritmos Bioinspirados  \n"
            "Modelo neuronal **MarianMT** ajustado con corpus Tatoeba (OPUS) y parámetros de decodificación "
            "optimizados mediante **Alimentación Bacteriana (BFO)**."
        )

        with gr.Row():
            with gr.Column(scale=1):
                entrada_es = gr.Textbox(
                    label="Texto de entrada (Español)",
                    placeholder="Escribe aquí cualquier texto nuevo en español...",
                    lines=4,
                )
                selector_modo = gr.Radio(
                    choices=[
                        "Optimizada por BFO",
                        "Modelo base (inicial)",
                        "Comparar Base vs. BFO",
                    ],
                    value="Optimizada por BFO",
                    label="Configuración del traductor",
                )
                btn_traducir = gr.Button("Traducir al alemán", variant="primary")

            with gr.Column(scale=1):
                idioma_destino = gr.Textbox(
                    label="Idioma de destino",
                    value="Alemán (de)",
                    interactive=False,
                )
                salida_de = gr.Textbox(
                    label="Traducción generada",
                    lines=4,
                    interactive=False,
                )
                detalles_cfg = gr.Textbox(
                    label="Configuración utilizada y tiempo de inferencia",
                    lines=4,
                    interactive=False,
                )

        gr.Examples(
            examples=ejemplos_nuevos,
            inputs=[entrada_es, selector_modo],
            label="Textos nuevos de prueba (fuera del corpus)",
        )

        btn_traducir.click(
            fn=ejecutar_traduccion,
            inputs=[entrada_es, selector_modo],
            outputs=[idioma_destino, salida_de, detalles_cfg],
        )

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="Crea un enlace público temporal (útil en Colab).")
    args = parser.parse_args()

    app = construir_interfaz()
    app.launch(share=args.share)
