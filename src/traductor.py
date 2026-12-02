import time
import torch
from transformers import MarianMTModel, MarianTokenizer


class TraductorESDE:
    """Envoltorio modular para inferencia con MarianMT (Español -> Alemán)
    con control directo sobre parámetros de decodificación."""

    def __init__(self, ruta_modelo: str = "modelos/modelo_base", device: str | None = None):
        self.ruta_modelo = ruta_modelo
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = MarianTokenizer.from_pretrained(ruta_modelo)
        self.model = MarianMTModel.from_pretrained(ruta_modelo).to(self.device)
        # Evita conflictos de advertencia entre max_length por defecto y max_new_tokens
        self.model.generation_config.max_length = None
        self.model.eval()

    def traducir_lote(
        self,
        textos: list[str],
        num_beams: int = 1,
        length_penalty: float = 1.0,
        repetition_penalty: float = 1.0,
        batch_size: int = 32,
        max_new_tokens: int = 128,
    ) -> tuple[list[str], float]:
        """Traduce una lista de oraciones en español al alemán y mide el tiempo total (s)."""
        traducciones = []
        num_beams = int(round(num_beams))

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "num_beams": num_beams,
            "repetition_penalty": float(repetition_penalty),
            "do_sample": False,
        }
        if num_beams > 1:
            gen_kwargs["length_penalty"] = float(length_penalty)
            gen_kwargs["early_stopping"] = True

        if self.device == "cuda":
            torch.cuda.synchronize()
        t_inicio = time.perf_counter()

        with torch.no_grad():
            for i in range(0, len(textos), batch_size):
                lote = textos[i : i + batch_size]
                entradas = self.tokenizer(
                    lote,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=128,
                ).to(self.device)

                salidas = self.model.generate(**entradas, **gen_kwargs)
                decodificadas = self.tokenizer.batch_decode(
                    salidas, skip_special_tokens=True
                )
                traducciones.extend([t.strip() for t in decodificadas])

        if self.device == "cuda":
            torch.cuda.synchronize()
        duracion = round(time.perf_counter() - t_inicio, 4)
        return traducciones, duracion

    def traducir_texto(
        self,
        texto: str,
        num_beams: int = 1,
        length_penalty: float = 1.0,
        repetition_penalty: float = 1.0,
    ) -> str:
        """Traduce una sola cadena de texto (útil para la interfaz en vivo)."""
        res, _ = self.traducir_lote(
            [texto],
            num_beams=num_beams,
            length_penalty=length_penalty,
            repetition_penalty=repetition_penalty,
            batch_size=1,
        )
        return res[0]
