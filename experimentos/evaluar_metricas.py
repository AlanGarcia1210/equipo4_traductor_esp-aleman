import argparse
import json
import pandas as pd
import sacrebleu
from sacrebleu.metrics import BLEU, CHRF


def evaluar_corpus(traducciones: list[str], referencias: list[str]) -> dict:
    """Calcula BLEU (tokenize='13a') y chrF con SacreBLEU sobre un corpus completo."""
    if len(traducciones) != len(referencias):
        raise ValueError(
            f"Cantidad distinta de traducciones ({len(traducciones)}) "
            f"y referencias ({len(referencias)})."
        )

    bleu = BLEU(tokenize="13a")
    chrf = CHRF()

    score_bleu = bleu.corpus_score(traducciones, [referencias])
    score_chrf = chrf.corpus_score(traducciones, [referencias])

    return {
        "bleu": round(float(score_bleu.score), 4),
        "chrf": round(float(score_chrf.score), 4),
        "sacrebleu_version": sacrebleu.__version__,
        "bleu_signature": str(bleu.get_signature()),
        "chrf_signature": str(chrf.get_signature()),
        "num_oraciones": len(referencias),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evalúa BLEU y chrF a partir de un CSV con columnas 'de_ref' y 'de_pred'."
    )
    parser.add_argument("--archivo", required=True, help="Ruta al CSV de traducciones.")
    parser.add_argument("--col_ref", default="de_ref", help="Nombre de columna de referencia.")
    parser.add_argument("--col_pred", default="de_pred", help="Nombre de columna predicha.")
    args = parser.parse_args()

    df = pd.read_csv(args.archivo)
    res = evaluar_corpus(
        df[args.col_pred].fillna("").astype(str).tolist(),
        df[args.col_ref].fillna("").astype(str).tolist(),
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
