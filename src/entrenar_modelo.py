import os
import json
import time
import random
import platform
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import MarianMTModel, MarianTokenizer

MODELO_PREENTRENADO = "Helsinki-NLP/opus-mt-es-de"
DIR_MODELO_BASE = "modelos/modelo_base"
DATOS_DIR = "experimentos/datos_evaluacion"
CONFIG_DIR = "experimentos/configuraciones"


def fijar_semilla(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CorpusParaleloDataset(Dataset):
    def __init__(self, textos_es: list[str], textos_de: list[str]):
        self.textos_es = textos_es
        self.textos_de = textos_de

    def __len__(self):
        return len(self.textos_es)

    def __getitem__(self, idx):
        return self.textos_es[idx], self.textos_de[idx]


def crear_collate_fn(tokenizer, max_length: int = 128):
    def collate_fn(batch):
        es_batch = [item[0] for item in batch]
        de_batch = [item[1] for item in batch]

        entradas = tokenizer(
            es_batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        objetivos = tokenizer(
            text_target=de_batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        labels = objetivos["input_ids"]
        labels[labels == tokenizer.pad_token_id] = -100
        entradas["labels"] = labels
        return entradas

    return collate_fn


def evaluar_perdida(model, dataloader, device) -> float:
    model.eval()
    perdida_total = 0.0
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            perdida_total += outputs.loss.item()
    return perdida_total / max(len(dataloader), 1)


def main():
    seed = 42
    epocas = 3
    batch_size = 16
    lr = 2e-5
    weight_decay = 0.01
    max_length = 128

    fijar_semilla(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Entrenando en dispositivo: {device}")

    df_train = pd.read_csv(os.path.join(DATOS_DIR, "train.csv"))
    df_val = pd.read_csv(os.path.join(DATOS_DIR, "val.csv"))

    tokenizer = MarianTokenizer.from_pretrained(MODELO_PREENTRENADO)
    model = MarianMTModel.from_pretrained(MODELO_PREENTRENADO).to(device)

    ds_train = CorpusParaleloDataset(df_train["es"].tolist(), df_train["de"].tolist())
    ds_val = CorpusParaleloDataset(df_val["es"].tolist(), df_val["de"].tolist())

    collate = crear_collate_fn(tokenizer, max_length=max_length)
    dl_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True, collate_fn=collate)
    dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, collate_fn=collate)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = len(dl_train) * epocas
    warmup_steps = max(1, int(0.1 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        return max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup_steps)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    val_loss_inicial = evaluar_perdida(model, dl_val, device)
    print(f"Época 0 (antes de ajuste) | Val Loss: {val_loss_inicial:.4f}")

    mejor_val_loss = val_loss_inicial
    mejor_epoca = 0
    historial = [{"epoca": 0, "train_loss": None, "val_loss": round(val_loss_inicial, 4)}]

    os.makedirs(DIR_MODELO_BASE, exist_ok=True)
    # Guardar inicialmente por si el modelo preentrenado sin cambios tuviera menor pérdida
    model.save_pretrained(DIR_MODELO_BASE)
    tokenizer.save_pretrained(DIR_MODELO_BASE)

    t_inicio = time.perf_counter()

    for epoca in range(1, epocas + 1):
        model.train()
        train_loss_acum = 0.0

        for batch in dl_train:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            train_loss_acum += loss.item()

        train_loss = train_loss_acum / len(dl_train)
        val_loss = evaluar_perdida(model, dl_val, device)
        print(f"Época {epoca}/{epocas} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        historial.append({
            "epoca": epoca,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
        })

        if val_loss < mejor_val_loss:
            mejor_val_loss = val_loss
            mejor_epoca = epoca
            model.save_pretrained(DIR_MODELO_BASE)
            tokenizer.save_pretrained(DIR_MODELO_BASE)

    duracion = round(time.perf_counter() - t_inicio, 2)

    # Guardar configuración de decodificación del modelo base
    config_base = {
        "nombre": "Modelo base (decodificación voraz inicial)",
        "num_beams": 1,
        "length_penalty": 1.0,
        "repetition_penalty": 1.0,
        "max_new_tokens": 128,
        "batch_size_inferencia": 32,
    }
    os.makedirs(CONFIG_DIR, exist_ok=True)
    with open(os.path.join(CONFIG_DIR, "config_base.json"), "w", encoding="utf-8") as f:
        json.dump(config_base, f, ensure_ascii=False, indent=2)

    # Guardar documentación completa del entrenamiento para el artículo IEEE
    info_entrenamiento = {
        "modelo_preentrenado": MODELO_PREENTRENADO,
        "arquitectura": model.config.model_type,
        "num_parametros": int(sum(p.numel() for p in model.parameters())),
        "ruta_guardado": DIR_MODELO_BASE,
        "semilla": seed,
        "hiperparametros": {
            "epocas": epocas,
            "pasos_totales": total_steps,
            "batch_size": batch_size,
            "learning_rate": lr,
            "weight_decay": weight_decay,
            "optimizador": "AdamW",
            "scheduler": "Linear warmup (10%) + decaimiento lineal",
            "max_length": max_length,
        },
        "mejor_epoca_guardada": mejor_epoca,
        "mejor_val_loss": round(mejor_val_loss, 4),
        "tiempo_entrenamiento_s": duracion,
        "hardware": {
            "dispositivo": str(device),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "sistema": platform.platform(),
        },
        "historial_perdida": historial,
    }
    with open(os.path.join(CONFIG_DIR, "entrenamiento_modelo_base.json"), "w", encoding="utf-8") as f:
        json.dump(info_entrenamiento, f, ensure_ascii=False, indent=2)

    print("\n=== ENTRENAMIENTO COMPLETADO ===")
    print(json.dumps(info_entrenamiento, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
