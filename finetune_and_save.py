"""
=====================================================================
XLNet QA - Fine-tuning en SQuAD 2.0 y guardado de pesos
=====================================================================
Este script:
1. Descarga xlnet-base-cased (preentrenado)
2. Le añade una cabeza de QA (2 salidas: start_logits, end_logits)
3. Fine-tunea en un subconjunto de SQuAD 2.0
4. Guarda el modelo fine-tuneado localmente

Ejecutar UNA VEZ:  python finetune_and_save.py
Luego app.py y xlnet_inference.py lo cargan del directorio local.

NOTA: Esto toma ~10-15 minutos en CPU, ~3 min con GPU.
=====================================================================
"""

import os
import ssl
import json
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import XLNetForQuestionAnsweringSimple, XLNetTokenizer
from transformers import get_linear_schedule_with_warmup

# Fix SSL certificates en macOS
ssl._create_default_https_context = ssl._create_unverified_context

# =====================================================================
# CONFIGURACIÓN
# =====================================================================
MODEL_NAME = "xlnet-base-cased"
OUTPUT_DIR = "./xlnet-qa-finetuned"       # Dónde guardar el modelo
NUM_TRAIN_EXAMPLES = 800                  # Ejemplos de entrenamiento (reducido para CPU)
NUM_VAL_EXAMPLES = 200                    # Ejemplos de validación
EPOCHS = 2                                # Épocas de entrenamiento
BATCH_SIZE = 4                            # Tamaño de batch (reducido para CPU)
LEARNING_RATE = 3e-5                      # Learning rate (típico para fine-tuning)
MAX_SEQ_LENGTH = 256                      # Máximo de tokens por secuencia (reducido)
MAX_ANSWER_LENGTH = 30                    # Máximo de tokens en la respuesta

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Dispositivo: {device}")


# =====================================================================
# PASO 1: DESCARGAR SQUAD 2.0
# =====================================================================
def download_squad():
    """Descarga SQuAD 2.0 train y dev sets."""
    import urllib.request

    urls = {
        "train": "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json",
        "dev": "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
    }

    for split, url in urls.items():
        filename = f"squad_{split}.json"
        if not os.path.exists(filename):
            print(f"Descargando SQuAD 2.0 {split}...")
            urllib.request.urlretrieve(url, filename)
            print(f"  Guardado en {filename}")
        else:
            print(f"  {filename} ya existe")

    return "squad_train.json", "squad_dev.json"


def parse_squad(filepath, max_examples=None):
    """
    Parsea el archivo JSON de SQuAD y extrae ejemplos.

    Cada ejemplo tiene:
    - context: el párrafo de texto
    - question: la pregunta
    - answer_text: texto de la respuesta (vacío si no tiene respuesta)
    - answer_start: posición del carácter donde empieza la respuesta
    - is_impossible: True si la pregunta no tiene respuesta en el contexto
    """
    with open(filepath, "r") as f:
        data = json.load(f)

    examples = []
    for article in data["data"]:
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]
            for qa in paragraph["qas"]:
                question = qa["question"]
                is_impossible = qa.get("is_impossible", False)

                if is_impossible:
                    answer_text = ""
                    answer_start = 0
                else:
                    if qa["answers"]:
                        answer = qa["answers"][0]
                        answer_text = answer["text"]
                        answer_start = answer["answer_start"]
                    else:
                        continue

                examples.append({
                    "context": context,
                    "question": question,
                    "answer_text": answer_text,
                    "answer_start": answer_start,
                    "is_impossible": is_impossible,
                })

                if max_examples and len(examples) >= max_examples:
                    return examples

    return examples


# =====================================================================
# PASO 2: DATASET DE PYTORCH
# =====================================================================
class SquadDataset(Dataset):
    """
    Dataset de PyTorch para SQuAD.

    Convierte cada ejemplo (contexto, pregunta, respuesta) en tensores
    que XLNet puede procesar:
    - input_ids: tokens numéricos
    - attention_mask: qué tokens son reales (1) vs padding (0)
    - token_type_ids: qué tokens son pregunta vs contexto
    - start_positions: índice del token donde EMPIEZA la respuesta
    - end_positions: índice del token donde TERMINA la respuesta
    """

    def __init__(self, examples, tokenizer, max_length=384):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.features = self._prepare_features()

    def _prepare_features(self):
        features = []
        skipped = 0

        for ex in self.examples:
            # Tokenizar pregunta + contexto
            encoding = self.tokenizer(
                ex["question"],
                ex["context"],
                max_length=self.max_length,
                truncation=True,
                padding="max_length",
                return_offsets_mapping=True,
                return_tensors="pt",
            )

            offset_mapping = encoding.pop("offset_mapping")[0].tolist()
            input_ids = encoding["input_ids"][0]

            if ex["is_impossible"]:
                # Sin respuesta: start=0, end=0 (apuntan al CLS/PAD)
                start_position = 0
                end_position = 0
            else:
                # Encontrar qué tokens corresponden a la respuesta
                answer_start_char = ex["answer_start"]
                answer_end_char = answer_start_char + len(ex["answer_text"])

                start_position = None
                end_position = None

                for idx, (offset_start, offset_end) in enumerate(offset_mapping):
                    if offset_start <= answer_start_char < offset_end:
                        start_position = idx
                    if offset_start < answer_end_char <= offset_end:
                        end_position = idx
                        break

                if start_position is None or end_position is None:
                    skipped += 1
                    continue

            features.append({
                "input_ids": encoding["input_ids"][0],
                "attention_mask": encoding["attention_mask"][0],
                "token_type_ids": encoding.get("token_type_ids", torch.zeros_like(encoding["input_ids"]))[0],
                "start_positions": torch.tensor(start_position, dtype=torch.long),
                "end_positions": torch.tensor(end_position, dtype=torch.long),
            })

        if skipped:
            print(f"  (Se omitieron {skipped} ejemplos donde la respuesta no mapea a tokens)")
        return features

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx]


# =====================================================================
# PASO 3: ENTRENAMIENTO
# =====================================================================
def train():
    print("=" * 60)
    print("  FINE-TUNING DE XLNET EN SQUAD 2.0")
    print("=" * 60)

    # --- Descargar SQuAD ---
    train_file, dev_file = download_squad()

    # --- Parsear ejemplos ---
    print(f"\nParseando {NUM_TRAIN_EXAMPLES} ejemplos de train...")
    train_examples = parse_squad(train_file, max_examples=NUM_TRAIN_EXAMPLES)
    print(f"  Obtenidos: {len(train_examples)}")

    print(f"Parseando {NUM_VAL_EXAMPLES} ejemplos de val...")
    val_examples = parse_squad(dev_file, max_examples=NUM_VAL_EXAMPLES)
    print(f"  Obtenidos: {len(val_examples)}")

    # --- Cargar tokenizador y modelo ---
    print(f"\nCargando {MODEL_NAME}...")
    tokenizer = XLNetTokenizer.from_pretrained(MODEL_NAME)
    model = XLNetForQuestionAnsweringSimple.from_pretrained(MODEL_NAME)
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parámetros: {total_params:,}")

    # --- Crear datasets ---
    print("\nPreparando datasets...")
    train_dataset = SquadDataset(train_examples, tokenizer, MAX_SEQ_LENGTH)
    val_dataset = SquadDataset(val_examples, tokenizer, MAX_SEQ_LENGTH)
    print(f"  Train features: {len(train_dataset)}")
    print(f"  Val features: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # --- Optimizer y scheduler ---
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    # --- Entrenamiento ---
    print(f"\nIniciando entrenamiento: {EPOCHS} épocas, {len(train_loader)} batches/época")
    print("-" * 60)

    best_val_loss = float("inf")

    for epoch in range(EPOCHS):
        # TRAIN
        model.train()
        train_loss = 0.0
        for batch_idx, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                token_type_ids=batch["token_type_ids"],
                start_positions=batch["start_positions"],
                end_positions=batch["end_positions"],
            )

            loss = outputs.loss
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            train_loss += loss.item()

            if (batch_idx + 1) % 50 == 0:
                avg = train_loss / (batch_idx + 1)
                print(f"  Epoch {epoch+1}/{EPOCHS} | Batch {batch_idx+1}/{len(train_loader)} | Loss: {avg:.4f}")

        train_loss /= len(train_loader)

        # VALIDATION
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    token_type_ids=batch["token_type_ids"],
                    start_positions=batch["start_positions"],
                    end_positions=batch["end_positions"],
                )
                val_loss += outputs.loss.item()

        val_loss /= len(val_loader)

        print(f"\n  Epoch {epoch+1}/{EPOCHS} COMPLETA | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # Guardar mejor modelo
            model.save_pretrained(OUTPUT_DIR)
            tokenizer.save_pretrained(OUTPUT_DIR)
            print(f"  >>> Mejor modelo guardado en {OUTPUT_DIR}/")

        print("-" * 60)

    # --- Prueba rápida ---
    print("\n" + "=" * 60)
    print("  PRUEBA RÁPIDA DEL MODELO FINE-TUNEADO")
    print("=" * 60)

    model.eval()
    test_context = "Albert Einstein was born in Ulm, Germany, on March 14, 1879. He developed the theory of relativity."
    test_questions = [
        "Where was Einstein born?",
        "When was Einstein born?",
        "What did Einstein develop?",
    ]

    for q in test_questions:
        inputs = tokenizer(q, test_context, return_tensors="pt", max_length=384, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        start = torch.argmax(outputs.start_logits, dim=1).item()
        end = torch.argmax(outputs.end_logits, dim=1).item()
        if end < start:
            end = start

        answer = tokenizer.decode(inputs["input_ids"][0][start:end + 1], skip_special_tokens=True)
        print(f"  Q: {q}")
        print(f"  A: {answer}")
        print()

    print(f"Modelo guardado en: {OUTPUT_DIR}/")
    print("Ahora puedes ejecutar: streamlit run app.py")


if __name__ == "__main__":
    train()
