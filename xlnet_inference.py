"""
=====================================================================
XLNet - Question Answering: Módulo de Inferencia
=====================================================================
Proyecto Final - Procesamiento de Datos Secuenciales
Maestría en Inteligencia Artificial - UAO 2026-1

Artículo base: "XLNet: Generalized Autoregressive Pretraining
                for Language Understanding" (Yang et al., NeurIPS 2019)
Repositorio:   https://github.com/zihangdai/xlnet

=====================================================================
¿QUÉ HACE ESTE ARCHIVO?
=====================================================================
Este módulo implementa el pipeline COMPLETO de inferencia de XLNet
para la tarea de Question Answering (QA) extractivo.

QA Extractivo = dada una PREGUNTA y un CONTEXTO (párrafo de texto),
el modelo encuentra la RESPUESTA dentro del contexto señalando
la posición de inicio y fin.

    Contexto: "Einstein nació en Ulm, Alemania, en 1879."
    Pregunta: "¿Dónde nació Einstein?"
    Respuesta: "Ulm, Alemania"  ← el modelo señala posición [20:34]

=====================================================================
¿QUÉ ES XLNET? (Resumen para entender el código)
=====================================================================

XLNet es un modelo de lenguaje preentrenado que combina las ventajas
de dos enfoques anteriores:

  GPT (autoregresivo):
    - Predice la siguiente palabra de izquierda a derecha
    - Ventaja: modela dependencias entre tokens
    - Problema: solo ve contexto en UNA dirección

  BERT (autoencoding):
    - Enmascara palabras con [MASK] y las predice
    - Ventaja: ve contexto bidireccional (izquierda Y derecha)
    - Problemas: asume independencia entre tokens enmascarados
                 y usa [MASK] que no existe en datos reales

  XLNet (permutation language modeling):
    - Permuta el ORDEN DE PREDICCIÓN (no los tokens)
    - Ventaja: contexto bidireccional SIN [MASK] y CON dependencias
    - Usa Two-Stream Self-Attention (content stream + query stream)
    - Backbone: Transformer-XL (memoria entre segmentos)

=====================================================================
FLUJO DE INFERENCIA PARA QA (lo que hace este código):
=====================================================================

  Pregunta + Contexto
        │
        ▼
  ┌─────────────────────────────────────┐
  │ PASO 1: TOKENIZACIÓN               │
  │                                     │
  │ "¿Dónde nació?" + "Einstein..."    │
  │         │                           │
  │         ▼                           │
  │ SentencePiece divide en subwords:   │
  │ ["▁Where", "▁was", "▁born", ...]   │
  │                                     │
  │ Formato XLNet:                      │
  │ [pregunta] <SEP> [contexto] <SEP>   │
  │ <CLS>                              │
  │                                     │
  │ NOTA: XLNet pone <CLS> al FINAL    │
  │ (BERT lo pone al inicio)           │
  └──────────────┬──────────────────────┘
                 │
                 ▼
  ┌─────────────────────────────────────┐
  │ PASO 2: FORWARD PASS               │
  │                                     │
  │ Los tokens entran a XLNet:          │
  │                                     │
  │   Token IDs ─────────────────────┐  │
  │   Attention Mask ────────────────┤  │
  │                                  ▼  │
  │            ┌──────────────────┐     │
  │            │ Embedding Layer  │     │
  │            │ + Relative       │     │
  │            │   Positional     │     │
  │            │   Encoding       │     │
  │            └────────┬─────────┘     │
  │                     │               │
  │            ┌────────▼─────────┐     │
  │            │  24 capas de     │     │
  │            │  Multi-Head      │     │
  │            │  Self-Attention  │     │
  │            │  + Feed Forward  │     │
  │            │  + Layer Norm    │     │
  │            │  + Residual      │     │
  │            └────────┬─────────┘     │
  │                     │               │
  │            ┌────────▼─────────┐     │
  │            │  Cabeza de QA    │     │
  │            │  (2 capas        │     │
  │            │   lineales)      │     │
  │            └──┬──────────┬────┘     │
  │               │          │          │
  │               ▼          ▼          │
  │         start_logits  end_logits    │
  │         (un score     (un score     │
  │          por cada      por cada     │
  │          token)        token)       │
  └──────────────┬──────────────────────┘
                 │
                 ▼
  ┌─────────────────────────────────────┐
  │ PASO 3: EXTRAER RESPUESTA          │
  │                                     │
  │ start_logits = [0.1, 0.2, 0.1,     │
  │                 0.05, 0.8, 0.3, ...│
  │                         ↑           │
  │                      argmax=4       │
  │                 "Einstein"          │
  │                                     │
  │ end_logits = [0.1, 0.1, 0.1,       │
  │               0.2, 0.1, 0.1,       │
  │               0.9, 0.1, ...]       │
  │                    ↑                │
  │                 argmax=6            │
  │                "Alemania"           │
  │                                     │
  │ Respuesta = tokens[4:6+1]          │
  │           = "Ulm, Alemania"        │
  └──────────────┬──────────────────────┘
                 │
                 ▼
  ┌─────────────────────────────────────┐
  │ PASO 4: CALCULAR CONFIANZA         │
  │                                     │
  │ softmax(start_logits) → probs      │
  │ softmax(end_logits) → probs        │
  │ score = P(start) * P(end)          │
  │                                     │
  │ Si score < 0.01 → "sin respuesta"  │
  │ (SQuAD 2.0 tiene preguntas sin     │
  │  respuesta en el contexto)          │
  └─────────────────────────────────────┘

=====================================================================
"""

# =====================================================================
# IMPORTS
# =====================================================================
import torch          # Framework de deep learning (tensores, GPU, autograd)
import numpy as np    # Operaciones numéricas (arrays, softmax manual)

# HuggingFace Transformers: librería que provee modelos preentrenados
# AutoModelForQuestionAnswering: selecciona automáticamente la clase
#   correcta según el modelo (en este caso XLNetForQuestionAnsweringSimple)
# AutoTokenizer: selecciona el tokenizador correcto (SentencePiece para XLNet)
from transformers import AutoModelForQuestionAnswering, AutoTokenizer


# =====================================================================
# CLASE PRINCIPAL: XLNetQA
# =====================================================================
class XLNetQA:
    """
    Clase que encapsula el modelo XLNet fine-tuneado en SQuAD 2.0
    para realizar Question Answering extractivo.

    ¿Qué es QA extractivo?
    - Se da un CONTEXTO (texto) y una PREGUNTA
    - El modelo encuentra la RESPUESTA dentro del contexto
    - No genera texto nuevo, solo señala DÓNDE está la respuesta

    ¿Qué modelo usamos?
    - XLNet-Large preentrenado en 33 mil millones de tokens
    - Fine-tuneado en SQuAD 2.0 (150K preguntas)
    - 24 capas, 1024 dimensiones, 16 cabezas de atención
    - ~360 millones de parámetros

    Atributos:
        model_name (str): Identificador del modelo en HuggingFace Hub
        tokenizer: Convierte texto → tokens numéricos (SentencePiece)
        model: Red neuronal XLNet con cabeza de QA
        device: Dónde se ejecuta el cómputo ('cpu' o 'cuda')
    """

    def __init__(self, model_name="./xlnet-qa-finetuned"):
        """
        Constructor: carga el modelo y el tokenizador.

        Busca primero un modelo local (fine-tuneado con finetune_and_save.py).
        Si no existe, descarga xlnet-base-cased desde HuggingFace Hub.

        Args:
            model_name: Ruta al modelo. Opciones:
                - "./xlnet-qa-finetuned"  (modelo local fine-tuneado, RECOMENDADO)
                - "xlnet-base-cased"      (base sin fine-tuning, respuestas incorrectas)
        """
        print(f"[1/3] Inicializando XLNet QA...")
        print(f"       Modelo: {model_name}")

        self.model_name = model_name

        # -----------------------------------------------------------------
        # SELECCIÓN DE DISPOSITIVO
        # -----------------------------------------------------------------
        # Si hay GPU (CUDA), úsala para acelerar la inferencia
        # Si no, usa CPU (funciona pero es más lento)
        # En Google Colab: Entorno de ejecución > Cambiar tipo > GPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # -----------------------------------------------------------------
        # CARGAR TOKENIZADOR
        # -----------------------------------------------------------------
        # ¿Qué es un tokenizador?
        # Convierte texto legible ("Hello world") en números que la red
        # neuronal puede procesar ([15043, 296]).
        #
        # XLNet usa SentencePiece, que funciona así:
        #   1. No necesita pre-tokenización (funciona con texto crudo)
        #   2. Divide palabras en "subwords" (sub-unidades):
        #      "unhappiness" → ["▁un", "happi", "ness"]
        #      El símbolo ▁ marca el inicio de una palabra
        #   3. Esto le permite manejar palabras nunca vistas
        #      descomponiéndolas en piezas conocidas
        #
        # Comparación con BERT:
        #   BERT usa WordPiece: "unhappiness" → ["un", "##happi", "##ness"]
        #   XLNet usa SentencePiece: "unhappiness" → ["▁un", "happi", "ness"]
        print(f"[2/3] Cargando tokenizador SentencePiece...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # -----------------------------------------------------------------
        # CARGAR MODELO CON PESOS PREENTRENADOS + FINE-TUNEADOS
        # -----------------------------------------------------------------
        # AutoModelForQuestionAnswering hace dos cosas:
        #   1. Crea la arquitectura del modelo (capas, conexiones)
        #   2. Carga los pesos aprendidos (millones de números)
        #
        # La arquitectura tiene dos partes:
        #
        #   BACKBONE (XLNet Transformer):
        #   ┌────────────────────────────────────────────┐
        #   │ 24 capas, cada una con:                    │
        #   │  - Multi-Head Self-Attention (16 cabezas)  │
        #   │  - Feed-Forward Network (4096 dims)        │
        #   │  - Layer Normalization                     │
        #   │  - Residual Connection                     │
        #   │                                            │
        #   │ Características únicas de XLNet:           │
        #   │  - Relative Positional Encoding            │
        #   │    (no usa posiciones absolutas como BERT)  │
        #   │  - Segment Recurrence (memoria entre       │
        #   │    segmentos, heredado de Transformer-XL)   │
        #   └────────────────────────────────────────────┘
        #
        #   CABEZA DE QA (añadida durante fine-tuning):
        #   ┌────────────────────────────────────────────┐
        #   │ Una capa lineal que transforma cada token   │
        #   │ de 1024 dims → 2 valores:                  │
        #   │   - start_logit: ¿es este el INICIO?       │
        #   │   - end_logit: ¿es este el FIN?            │
        #   └────────────────────────────────────────────┘
        print(f"[3/3] Cargando modelo XLNet (esto puede tardar la primera vez)...")
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        self.model.to(self.device)    # Mover modelo al dispositivo (CPU o GPU)
        self.model.eval()             # Modo evaluación:
                                      #   - Desactiva Dropout (no hay aleatoriedad)
                                      #   - BatchNorm usa estadísticas guardadas
                                      #   - Resultados REPRODUCIBLES

        # Información del modelo cargado
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"\n       Modelo cargado exitosamente!")
        print(f"       Dispositivo: {self.device}")
        print(f"       Parámetros totales: {total_params:,}")
        print(f"       Tamaño aprox: {total_params * 4 / 1e9:.2f} GB (float32)")

    # =================================================================
    # MÉTODO PRINCIPAL: RESPONDER UNA PREGUNTA
    # =================================================================
    def answer(self, question, context, max_length=512):
        """
        Dada una PREGUNTA y un CONTEXTO, encuentra la RESPUESTA
        dentro del contexto.

        ¿Cómo funciona internamente?
          1. Tokeniza pregunta + contexto en una secuencia de números
          2. Pasa la secuencia por las 24 capas del modelo
          3. Obtiene un score (logit) por cada token indicando si es
             el inicio o fin de la respuesta
          4. Toma los tokens con mayor score como respuesta
          5. Los decodifica de vuelta a texto legible

        Args:
            question (str): La pregunta que queremos responder.
                Ejemplo: "Where was Einstein born?"
            context (str): El texto donde buscar la respuesta.
                Ejemplo: "Albert Einstein was born in Ulm, Germany..."
            max_length (int): Máximo de tokens que el modelo procesa.
                XLNet soporta hasta 512 tokens.
                Si la entrada es más larga, se trunca.

        Returns:
            dict con las siguientes claves:
            {
                "answer": str,
                    Texto de la respuesta encontrada.
                    Ejemplo: "Ulm, Germany"

                "score": float,
                    Confianza del modelo (entre 0 y 1).
                    > 0.5 = alta confianza
                    < 0.01 = probablemente sin respuesta

                "start": int,
                    Posición del carácter donde EMPIEZA la respuesta
                    en el texto del contexto original.

                "end": int,
                    Posición del carácter donde TERMINA la respuesta
                    en el texto del contexto original.

                "start_logits": numpy array,
                    Score crudo (antes de softmax) para cada token
                    indicando probabilidad de ser el INICIO.
                    Útil para visualización.

                "end_logits": numpy array,
                    Score crudo para cada token indicando
                    probabilidad de ser el FIN.

                "tokens": list[str],
                    Lista de tokens procesados (para visualización).
                    Ejemplo: ["▁Where", "▁was", "▁born", "<sep>", ...]

                "answerable": bool,
                    True si el modelo cree que hay respuesta.
                    False si la confianza es muy baja.
                    (SQuAD 2.0 incluye preguntas SIN respuesta)

                "context_token_start": int,
                    Índice del primer token del contexto (para gráficas).

                "context_token_end": int,
                    Índice del último token del contexto (para gráficas).
            }
        """

        # =============================================================
        # PASO 1: TOKENIZACIÓN
        # =============================================================
        # Convertir texto legible → secuencia de números (token IDs)
        #
        # ¿Por qué? Las redes neuronales no entienden texto, solo números.
        # El tokenizador tiene un vocabulario fijo de ~32,000 subwords.
        # Cada subword tiene un ID numérico único.
        #
        # Ejemplo:
        #   "Where was Einstein born?" →
        #   ["▁Where", "▁was", "▁Einstein", "▁born", "?"] →
        #   [2777, 140, 12662, 2351, 68]
        #
        # FORMATO DE ENTRADA DE XLNET:
        # ┌──────────────────────────────────────────────────────────┐
        # │ [pregunta] <SEP> [contexto] <SEP> <CLS>                │
        # │                                                         │
        # │ IMPORTANTE: XLNet coloca <CLS> al FINAL de la secuencia │
        # │ Esto es diferente a BERT, que lo pone al INICIO.       │
        # │ Razón: XLNet fue diseñado como modelo autoregresivo,    │
        # │ donde el último token resume toda la secuencia.        │
        # └──────────────────────────────────────────────────────────┘

        inputs = self.tokenizer(
            question,                  # Primer segmento: la pregunta
            context,                   # Segundo segmento: el contexto
            return_tensors="pt",       # Retornar tensores de PyTorch
                                       # (no listas de Python)
            max_length=max_length,     # Truncar si excede 512 tokens
            truncation=True,           # Habilitar truncación automática
            return_offsets_mapping=True # Pedir el mapeo token → posición
                                       # en el texto original (para
                                       # poder resaltar la respuesta)
        )

        # El offset_mapping nos dice dónde empieza y termina cada token
        # en el texto ORIGINAL. Lo necesitamos después para resaltar
        # la respuesta en la interfaz.
        # Ejemplo: token "▁Einstein" en posición [14, 23] del texto original
        offset_mapping = inputs.pop("offset_mapping")[0].tolist()
        # NOTA: .pop() lo remueve del dict porque el modelo NO lo necesita
        # (solo lo necesitamos nosotros para el postprocesamiento)

        # Guardar los IDs de tokens (los necesitaremos para decodificar)
        input_ids = inputs["input_ids"][0]  # shape: (seq_len,)

        # Convertir IDs numéricos de vuelta a texto de tokens
        # (para visualización, no para el modelo)
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids)
        # Resultado: ["▁Where", "▁was", "▁born", "?", "<sep>",
        #             "▁Einstein", "▁was", "▁born", "▁in", ...]

        # Mover todos los tensores al dispositivo correcto (CPU o GPU)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # =============================================================
        # PASO 2: FORWARD PASS (INFERENCIA)
        # =============================================================
        # Aquí es donde ocurre la "magia": la secuencia de tokens
        # pasa por las 24 capas del modelo y obtiene un resultado.
        #
        # torch.no_grad() desactiva el cálculo de gradientes:
        #   - En entrenamiento, PyTorch guarda información para
        #     poder calcular gradientes (backpropagation)
        #   - En inferencia NO necesitamos gradientes (no estamos
        #     ajustando pesos), así que los desactivamos para:
        #     → Usar MENOS memoria
        #     → Ser MÁS rápidos
        #
        # ¿Qué pasa internamente en model(**inputs)?
        #
        #   1. Token Embedding: cada ID → vector de 1024 dimensiones
        #      [2777] → [0.12, -0.34, 0.56, ..., 0.78] (1024 números)
        #
        #   2. Relative Positional Encoding: en vez de sumar posiciones
        #      absolutas (como BERT), XLNet codifica la DISTANCIA
        #      relativa entre tokens en el mecanismo de atención.
        #      Ventaja: generaliza a secuencias de cualquier longitud.
        #
        #   3. 24 capas de Transformer, cada una con:
        #      a) Multi-Head Self-Attention (16 cabezas):
        #         - Cada token "mira" a todos los demás
        #         - Q (Query): "¿qué busco?"
        #         - K (Key): "¿qué ofrezco?"
        #         - V (Value): "¿qué información doy?"
        #         - Attention = softmax(Q·K^T / √d) · V
        #         - 16 cabezas capturan diferentes relaciones
        #
        #      b) Feed-Forward Network:
        #         - Dos capas lineales: 1024 → 4096 → 1024
        #         - Con activación GELU entre ellas
        #
        #      c) Layer Normalization + Residual Connection:
        #         - Estabiliza el entrenamiento
        #         - output = LayerNorm(x + sublayer(x))
        #
        #   4. Cabeza de QA: capa lineal que convierte cada
        #      vector de 1024 dims → 2 scores (start, end)

        with torch.no_grad():
            outputs = self.model(**inputs)

        # =============================================================
        # PASO 3: EXTRAER LOGITS (SCORES CRUDOS)
        # =============================================================
        # ¿Qué son los logits?
        # Son los scores CRUDOS (antes de softmax) que el modelo
        # asigna a cada token. Un logit alto = el modelo cree que
        # ese token es probablemente el inicio/fin de la respuesta.
        #
        # start_logits: un número por cada token → ¿es el INICIO?
        # end_logits:   un número por cada token → ¿es el FIN?
        #
        # Ejemplo (simplificado):
        #   Tokens:       ["Where", "was",  "<sep>", "Einstein", "born", "in", "Ulm", ",", "Germany"]
        #   start_logits: [-2.1,    -1.8,   -5.0,    -0.5,      -1.2,   -0.3, 4.8,   -1.0, -0.7]
        #   end_logits:   [-2.3,    -1.5,   -5.0,    -0.8,      -1.0,   -0.5, 0.2,   0.3,   4.5]
        #                                                                       ↑                ↑
        #                                                               start=Ulm         end=Germany
        #   Respuesta: "Ulm, Germany"

        start_logits = outputs.start_logits[0].cpu().numpy()
        # outputs.start_logits tiene shape (1, seq_len) → el [0] quita el batch
        # .cpu() lo mueve a CPU (si estaba en GPU)
        # .numpy() lo convierte a array de NumPy (más fácil de manipular)

        end_logits = outputs.end_logits[0].cpu().numpy()

        # =============================================================
        # PASO 4: ENCONTRAR LA MEJOR RESPUESTA
        # =============================================================
        # No podemos simplemente tomar el argmax global porque
        # la secuencia incluye la PREGUNTA + el CONTEXTO.
        # Si tomamos argmax global, podría seleccionar un token
        # de la pregunta como respuesta (lo cual no tiene sentido).
        #
        # Solución: ENMASCARAR los logits de la pregunta
        # (ponerlos en -infinito para que softmax les dé 0%)
        #
        # Secuencia tokenizada:
        # [pregunta tokens] <SEP> [contexto tokens] <SEP> <CLS>
        # ^^^^^^^^^^^^^^^^         ^^^^^^^^^^^^^^^^^
        # ENMASCARAR (no buscar    BUSCAR AQUÍ
        # respuesta aquí)

        # Encontrar dónde termina la pregunta y empieza el contexto
        sep_token_id = self.tokenizer.sep_token_id  # ID numérico de <SEP>
        input_ids_list = input_ids.tolist()

        # Buscar el primer <SEP> → marca el fin de la pregunta
        try:
            first_sep = input_ids_list.index(sep_token_id)
        except ValueError:
            first_sep = 0  # Fallback si no encuentra <SEP>

        # El contexto empieza después del primer <SEP>
        context_start = first_sep + 1
        # El contexto termina antes del último token (<CLS> o <SEP>)
        context_end = len(input_ids_list) - 1

        # Crear copias de los logits para enmascarar
        start_logits_masked = start_logits.copy()
        end_logits_masked = end_logits.copy()

        # Enmascarar todo lo que NO es contexto
        # (poner -infinito para que softmax lo ignore)
        start_logits_masked[:context_start] = -float("inf")  # pregunta
        start_logits_masked[context_end:] = -float("inf")    # tokens especiales finales
        end_logits_masked[:context_start] = -float("inf")
        end_logits_masked[context_end:] = -float("inf")

        # Encontrar las posiciones con mayor score
        start_idx = int(np.argmax(start_logits_masked))  # inicio de respuesta
        end_idx = int(np.argmax(end_logits_masked))      # fin de respuesta

        # Validación: el fin no puede estar ANTES del inicio
        if end_idx < start_idx:
            end_idx = start_idx  # En caso extremo, respuesta de 1 token

        # =============================================================
        # PASO 5: DECODIFICAR LA RESPUESTA
        # =============================================================
        # Convertir los IDs de tokens de vuelta a texto legible
        #
        # Ejemplo:
        #   input_ids[start_idx : end_idx+1] = [2340, 15, 1813]
        #   tokenizer.decode([2340, 15, 1813]) = "Ulm, Germany"

        answer_tokens = input_ids[start_idx : end_idx + 1]
        answer_text = self.tokenizer.decode(
            answer_tokens,
            skip_special_tokens=True  # Ignorar tokens como <SEP>, <CLS>
        )
        answer_text = answer_text.strip()  # Quitar espacios al inicio/fin

        # =============================================================
        # PASO 6: CALCULAR CONFIANZA (SCORE)
        # =============================================================
        # Los logits son números crudos (pueden ser -5.0 a +5.0).
        # Para obtener una probabilidad (0 a 1), aplicamos softmax:
        #
        #   softmax(x_i) = e^(x_i) / Σ e^(x_j)
        #
        # Esto convierte los logits en una distribución de probabilidad
        # donde todos los valores suman 1.
        #
        # El score final es P(start) * P(end):
        #   - Si ambos son altos → alta confianza
        #   - Si alguno es bajo → baja confianza

        start_probs = _softmax(start_logits_masked[context_start:context_end])
        end_probs = _softmax(end_logits_masked[context_start:context_end])

        # Probabilidad combinada de inicio y fin
        score = float(
            start_probs[start_idx - context_start] *
            end_probs[end_idx - context_start]
        )

        # ¿Es la pregunta contestable?
        # En SQuAD 2.0, algunas preguntas NO tienen respuesta en el contexto.
        # Si el score es muy bajo (< 0.01 = 1%), asumimos que no hay respuesta.
        answerable = len(answer_text) > 0 and score > 0.01

        # Mapear posiciones de TOKENS a posiciones de CARACTERES
        # en el texto original (necesario para resaltar en la interfaz)
        char_start = offset_mapping[start_idx][0] if start_idx < len(offset_mapping) else 0
        char_end = offset_mapping[end_idx][1] if end_idx < len(offset_mapping) else 0

        return {
            "answer": answer_text if answerable else "No hay respuesta en el contexto",
            "score": score,
            "start": char_start,
            "end": char_end,
            "start_logits": start_logits,
            "end_logits": end_logits,
            "tokens": tokens,
            "answerable": answerable,
            "context_token_start": context_start,
            "context_token_end": context_end,
        }

    # =================================================================
    # MÉTODO PARA OBTENER PESOS DE ATENCIÓN (VISUALIZACIÓN)
    # =================================================================
    def get_attention_weights(self, question, context, max_length=512):
        """
        Extrae los pesos de atención de TODAS las capas y cabezas.

        ¿Para qué sirve?
        Para VISUALIZAR a qué tokens "mira" cada token cuando procesa
        la secuencia. Esto ayuda a entender QUÉ aprendió el modelo.

        ¿Qué son los pesos de atención?
        En cada capa, cada token calcula cuánta "atención" prestar
        a cada otro token usando el mecanismo Q·K^T/√d.
        Los pesos resultantes (después de softmax) son números entre
        0 y 1 que suman 1 para cada token.

        Ejemplo simplificado (3 tokens):
                           Token1  Token2  Token3
            Token1 atiende: [0.1,   0.7,    0.2]   ← Token1 se enfoca en Token2
            Token2 atiende: [0.3,   0.3,    0.4]   ← Token2 distribuye atención
            Token3 atiende: [0.8,   0.1,    0.1]   ← Token3 se enfoca en Token1

        Returns:
            attentions: lista de arrays, uno por capa.
                Cada array tiene shape (num_heads, seq_len, seq_len)
                XLNet-Large: 24 capas × 16 cabezas

            tokens: lista de strings con los tokens procesados.
                Para etiquetar los ejes de la visualización.
        """
        # Tokenizar (sin offset_mapping esta vez)
        inputs = self.tokenizer(
            question, context,
            return_tensors="pt",
            max_length=max_length,
            truncation=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Forward pass CON output_attentions=True
        # Esto le dice al modelo que guarde y retorne los pesos
        # de atención de todas las capas (normalmente se descartan
        # para ahorrar memoria)
        with torch.no_grad():
            outputs = self.model(**inputs, output_attentions=True)

        # outputs.attentions es una tupla de 24 tensores
        # Cada tensor: (batch=1, heads=16, seq_len, seq_len)
        # Movemos a CPU y quitamos la dimensión de batch
        attentions = [a[0].cpu().numpy() for a in outputs.attentions]

        # Tokens para etiquetar las gráficas
        tokens = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

        return attentions, tokens


# =====================================================================
# FUNCIÓN AUXILIAR: SOFTMAX NUMÉRICAMENTE ESTABLE
# =====================================================================
def _softmax(x):
    """
    Calcula softmax de manera numéricamente estable.

    ¿Qué es softmax?
    Convierte un vector de números reales (logits) en una
    distribución de probabilidad (valores entre 0 y 1 que suman 1).

    Fórmula: softmax(x_i) = e^(x_i) / Σ_j e^(x_j)

    ¿Por qué "numéricamente estable"?
    Si x tiene valores muy grandes (ej. 1000), e^1000 = infinito (overflow).
    Truco: restar el máximo antes de exponenciar.
    softmax(x) = softmax(x - max(x))  (resultado idéntico, sin overflow)

    Ejemplo:
        _softmax([2.0, 1.0, 0.1]) → [0.659, 0.242, 0.099]
        El mayor logit (2.0) obtiene la mayor probabilidad (65.9%)
    """
    e_x = np.exp(x - np.max(x))  # Restar max para estabilidad
    return e_x / e_x.sum()        # Normalizar para que sume 1


# =====================================================================
# EJECUCIÓN DIRECTA: DEMO POR CONSOLA
# =====================================================================
# Este bloque solo se ejecuta si corres el archivo directamente:
#   python xlnet_inference.py
# NO se ejecuta si lo importas desde otro archivo:
#   from xlnet_inference import XLNetQA

if __name__ == "__main__":

    # --- Crear instancia del modelo ---
    # Esto descarga los pesos la primera vez (~1.3 GB)
    qa = XLNetQA()

    # --- Definir contexto de prueba ---
    context = (
        "The University of Santiago de Cali was founded in 1958. "
        "The Universidad Autónoma de Occidente was founded in 1970 "
        "in the city of Santiago de Cali, Colombia. It offers undergraduate "
        "and graduate programs in engineering, social sciences, and humanities. "
        "The university has approximately 12,000 students and is known "
        "for its strong programs in artificial intelligence and data science."
    )

    # --- Lista de preguntas de prueba ---
    questions = [
        # Pregunta con respuesta clara
        "When was Universidad Autónoma de Occidente founded?",
        # Pregunta con respuesta numérica
        "How many students does the university have?",
        # Pregunta con respuesta larga
        "What programs does it offer?",
        # Pregunta SIN respuesta en el contexto (SQuAD 2.0)
        "What is the capital of France?",
    ]

    # --- Ejecutar inferencia para cada pregunta ---
    print("\n" + "=" * 65)
    print("  XLNET QUESTION ANSWERING - DEMO POR CONSOLA")
    print("=" * 65)
    print(f"\nContexto:\n  \"{context[:100]}...\"")

    for i, q in enumerate(questions, 1):
        result = qa.answer(q, context)

        # Indicador visual de si encontró respuesta
        status = "OK" if result["answerable"] else "N/A"

        print(f"\n--- Pregunta {i} [{status}] ---")
        print(f"  Q: {q}")
        print(f"  A: {result['answer']}")
        print(f"  Confianza: {result['score']:.6f}")
        print(f"  Posición en texto: caracteres [{result['start']}:{result['end']}]")

    print("\n" + "=" * 65)
    print("  Demo completada. Para la interfaz visual ejecuta:")
    print("  streamlit run app.py")
    print("=" * 65)
