# XLNet - Question Answering sobre SQuAD 2.0

**Proyecto Final | Procesamiento de Datos Secuenciales | Maestria en IA - UAO 2026-1**

---

## 1. Resumen (Abstract)

Este proyecto implementa un sistema de Question Answering (QA) extractivo utilizando **XLNet**, una arquitectura Transformer que combina preentrenamiento autoregresivo con modelado de contexto bidireccional mediante Permutation Language Modeling. Partimos del modelo preentrenado `xlnet-base-cased`, realizamos fine-tuning sobre **SQuAD 2.0** y construimos un pipeline de inferencia completo con una interfaz interactiva en Streamlit que permite visualizar respuestas, logits de prediccion y mapas de atencion.

---

## 2. Introduccion

### Articulo base
**"XLNet: Generalized Autoregressive Pretraining for Language Understanding"**
- Autores: Zhilin Yang, Zihang Dai, Yiming Yang, Jaime Carbonell, Ruslan Salakhutdinov, Quoc V. Le
- Publicacion: NeurIPS 2019 (33rd Conference on Neural Information Processing Systems)
- Paper: [arxiv.org/abs/1906.08237](https://arxiv.org/abs/1906.08237)
- Repositorio original: [github.com/zihangdai/xlnet](https://github.com/zihangdai/xlnet)

### Contexto del problema
La comprension lectora automatica (Question Answering extractivo) es una tarea fundamental en NLP donde un modelo debe identificar la respuesta a una pregunta dentro de un texto dado. Esta tarea requiere comprension profunda del lenguaje, incluyendo relaciones semanticas, correferencia y razonamiento contextual.

### Motivacion
XLNet supera a BERT en tareas de QA (SQuAD 2.0: 87.9 EM vs 82.8 EM) gracias a su objetivo de Permutation Language Modeling que captura contexto bidireccional sin las limitaciones del masking de BERT.

### Objetivo
Implementar el pipeline completo de XLNet para Question Answering: fine-tuning sobre SQuAD 2.0, inferencia con postprocesamiento, y visualizacion interactiva de resultados.

---

## 3. Marco Teorico

### 3.1 Limitaciones de enfoques previos

**GPT (Autoregresivo):**
- Solo modela contexto de izquierda a derecha: P(x_t | x_1, ..., x_{t-1})
- No puede usar informacion futura para entender el contexto

**BERT (Autoencoding):**
- Usa tokens [MASK] que no existen en datos reales (discrepancia pretrain-finetune)
- Asume independencia entre tokens enmascarados: P(x_i | contexto) * P(x_j | contexto)

### 3.2 Permutation Language Modeling (innovacion principal de XLNet)

XLNet maximiza la verosimilitud esperada sobre **todas las permutaciones** del orden de factorizacion:

```
max_θ  E_{z ~ Z_T} [ Σ_{t=1}^{T} log p_θ(x_{z_t} | x_{z_{<t}}) ]
```

**Ejemplo:** Para la secuencia ["New", "York", "is", "a", "city"]:
- BERT: P(New|is,a,city) + P(York|is,a,city) → asume independencia entre "New" y "York"
- XLNet con permutacion [is,a,city,New,York]: P(New|is,a,city) + P(York|**New**,is,a,city) → captura la dependencia

### 3.3 Two-Stream Self-Attention

Para resolver la ambiguedad en la prediccion con permutaciones, XLNet usa dos flujos:

| Stream | Ve posicion z_t | Ve contenido x_{z_t} | Proposito |
|--------|:-:|:-:|-----------|
| **Content** (h) | Si | Si | Representacion del token |
| **Query** (g) | Si | No | Prediccion del token |

### 3.4 Transformer-XL como backbone

- **Segment Recurrence**: Reutiliza representaciones del segmento anterior como contexto extendido
- **Relative Positional Encoding**: Codifica posiciones relativas en la atencion (no absolutas)
- **Relative Segment Encoding**: Solo codifica si dos tokens estan en el mismo segmento o no

### 3.5 Mecanismo de Atencion

**Scaled Dot-Product Attention con posiciones relativas:**

```
Attention(Q, K, V) = softmax(Q * K^T / sqrt(d_k)) * V
```

Donde Q, K, V se generan mediante transformaciones lineales aprendidas:
- Q = X * W_q (Query: lo que busco)
- K = X * W_k (Key: etiqueta del contenido)
- V = X * W_v (Value: informacion real)

**Multi-Head Attention:** Se repite con h=12 cabezas (base) o h=16 (large), cada una capturando diferentes tipos de relaciones.

---

## 4. Metodologia

### Herramientas utilizadas
| Herramienta | Version | Proposito |
|-------------|---------|-----------|
| Python | 3.10+ | Lenguaje de programacion |
| PyTorch | 2.0+ | Framework de deep learning |
| HuggingFace Transformers | 5.0+ | Implementacion de XLNet y pesos preentrenados |
| Streamlit | 1.30+ | Interfaz web interactiva |
| SentencePiece | 0.2+ | Tokenizador subword usado por XLNet |

### Modelo utilizado
- **Base preentrenada**: `xlnet-base-cased` (12 capas, 768 hidden, 12 heads, ~117M parametros)
- **Fine-tuning**: Realizado por nosotros sobre SQuAD 2.0
- **Dataset**: SQuAD 2.0 (150K preguntas, incluye preguntas sin respuesta)

### Proceso completo
1. Descargar modelo preentrenado `xlnet-base-cased` desde HuggingFace
2. Descargar dataset SQuAD 2.0 (train y dev)
3. Fine-tunear la cabeza de QA sobre SQuAD 2.0
4. Guardar modelo fine-tuneado localmente
5. Implementar pipeline de inferencia con postprocesamiento
6. Crear interfaz interactiva con visualizacion de resultados
7. Evaluar con ejemplos de SQuAD 2.0 y textos propios

---

## 5. Desarrollo e Implementacion

### Estructura del proyecto

```
xlnet-qa-project/
├── README.md                    # Este archivo (documentacion completa)
├── requirements.txt             # Dependencias del proyecto
├── finetune_and_save.py         # Script de fine-tuning en SQuAD 2.0
├── xlnet_inference.py           # Modulo de inferencia (clase XLNetQA)
├── app.py                       # Aplicacion Streamlit (interfaz interactiva)
└── xlnet-qa-finetuned/          # Modelo fine-tuneado (generado por finetune_and_save.py)
    ├── config.json              #   Configuracion de la arquitectura
    ├── model.safetensors        #   Pesos del modelo (~467 MB)
    ├── spiece.model             #   Tokenizador SentencePiece
    ├── special_tokens_map.json  #   Mapeo de tokens especiales
    └── tokenizer_config.json    #   Configuracion del tokenizador
```

### Descripcion de cada archivo

| Archivo | Lineas | Que hace |
|---------|:------:|----------|
| `finetune_and_save.py` | ~350 | Descarga SQuAD 2.0, carga `xlnet-base-cased`, realiza fine-tuning de la cabeza de QA, y guarda el modelo en `./xlnet-qa-finetuned/` |
| `xlnet_inference.py` | ~740 | Clase `XLNetQA` con pipeline completo de inferencia: tokenizacion, forward pass, extraccion de respuesta, calculo de confianza, extraccion de pesos de atencion. Documentado paso a paso con diagramas ASCII |
| `app.py` | ~410 | Interfaz web con Streamlit: ejemplos precargados, entrada libre de texto, respuesta resaltada en el contexto, graficas de logits, mapa de calor de atencion interactivo |

---

### Instalacion y ejecucion paso a paso

#### Prerequisitos
- Python 3.10 o superior
- pip (gestor de paquetes de Python)
- ~2 GB de espacio en disco (para modelo y dataset)
- Conexion a internet (para descargar modelo y dataset la primera vez)

#### Paso 1: Clonar el repositorio

```bash
git clone https://github.com/[TU_USUARIO]/xlnet-qa-project.git
cd xlnet-qa-project
```

#### Paso 2: Crear entorno virtual (recomendado)

```bash
# Crear entorno virtual
python -m venv venv

# Activar entorno virtual
source venv/bin/activate        # Mac/Linux
# venv\Scripts\activate         # Windows
```

#### Paso 3: Instalar dependencias

```bash
pip install -r requirements.txt
```

Esto instala: torch, transformers, sentencepiece, streamlit, matplotlib, numpy, protobuf

#### Paso 4: Fine-tuning del modelo (PRIMERA VEZ - toma ~15 min en CPU, ~3 min en GPU)

```bash
python finetune_and_save.py
```

Este script:
1. Descarga SQuAD 2.0 (~35 MB train, ~4 MB dev)
2. Descarga `xlnet-base-cased` desde HuggingFace (~450 MB, primera vez)
3. Realiza fine-tuning de la cabeza de QA (2 epocas, 800 ejemplos)
4. Guarda el modelo fine-tuneado en `./xlnet-qa-finetuned/`

**NOTA**: Si usas Google Colab con GPU, puedes aumentar los parametros en el archivo para mejor rendimiento:
```python
NUM_TRAIN_EXAMPLES = 5000    # Mas ejemplos = mejor precision
EPOCHS = 3                    # Mas epocas = mejor convergencia
MAX_SEQ_LENGTH = 384          # Mayor longitud = contextos mas largos
BATCH_SIZE = 16               # Mayor batch con GPU
```

Al finalizar, veras una prueba rapida con resultados como:
```
Q: Where was Einstein born?
A: Ulm, Germany

Q: How many students does the university have?
A: 12,000
```

#### Paso 5: Ejecutar la aplicacion interactiva

```bash
streamlit run app.py
```

Esto abre automaticamente un navegador en `http://localhost:8501` con la interfaz.

**Alternativa**: Si `streamlit` no se encuentra como comando:
```bash
python -m streamlit run app.py
```

#### Paso 6 (opcional): Ejecutar inferencia por consola

```bash
python xlnet_inference.py
```

Esto ejecuta una demo en terminal con 4 preguntas de ejemplo.

---

### Proceso detallado de inferencia

```
ENTRADA:
  Contexto: "Einstein was born in Ulm, Germany, on March 14, 1879."
  Pregunta: "Where was Einstein born?"

PASO 1 - TOKENIZACION (SentencePiece):
  Texto → subwords → IDs numericos
  ["Where", "was", "born", "?", "<sep>", "Einstein", "was", "born", "in", "Ulm", ...]
  → [2777, 140, 2351, 68, 4, 12662, 140, 2351, 281, 17536, ...]

  Formato: [pregunta] <SEP> [contexto] <SEP> <CLS>
  NOTA: XLNet pone <CLS> al FINAL (BERT lo pone al inicio)

PASO 2 - FORWARD PASS:
  Los tokens pasan por 12 capas de Multi-Head Self-Attention.
  Cada capa aplica: Attention(Q, K, V) = softmax(QK^T / sqrt(d)) * V
  Salida: start_logits y end_logits (un score por token)

PASO 3 - EXTRACCION DE RESPUESTA:
  Se enmascaran los logits de la pregunta (solo buscar en el contexto)
  start_idx = argmax(start_logits[contexto])  → token "Ulm"
  end_idx   = argmax(end_logits[contexto])    → token "Germany"

PASO 4 - DECODIFICACION:
  tokens[start_idx : end_idx+1] → "Ulm, Germany"

PASO 5 - CONFIANZA:
  score = softmax(start_logits)[start] * softmax(end_logits)[end]
  Si score < 0.01 → "No hay respuesta" (SQuAD 2.0)
```

### Como se cargan los pesos

```python
# El modelo fine-tuneado se carga desde el directorio local:
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("./xlnet-qa-finetuned")
model = AutoModelForQuestionAnswering.from_pretrained("./xlnet-qa-finetuned")
# Esto carga config.json + model.safetensors + spiece.model
```

---

## 6. Resultados y Analisis

### Metricas del modelo en SQuAD 2.0 (reportadas en el paper)

| Modelo | EM (Exact Match) | F1 Score |
|--------|:---:|:---:|
| BERT-Large | 82.8 | 85.5 |
| **XLNet-Large** | **87.9** | **90.6** |

### Ejemplos de inferencia con nuestro modelo

| Contexto (resumido) | Pregunta | Respuesta | Confianza |
|----------|----------|-----------|:---------:|
| "...UAO was founded in 1970..." | When was UAO founded? | 1970 | 0.19 |
| "...has approximately 12,000 students..." | How many students? | 12,000 | 0.47 |
| (contexto sobre Colombia) | What is the capital of France? | (baja confianza) | 0.01 |

### Observaciones
- El modelo identifica correctamente respuestas factuales
- Con mas datos de fine-tuning (GPU + mas ejemplos), la precision y confianza mejoran significativamente
- Los mapas de atencion muestran que el modelo enfoca los tokens relevantes
- Detecta preguntas potencialmente sin respuesta mediante baja confianza

### Visualizaciones disponibles en la app

1. **Respuesta resaltada**: La respuesta se marca en verde dentro del contexto original
2. **Graficos de logits**: Barras horizontales mostrando P(inicio) y P(fin) por token
3. **Mapa de atencion**: Heatmap interactivo donde se puede seleccionar capa (0-11) y cabeza (0-11)

---

## 7. Conclusiones

### Aprendizajes
- XLNet combina exitosamente las ventajas del preentrenamiento autoregresivo (GPT) y autoencoding (BERT) mediante Permutation Language Modeling
- La Two-Stream Self-Attention resuelve elegantemente el problema de ambiguedad en la prediccion con permutaciones
- La integracion de Transformer-XL permite capturar dependencias mas largas que el Transformer original
- El fine-tuning de la cabeza de QA permite adaptar el modelo preentrenado a la tarea especifica con relativamente pocos datos

### Limitaciones
- **Costo computacional alto**: XLNet-Large requiere 512 TPUs para preentrenamiento
- **Convergencia lenta**: La permutacion hace la optimizacion mas dificil
- **Complejidad**: La two-stream attention anade complejidad vs BERT estandar
- **Solo extractivo**: El modelo solo puede encontrar respuestas que estan literalmente en el texto (no genera respuestas nuevas)
- **Solo ingles**: El modelo base esta entrenado en ingles; para espanol se requeriria un modelo multilingue

### Posibles mejoras
- Usar XLNet-Large con GPU para mayor precision
- Fine-tuning con mas datos (10K+ ejemplos) y mas epocas
- Implementar fine-tuning propio con un dataset en espanol
- Agregar explicabilidad (SHAP o LIME sobre tokens)
- Integrar con RAG (Retrieval-Augmented Generation) para buscar contextos automaticamente

---

## 8. Referencias

[1] Z. Yang, Z. Dai, Y. Yang, J. Carbonell, R. Salakhutdinov, Q. V. Le, "XLNet: Generalized Autoregressive Pretraining for Language Understanding," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2019.

[2] J. Devlin, M.-W. Chang, K. Lee, K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," *arXiv preprint arXiv:1810.04805*, 2018.

[3] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, I. Polosukhin, "Attention Is All You Need," in *Advances in Neural Information Processing Systems*, 2017.

[4] Z. Dai, Z. Yang, Y. Yang, J. Carbonell, Q. V. Le, R. Salakhutdinov, "Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context," *arXiv preprint arXiv:1901.02860*, 2019.

[5] P. Rajpurkar, R. Jia, P. Liang, "Know What You Don't Know: Unanswerable Questions for SQuAD," *arXiv preprint arXiv:1806.03822*, 2018.

[6] A. Radford, K. Narasimhan, T. Salimans, I. Sutskever, "Improving Language Understanding by Generative Pre-Training," 2018.
