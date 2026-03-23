"""
=====================================================================
XLNet QA - Aplicación Interactiva con Streamlit
=====================================================================
Proyecto Final - Procesamiento de Datos Secuenciales
Maestría en Inteligencia Artificial - UAO 2026-1

¿QUÉ HACE ESTE ARCHIVO?
    Crea una interfaz web interactiva usando Streamlit donde:
    1. El usuario puede pegar un texto (contexto)
    2. Escribir una pregunta
    3. Ver la respuesta resaltada en el texto
    4. Visualizar los logits (probabilidades) de cada token
    5. Explorar los mapas de atención del modelo

CÓMO EJECUTAR:
    streamlit run app.py

    Esto abre un navegador con la interfaz en http://localhost:8501

¿QUÉ ES STREAMLIT?
    Es una librería de Python que convierte scripts en aplicaciones
    web interactivas sin necesidad de saber HTML/CSS/JavaScript.
    Con st.text_input() creas un campo de texto, con st.button()
    creas un botón, etc. Todo se actualiza automáticamente.
=====================================================================
"""

import streamlit as st         # Framework para crear la interfaz web
import numpy as np             # Operaciones numéricas (softmax, etc.)
import matplotlib.pyplot as plt  # Gráficas (logits, atención)
import matplotlib
matplotlib.use("Agg")         # Backend sin ventana (necesario para Streamlit)

# Importar nuestra clase de inferencia (del otro archivo)
from xlnet_inference import XLNetQA

# =====================================================================
# CONFIGURACIÓN DE LA PÁGINA
# =====================================================================
st.set_page_config(
    page_title="XLNet QA - Proyecto Final",
    page_icon="🔍",
    layout="wide"
)

# =====================================================================
# EJEMPLOS PRECARGADOS (de SQuAD 2.0)
# =====================================================================
EXAMPLES = {
    "Selecciona un ejemplo...": {"context": "", "question": ""},
    "Historia - Beyoncé": {
        "context": (
            "Beyoncé Giselle Knowles-Carter is an American singer, songwriter, "
            "record producer, and actress born in Houston, Texas. She rose to fame "
            "in the late 1990s as the lead singer of Destiny's Child, one of the "
            "best-selling girl groups of all time. Her solo career began in 2003 "
            "with the release of her debut album Dangerously in Love, which spawned "
            "the number-one singles 'Crazy in Love' and 'Baby Boy'."
        ),
        "question": "Where was Beyoncé born?"
    },
    "Ciencia - Oxígeno": {
        "context": (
            "Oxygen is a chemical element with the symbol O and atomic number 8. "
            "It is a member of the chalcogen group in the periodic table, a highly "
            "reactive nonmetal, and an oxidizing agent that readily forms oxides with "
            "most elements as well as with other compounds. After hydrogen and helium, "
            "oxygen is the third-most abundant element in the universe by mass."
        ),
        "question": "What is the atomic number of oxygen?"
    },
    "Tecnología - Deep Learning": {
        "context": (
            "Deep learning is part of a broader family of machine learning methods "
            "based on artificial neural networks with representation learning. Learning "
            "can be supervised, semi-supervised or unsupervised. Architectures such as "
            "deep neural networks, recurrent neural networks, convolutional neural "
            "networks and transformers have been applied to fields including natural "
            "language processing, computer vision, speech recognition, and audio analysis."
        ),
        "question": "What architectures are used in deep learning?"
    },
    "Geografía - Colombia": {
        "context": (
            "Colombia is a country located in the northwestern part of South America. "
            "It is bordered by Panama, Venezuela, Brazil, Ecuador, and Peru. The capital "
            "city is Bogotá, and the country has a population of approximately 51 million "
            "people. Colombia is known for its rich biodiversity, coffee production, "
            "and cultural heritage. The city of Cali is known as the salsa capital of "
            "the world and is home to several universities including the Universidad "
            "Autónoma de Occidente."
        ),
        "question": "What is Colombia's capital city?"
    },
    "Sin respuesta (SQuAD 2.0)": {
        "context": (
            "The Amazon rainforest covers most of the Amazon basin of South America. "
            "This basin encompasses 7,000,000 square kilometers of which 5,500,000 "
            "are covered by the rainforest. This region includes territory belonging "
            "to nine nations, with the majority in Brazil."
        ),
        "question": "What is the population of the Amazon rainforest?"
    },
}


# =====================================================================
# FUNCIONES AUXILIARES
# =====================================================================
def highlight_answer(context, start, end, answer):
    """
    Resalta la respuesta dentro del contexto usando HTML.

    Toma el texto original y envuelve la parte de la respuesta
    en una etiqueta <mark> con fondo verde para que se vea
    resaltada en la interfaz.

    Ejemplo:
        Input:  "Einstein nació en Ulm, Alemania.", start=19, end=33
        Output: "Einstein nació en <mark>Ulm, Alemania</mark>."
    """
    if start >= 0 and end > start and answer:
        before = context[:start]
        highlighted = context[start:end]
        after = context[end:]
        return (
            f'{before}'
            f'<mark style="background-color: #90EE90; padding: 2px 4px; '
            f'border-radius: 3px; font-weight: bold;">{highlighted}</mark>'
            f'{after}'
        )
    return context


def plot_logits(start_logits, end_logits, tokens, ctx_start, ctx_end, top_k=30):
    """
    Crea un gráfico de barras horizontales mostrando la probabilidad
    de que cada token sea el INICIO o FIN de la respuesta.

    ¿Qué son los logits?
    Son los scores crudos del modelo antes de convertirlos a probabilidades.
    Aplicamos softmax para convertirlos a probabilidades (0 a 1).

    La barra VERDE más larga indica dónde el modelo cree que EMPIEZA la respuesta.
    La barra ROJA más larga indica dónde el modelo cree que TERMINA la respuesta.

    Args:
        start_logits: array con un score por token (inicio)
        end_logits: array con un score por token (fin)
        tokens: lista de strings con los tokens
        ctx_start: índice donde empieza el contexto
        ctx_end: índice donde termina el contexto
        top_k: máximo de tokens a mostrar (para legibilidad)
    """
    # Solo mostrar tokens del contexto (no de la pregunta)
    ctx_tokens = tokens[ctx_start:min(ctx_end, ctx_start + top_k)]
    ctx_start_logits = start_logits[ctx_start:ctx_start + len(ctx_tokens)]
    ctx_end_logits = end_logits[ctx_start:ctx_start + len(ctx_tokens)]

    # Aplicar softmax para convertir a probabilidades
    start_probs = np.exp(ctx_start_logits - np.max(ctx_start_logits))
    start_probs = start_probs / start_probs.sum()
    end_probs = np.exp(ctx_end_logits - np.max(ctx_end_logits))
    end_probs = end_probs / end_probs.sum()

    # Limpiar nombres de tokens (quitar ▁ del SentencePiece)
    clean_tokens = [t.replace("▁", " ").strip() or "·" for t in ctx_tokens]

    fig, axes = plt.subplots(2, 1, figsize=(12, 5))

    # Start logits
    colors_s = ['#2ecc71' if p == max(start_probs) else '#bdc3c7' for p in start_probs]
    axes[0].barh(range(len(clean_tokens)), start_probs, color=colors_s)
    axes[0].set_yticks(range(len(clean_tokens)))
    axes[0].set_yticklabels(clean_tokens, fontsize=8)
    axes[0].set_title("Probabilidad de INICIO de respuesta", fontweight="bold", fontsize=11)
    axes[0].set_xlabel("Probabilidad")
    axes[0].invert_yaxis()

    # End logits
    colors_e = ['#e74c3c' if p == max(end_probs) else '#bdc3c7' for p in end_probs]
    axes[1].barh(range(len(clean_tokens)), end_probs, color=colors_e)
    axes[1].set_yticks(range(len(clean_tokens)))
    axes[1].set_yticklabels(clean_tokens, fontsize=8)
    axes[1].set_title("Probabilidad de FIN de respuesta", fontweight="bold", fontsize=11)
    axes[1].set_xlabel("Probabilidad")
    axes[1].invert_yaxis()

    plt.tight_layout()
    return fig


def plot_attention_heatmap(attentions, tokens, layer=-1, head=0, max_tokens=40):
    """
    Crea un mapa de calor (heatmap) de los pesos de atención.

    ¿Cómo leer este gráfico?
    - Cada FILA es un token que está "mirando" (Query)
    - Cada COLUMNA es un token que está siendo "mirado" (Key)
    - El COLOR indica cuánta atención se presta:
        Oscuro = mucha atención
        Claro = poca atención
    - Cada fila suma 1.0 (distribución de probabilidad)

    Ejemplo de lectura:
        Si la celda (fila="born", columna="Ulm") es oscura,
        significa que cuando el modelo procesa "born",
        presta mucha atención a "Ulm".

    Args:
        attentions: lista de arrays, uno por capa
        tokens: nombres de los tokens para los ejes
        layer: qué capa visualizar (-1 = última)
        head: qué cabeza de atención visualizar
        max_tokens: límite para legibilidad
    """
    attn = attentions[layer][head]  # (seq_len, seq_len)

    # Limitar tokens para visualización
    n = min(len(tokens), max_tokens)
    attn = attn[:n, :n]
    display_tokens = [t.replace("▁", " ").strip() or "·" for t in tokens[:n]]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(attn, cmap="Blues", aspect="auto")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(display_tokens, rotation=90, fontsize=7)
    ax.set_yticklabels(display_tokens, fontsize=7)
    ax.set_xlabel("Token atendido (Key)", fontsize=10)
    ax.set_ylabel("Token que atiende (Query)", fontsize=10)
    ax.set_title(
        f"Mapa de Atención - Capa {layer if layer >= 0 else len(attentions) + layer}, "
        f"Cabeza {head}",
        fontweight="bold", fontsize=12
    )
    plt.colorbar(im, ax=ax, label="Peso de atención")
    plt.tight_layout()
    return fig


# =====================================================================
# INTERFAZ PRINCIPAL
# =====================================================================
def main():
    # --- Header ---
    st.title("🔍 XLNet - Question Answering")
    st.markdown(
        "**Proyecto Final** | Procesamiento de Datos Secuenciales | "
        "Maestría en IA - UAO 2026-1"
    )
    st.markdown(
        "Artículo: *XLNet: Generalized Autoregressive Pretraining "
        "for Language Understanding* (Yang et al., NeurIPS 2019)"
    )
    st.divider()

    # --- Cargar modelo (con cache para no recargar) ---
    # @st.cache_resource hace que el modelo se cargue UNA SOLA VEZ
    # y se reutilice en todas las interacciones del usuario.
    # Sin esto, cada vez que el usuario hace clic, el modelo
    # se recargaría (~30 segundos cada vez). Con cache es instantáneo.
    @st.cache_resource
    def load_model():
        return XLNetQA("./xlnet-qa-finetuned")

    with st.spinner("Cargando modelo XLNet..."):
        qa_model = load_model()
    st.success("Modelo cargado correctamente")

    # --- Layout principal ---
    col_input, col_output = st.columns([1, 1])

    with col_input:
        st.subheader("📄 Entrada")

        # Selector de ejemplos
        example_name = st.selectbox("Ejemplos precargados (SQuAD 2.0):", list(EXAMPLES.keys()))
        example = EXAMPLES[example_name]

        # Campos de texto
        context = st.text_area(
            "Contexto (el texto donde buscar la respuesta):",
            value=example["context"],
            height=200,
            placeholder="Pega aquí un párrafo de texto..."
        )
        question = st.text_input(
            "Pregunta:",
            value=example["question"],
            placeholder="Escribe tu pregunta aquí..."
        )

        run_button = st.button("🚀 Obtener Respuesta", type="primary", use_container_width=True)

    # --- Guardar resultado en session_state para que persista ---
    # Problema: en Streamlit, cuando haces click en un checkbox o slider,
    # todo el script se re-ejecuta y run_button vuelve a ser False.
    # Solución: guardamos el resultado en st.session_state para que
    # persista entre re-ejecuciones.
    if run_button and context and question:
        with st.spinner("Procesando..."):
            st.session_state["result"] = qa_model.answer(question, context)
            st.session_state["last_question"] = question
            st.session_state["last_context"] = context
            # Limpiar cache de atención cuando hay nueva pregunta
            st.session_state.pop("attentions", None)
            st.session_state.pop("attn_tokens", None)

    with col_output:
        st.subheader("✅ Resultado")

        # Verificar si hay un resultado guardado
        if "result" in st.session_state:
            result = st.session_state["result"]
            saved_question = st.session_state.get("last_question", "")
            saved_context = st.session_state.get("last_context", "")

            # --- Mostrar respuesta ---
            if result["answerable"]:
                st.markdown(f"### Respuesta: `{result['answer']}`")
                st.metric("Confianza", f"{result['score']:.4f}")

                # Contexto con respuesta resaltada
                st.markdown("**Contexto con respuesta resaltada:**")
                highlighted = highlight_answer(
                    saved_context, result["start"], result["end"], result["answer"]
                )
                st.markdown(
                    f'<div style="background-color: #f0f2f6; padding: 15px; '
                    f'border-radius: 8px; line-height: 1.8;">{highlighted}</div>',
                    unsafe_allow_html=True
                )
            else:
                st.warning("⚠️ El modelo no encontró una respuesta en el contexto.")
                st.info(
                    "Esto puede ocurrir porque la pregunta no tiene respuesta "
                    "en el texto proporcionado (característica de SQuAD 2.0)."
                )

            # --- Visualización de logits ---
            st.divider()
            st.subheader("📊 Visualización de Logits")
            st.caption(
                "Los logits indican la probabilidad de que cada token sea el "
                "inicio (verde) o fin (rojo) de la respuesta."
            )

            fig_logits = plot_logits(
                result["start_logits"],
                result["end_logits"],
                result["tokens"],
                result["context_token_start"],
                result["context_token_end"]
            )
            st.pyplot(fig_logits)
            plt.close(fig_logits)

            # --- Mapa de atención ---
            # Ahora está FUERA del if run_button, así que persiste
            # cuando el usuario interactúa con el checkbox y sliders
            st.divider()
            st.subheader("🧠 Mapa de Atención")

            show_attention = st.checkbox("Mostrar mapa de atención (puede tardar)")
            if show_attention:
                # Calcular atención y guardarla en session_state
                if "attentions" not in st.session_state:
                    with st.spinner("Calculando pesos de atención..."):
                        attns, attn_toks = qa_model.get_attention_weights(
                            saved_question, saved_context
                        )
                        st.session_state["attentions"] = attns
                        st.session_state["attn_tokens"] = attn_toks

                attentions = st.session_state["attentions"]
                attn_tokens = st.session_state["attn_tokens"]

                num_layers = len(attentions)
                num_heads = attentions[0].shape[0]

                col_l, col_h = st.columns(2)
                with col_l:
                    layer = st.slider("Capa:", 0, num_layers - 1, num_layers - 1)
                with col_h:
                    head = st.slider("Cabeza:", 0, num_heads - 1, 0)

                fig_attn = plot_attention_heatmap(attentions, attn_tokens, layer, head)
                st.pyplot(fig_attn)
                plt.close(fig_attn)

                st.caption(
                    "Cada celda muestra cuánta 'atención' presta un token (fila) "
                    "a otro token (columna). Colores más oscuros = más atención."
                )
            else:
                # Si desactiva el checkbox, limpiar cache de atención
                if "attentions" in st.session_state:
                    del st.session_state["attentions"]
                    del st.session_state["attn_tokens"]

        elif run_button:
            st.warning("Por favor ingresa un contexto y una pregunta.")

    # --- Sección informativa ---
    st.divider()
    with st.expander("ℹ️ Sobre XLNet y este proyecto"):
        st.markdown("""
        ### Arquitectura XLNet

        **XLNet** combina lo mejor de dos paradigmas de preentrenamiento:

        | Paradigma | Modelo | Ventaja | Limitación |
        |-----------|--------|---------|-----------|
        | Autoregresivo (AR) | GPT | No usa [MASK], modela dependencias | Solo contexto unidireccional |
        | Autoencoding (AE) | BERT | Contexto bidireccional | Asume independencia, usa [MASK] |
        | **Permutation LM** | **XLNet** | **Bidireccional + sin [MASK] + dependencias** | Más costoso |

        ### Innovaciones clave:
        1. **Permutation Language Modeling**: Permuta el orden de factorización para capturar contexto bidireccional
        2. **Two-Stream Self-Attention**: Content stream (ve el token) + Query stream (solo posición)
        3. **Transformer-XL backbone**: Segment recurrence + relative positional encoding

        ### Proceso de inferencia QA:
        1. **Tokenizar**: pregunta + contexto → tokens SentencePiece
        2. **Forward pass**: tokens → XLNet (24 capas) → start_logits + end_logits
        3. **Extraer respuesta**: argmax de start y end logits dentro del contexto
        4. **Decodificar**: tokens → texto de respuesta

        ### Referencias:
        - Paper: [XLNet: Generalized Autoregressive Pretraining for Language Understanding](https://arxiv.org/abs/1906.08237)
        - Código original: [github.com/zihangdai/xlnet](https://github.com/zihangdai/xlnet)
        - Modelo usado: [ahotrod/xlnet-large-cased-squad2](https://huggingface.co/ahotrod/xlnet-large-cased-squad2)
        """)


if __name__ == "__main__":
    main()
