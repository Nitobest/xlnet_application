"""
=====================================================================
XLNet QA - Aplicación Interactiva con Streamlit
=====================================================================
Proyecto Final - Procesamiento de Datos Secuenciales
Maestría en Inteligencia Artificial - UAO 2026-1

¿QUÉ HACE ESTE ARCHIVO?
    Crea una interfaz web interactiva usando Streamlit donde:
    1. El usuario puede pegar un texto (contexto) o elegir un ejemplo
    2. Escribir una pregunta
    3. Ver la respuesta resaltada en el texto con nivel de confianza
    4. Explorar los tokens de entrada (vista SentencePiece + formato XLNet)
    5. Ver los top-5 candidatos y la matriz de probabilidades de spans
    6. Visualizar la distribución de logits por token
    7. Explorar los mapas de atención capa a capa y cabeza a cabeza
    8. Comparar todas las cabezas de atención de una capa simultáneamente

CÓMO EJECUTAR:
    streamlit run app.py
=====================================================================
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import pandas as pd

matplotlib.use("Agg")

# =====================================================================
# CONFIGURACIÓN DE LA PÁGINA — debe ser el primer comando Streamlit
# =====================================================================
st.set_page_config(
    page_title="XLNet QA — UAO 2026-1",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================================
# ESTILOS GLOBALES (CSS inyectado)
# =====================================================================
st.markdown("""
<style>
/* ── Fondo general ─────────────────────────────────────────────── */
.stApp { background-color: #F0F4F8; }

/* ── Ocultar elementos de Streamlit que no necesitamos ─────────── */
#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }
header    { visibility: hidden; }

/* ── Sidebar oscura (tema académico navy) ───────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1B2A4A 0%, #243B55 100%) !important;
    border-right: none;
}
[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] .stMarkdown li,
[data-testid="stSidebar"] .stMarkdown span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stCaption { color: #CBD5E1 !important; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #F1F5F9 !important; }
[data-testid="stSidebar"] table  { color: #CBD5E1 !important; }
[data-testid="stSidebar"] th     { color: #93C5FD !important; border-color: rgba(255,255,255,0.15) !important; }
[data-testid="stSidebar"] td     { color: #CBD5E1 !important; border-color: rgba(255,255,255,0.08) !important; }
[data-testid="stSidebar"] code   { background: rgba(255,255,255,0.12) !important; color: #93C5FD !important; }
[data-testid="stSidebar"] hr     { border-color: rgba(255,255,255,0.15) !important; }
[data-testid="stSidebar"] strong { color: #E2E8F0 !important; }

/* ── Tabs ──────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    background-color: #E2E8F0;
    border-radius: 12px;
    padding: 4px 6px;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: #64748B;
    font-weight: 600;
    font-size: 0.85rem;
    padding: 6px 16px;
    background: transparent;
}
.stTabs [aria-selected="true"] {
    background: white !important;
    color: #1B2A4A !important;
    box-shadow: 0 2px 8px rgba(0,0,0,0.10);
}
.stTabs [data-baseweb="tab-panel"] {
    background: white;
    border-radius: 0 12px 12px 12px;
    padding: 24px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}

/* ── Métricas ───────────────────────────────────────────────────── */
[data-testid="metric-container"] {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 12px 18px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
}
[data-testid="metric-container"] label { color: #64748B !important; font-weight: 600; font-size: 0.78rem; }
[data-testid="metric-container"] [data-testid="stMetricValue"] { color: #1B2A4A !important; font-weight: 700; }

/* ── Botones ────────────────────────────────────────────────────── */
.stButton > button {
    border-radius: 10px;
    font-weight: 600;
    letter-spacing: 0.3px;
    transition: all 0.2s ease;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #1B2A4A, #2563EB);
    border: none;
    color: white;
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #243B55, #3B82F6);
    box-shadow: 0 4px 12px rgba(37,99,235,0.4);
    transform: translateY(-1px);
}
.stButton > button[kind="secondary"] {
    border-color: #2563EB;
    color: #2563EB;
}

/* ── Inputs / Textareas ─────────────────────────────────────────── */
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea {
    border-radius: 8px;
    border: 1.5px solid #CBD5E1;
    background: white;
    font-size: 0.9rem;
    transition: border-color 0.2s;
}
[data-testid="stTextInput"] input:focus,
[data-testid="stTextArea"] textarea:focus { border-color: #2563EB; }

/* ── Selectbox ──────────────────────────────────────────────────── */
[data-testid="stSelectbox"] > div > div {
    border-radius: 8px;
    border: 1.5px solid #CBD5E1;
}

/* ── Expander ───────────────────────────────────────────────────── */
[data-testid="stExpander"] {
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    background: white;
    box-shadow: 0 1px 4px rgba(0,0,0,0.04);
}
[data-testid="stExpander"] summary {
    font-weight: 600;
    color: #1B2A4A;
    font-size: 0.95rem;
}

/* ── Success / Warning / Info ───────────────────────────────────── */
[data-testid="stAlert"] { border-radius: 10px; }

/* ── Dataframes ─────────────────────────────────────────────────── */
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

/* ── Divisores ──────────────────────────────────────────────────── */
hr { border-color: #E2E8F0; margin: 8px 0; }

/* ── Spinner ────────────────────────────────────────────────────── */
.stSpinner > div { border-top-color: #2563EB !important; }

/* ── Progress bar ───────────────────────────────────────────────── */
[data-testid="stProgress"] > div > div {
    border-radius: 99px;
    height: 10px;
}
</style>
""", unsafe_allow_html=True)

# =====================================================================
# TEMA GLOBAL PARA MATPLOTLIB
# Aplica a todas las gráficas de la aplicación
# =====================================================================
plt.rcParams.update({
    "figure.facecolor":      "#FFFFFF",
    "axes.facecolor":        "#FAFBFC",
    "axes.grid":             True,
    "grid.color":            "#E2E8F0",
    "grid.linewidth":        0.8,
    "grid.alpha":            0.7,
    "axes.spines.top":       False,
    "axes.spines.right":     False,
    "axes.spines.left":      True,
    "axes.spines.bottom":    True,
    "axes.edgecolor":        "#CBD5E1",
    "axes.linewidth":        0.8,
    "font.family":           "sans-serif",
    "font.size":             10,
    "axes.titleweight":      "bold",
    "axes.titlesize":        12,
    "axes.labelsize":        10,
    "axes.labelcolor":       "#374151",
    "xtick.color":           "#6B7280",
    "ytick.color":           "#6B7280",
    "text.color":            "#1F2937",
    "figure.dpi":            130,
})

# Paleta de colores consistente
C_NAVY   = "#1B2A4A"
C_BLUE   = "#2563EB"
C_GREEN  = "#059669"
C_LGREEN = "#6EE7B7"
C_RED    = "#DC2626"
C_LRED   = "#FCA5A5"
C_ORANGE = "#D97706"
C_GRAY   = "#9CA3AF"
C_LGRAY  = "#E5E7EB"

# =====================================================================
# EJEMPLOS PRECARGADOS
# =====================================================================
EXAMPLES = {
    "Selecciona un ejemplo...": {"context": "", "question": ""},
    "Historia — Beyoncé": {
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
    "Ciencia — Oxígeno": {
        "context": (
            "Oxygen is a chemical element with the symbol O and atomic number 8. "
            "It is a member of the chalcogen group in the periodic table, a highly "
            "reactive nonmetal, and an oxidizing agent that readily forms oxides with "
            "most elements as well as with other compounds. After hydrogen and helium, "
            "oxygen is the third-most abundant element in the universe by mass."
        ),
        "question": "What is the atomic number of oxygen?"
    },
    "Tecnología — Deep Learning": {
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
    "Geografía — Colombia / UAO": {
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
    "XLNet — Arquitectura": {
        "context": (
            "XLNet is a generalized autoregressive pretraining method that leverages "
            "the best of both autoregressive language modeling and autoencoding. "
            "It was proposed by Zhilin Yang, Zihang Dai, Yiming Yang, Jaime Carbonell, "
            "Ruslan Salakhutdinov, and Quoc V. Le at NeurIPS 2019. XLNet uses Permutation "
            "Language Modeling to capture bidirectional context without relying on "
            "corrupted input like BERT. The model employs a Two-Stream Self-Attention "
            "mechanism and integrates Transformer-XL as its backbone for handling "
            "long-range dependencies through segment recurrence."
        ),
        "question": "What training objective does XLNet use?"
    },
}


# =====================================================================
# FUNCIONES AUXILIARES DE CÓMPUTO
# =====================================================================

def _softmax(x):
    """Softmax numéricamente estable — evita overflow con valores grandes."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()


def highlight_answer(context, start, end, answer):
    """
    Envuelve el span de respuesta en HTML con fondo verde.
    Devuelve el contexto completo con la respuesta marcada visualmente.
    """
    if start >= 0 and end > start and answer:
        return (
            f'{context[:start]}'
            f'<mark style="background: linear-gradient(120deg,#D1FAE5,#6EE7B7); '
            f'padding: 2px 5px; border-radius: 4px; font-weight: 700; '
            f'color: #065F46; border-bottom: 2px solid #059669;">'
            f'{context[start:end]}</mark>'
            f'{context[end:]}'
        )
    return context


def render_tokens_html(tokens, ctx_start, ctx_end):
    """
    Genera chips HTML coloreados por rol en la secuencia XLNet.

    Formato de entrada de XLNet (único, diferente a BERT):
        [pregunta] <SEP> [contexto] <SEP> <CLS>
        ─────────────── ─────────────────── ────
            Azul               Verde          Gris

    Nota: XLNet coloca <CLS> al FINAL (BERT lo pone al inicio).
    El ▁ de SentencePiece marca inicio de palabra → lo mostramos como ·

    Colores:
        Azul  → tokens de la pregunta
        Verde → tokens del contexto (donde busca la respuesta)
        Gris  → tokens especiales (<SEP>, <CLS>)
    """
    SPECIALS = {"<sep>", "<cls>", "[SEP]", "[CLS]", "<pad>"}

    styles = {
        "question": ("background:#DBEAFE; color:#1E40AF; border:1px solid #93C5FD;"),
        "context":  ("background:#D1FAE5; color:#065F46; border:1px solid #6EE7B7;"),
        "special":  ("background:#F1F5F9; color:#64748B; border:1px solid #CBD5E1;"),
    }

    html = (
        '<div style="font-family: monospace; font-size: 12px; '
        'line-height: 2.6; word-wrap: break-word; padding: 12px 4px;">'
    )

    for i, token in enumerate(tokens):
        display = token.replace("▁", "·")
        if token.lower() in SPECIALS:
            role = "special"
        elif i < ctx_start:
            role = "question"
        elif i < ctx_end:
            role = "context"
        else:
            role = "special"

        html += (
            f'<span title="idx={i} | {token}" '
            f'style="{styles[role]} border-radius:5px; padding:2px 6px; '
            f'margin:2px; display:inline-block; font-size:11px; '
            f'cursor:default; font-weight:500;">{display}</span>'
        )

    html += "</div>"
    return html


def get_top_k_spans(start_logits, end_logits, tokens, ctx_start, ctx_end, k=5, max_span=25):
    """
    Calcula los K mejores spans candidatos como respuesta.

    Para cada par (i, j) con i ≤ j dentro del contexto, el score es:
        score(i,j) = P(inicio=i) × P(fin=j)

    Esto muestra que el modelo rankea TODOS los spans posibles
    y selecciona el de mayor probabilidad combinada.

    Args:
        max_span: máximo de tokens que puede tener una respuesta.
    Returns:
        Lista de dicts con Rank, texto, score, longitud en tokens.
    """
    sl = start_logits[ctx_start:ctx_end]
    el = end_logits[ctx_start:ctx_end]
    sp = _softmax(sl)
    ep = _softmax(el)

    n = len(sp)
    candidates = []

    for i in range(n):
        for j in range(i, min(i + max_span, n)):
            score = float(sp[i] * ep[j])
            span_toks = tokens[ctx_start + i : ctx_start + j + 1]
            span_text = "".join(t.replace("▁", " ") for t in span_toks).strip()
            if span_text and not all(c in "·▁<>[]/ " for c in span_text):
                candidates.append({
                    "Rank":                0,
                    "Respuesta candidata": span_text,
                    "Score":              score,
                    "Tokens":             j - i + 1,
                })

    candidates.sort(key=lambda x: x["Score"], reverse=True)

    # Deduplicar por texto
    seen, unique = set(), []
    for c in candidates:
        if c["Respuesta candidata"] not in seen:
            seen.add(c["Respuesta candidata"])
            unique.append(c)
        if len(unique) >= k:
            break

    for i, c in enumerate(unique):
        c["Rank"] = i + 1

    return unique


# =====================================================================
# FUNCIONES DE VISUALIZACIÓN
# =====================================================================

def plot_logits(start_logits, end_logits, tokens, ctx_start, ctx_end, top_k=30):
    """
    Gráfico de barras horizontales (side-by-side) con la probabilidad
    de que cada token del contexto sea el INICIO o FIN de la respuesta.

    Solo muestra los primeros top_k tokens del contexto para legibilidad.
    Las líneas punteadas marcan el pico máximo de cada distribución.
    """
    n = min(ctx_end - ctx_start, top_k)
    ctx_toks = tokens[ctx_start : ctx_start + n]
    sl = start_logits[ctx_start : ctx_start + n]
    el = end_logits[ctx_start : ctx_start + n]

    sp = _softmax(sl)
    ep = _softmax(el)
    clean = [t.replace("▁", " ").strip() or "·" for t in ctx_toks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, max(6, n * 0.32)))
    fig.patch.set_facecolor("white")

    # ── Inicio ──────────────────────────────────────────────────────
    colors_s = [C_GREEN if p == max(sp) else C_LGREEN for p in sp]
    bars = ax1.barh(range(n), sp, color=colors_s, edgecolor="white", linewidth=0.5, height=0.7)
    ax1.set_yticks(range(n))
    ax1.set_yticklabels(clean, fontsize=8.5)
    ax1.set_xlabel("Probabilidad (softmax)", fontsize=9)
    ax1.set_title("P(token = INICIO de respuesta)", fontsize=11, color=C_NAVY, pad=10)
    ax1.invert_yaxis()
    ax1.axvline(x=max(sp), color=C_GREEN, linestyle="--", linewidth=1.2, alpha=0.7, zorder=0)
    ax1.set_xlim(left=0)
    # Valor del pico
    peak_idx = int(np.argmax(sp))
    ax1.annotate(f"{max(sp):.3f}", xy=(max(sp), peak_idx),
                 xytext=(max(sp) + 0.005, peak_idx - 0.5),
                 fontsize=8, color=C_GREEN, fontweight="bold")

    # ── Fin ─────────────────────────────────────────────────────────
    colors_e = [C_RED if p == max(ep) else C_LRED for p in ep]
    ax2.barh(range(n), ep, color=colors_e, edgecolor="white", linewidth=0.5, height=0.7)
    ax2.set_yticks(range(n))
    ax2.set_yticklabels(clean, fontsize=8.5)
    ax2.set_xlabel("Probabilidad (softmax)", fontsize=9)
    ax2.set_title("P(token = FIN de respuesta)", fontsize=11, color=C_NAVY, pad=10)
    ax2.invert_yaxis()
    ax2.axvline(x=max(ep), color=C_RED, linestyle="--", linewidth=1.2, alpha=0.7, zorder=0)
    ax2.set_xlim(left=0)
    peak_idx_e = int(np.argmax(ep))
    ax2.annotate(f"{max(ep):.3f}", xy=(max(ep), peak_idx_e),
                 xytext=(max(ep) + 0.005, peak_idx_e - 0.5),
                 fontsize=8, color=C_RED, fontweight="bold")

    fig.suptitle(
        "Distribución de Logits sobre tokens del contexto\n"
        "La respuesta final = span entre el pico verde (inicio) y el pico rojo (fin)",
        fontsize=12, fontweight="bold", color=C_NAVY, y=1.01
    )
    plt.tight_layout()
    return fig


def plot_span_probability_matrix(start_logits, end_logits, tokens, ctx_start, ctx_end, max_tokens=35):
    """
    Matriz 2D donde celda (i, j) = P(inicio=i) × P(fin=j).

    Visualiza TODOS los spans posibles simultáneamente.
    Más oscuro = span más probable como respuesta.
    El triángulo inferior (j < i) está enmascarado — inválido.

    Este gráfico es exclusivo de tareas de QA extractivo y
    permite ver claramente la distribución de hipótesis del modelo.
    """
    n = min(ctx_end - ctx_start, max_tokens)
    sl = start_logits[ctx_start : ctx_start + n]
    el = end_logits[ctx_start : ctx_start + n]
    sp = _softmax(sl)
    ep = _softmax(el)

    matrix = np.outer(sp, ep)
    # Enmascarar spans inválidos (fin antes que inicio)
    matrix = np.where(np.tril(np.ones_like(matrix), k=-1).astype(bool), np.nan, matrix)

    display = [t.replace("▁", " ").strip() or "·" for t in tokens[ctx_start : ctx_start + n]]

    fig, ax = plt.subplots(figsize=(11, 9))
    fig.patch.set_facecolor("white")

    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color="#F8FAFC")   # color para NaN (triángulo enmascarado)

    im = ax.imshow(matrix, cmap=cmap, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(display, rotation=90, fontsize=7)
    ax.set_yticklabels(display, fontsize=7)
    ax.set_xlabel("Posición de FIN de respuesta  (end token)", fontsize=10, labelpad=8)
    ax.set_ylabel("Posición de INICIO de respuesta  (start token)", fontsize=10, labelpad=8)
    ax.set_title(
        "Matriz de Candidatos: P(inicio = i) × P(fin = j)\n"
        "Cada celda es un span candidato — más oscuro = más probable",
        fontsize=12, fontweight="bold", color=C_NAVY, pad=12
    )

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Score combinado  P(start) × P(end)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    plt.tight_layout()
    return fig


def plot_attention_heatmap(attentions, tokens, layer, head, max_tokens=40):
    """
    Mapa de calor de los pesos de atención de una capa y cabeza.

    Fila i  = token Query  → el que "pregunta"
    Col  j  = token Key    → el que "responde"
    Valor   = cuánta atención presta token_i al token_j

    Los pesos de cada fila suman 1.0 (distribución de probabilidad).
    Las celdas oscuras indican alta atención.

    Fórmula:   Attention(Q, K, V) = softmax(Q·Kᵀ / √d_k) · V
    """
    attn = attentions[layer][head]
    n = min(len(tokens), max_tokens)
    attn = attn[:n, :n]
    display = [t.replace("▁", " ").strip() or "·" for t in tokens[:n]]

    fig, ax = plt.subplots(figsize=(11, 9))
    fig.patch.set_facecolor("white")

    im = ax.imshow(attn, cmap="Blues", aspect="auto", interpolation="nearest",
                   vmin=0, vmax=attn.max())
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(display, rotation=90, fontsize=7)
    ax.set_yticklabels(display, fontsize=7)
    ax.set_xlabel("Token atendido  —  Key  (K)", fontsize=10, labelpad=8)
    ax.set_ylabel("Token que atiende  —  Query  (Q)", fontsize=10, labelpad=8)
    ax.set_title(
        f"Mapa de Atención  |  Capa {layer}  |  Cabeza {head}\n"
        f"Attn(Q,K,V) = softmax(Q·Kᵀ / √d_k) · V",
        fontsize=12, fontweight="bold", color=C_NAVY, pad=12
    )

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Peso de atención", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    plt.tight_layout()
    return fig


def plot_all_heads(attentions, tokens, layer, max_tokens=20):
    """
    Grid con TODAS las cabezas de atención de una capa.

    En Multi-Head Attention el modelo aprende h proyecciones
    lineales distintas de Q, K y V. Cada cabeza se especializa:
      - Algunas capturan relaciones locales (tokens adyacentes)
      - Otras capturan dependencias de largo rango
      - Algunas focalizan en tokens sintácticos (<SEP>, puntuación)
      - Otras en tokens semánticamente relevantes

    Ver las 12 cabezas juntas revela esta especialización emergente.
    """
    num_heads = attentions[layer].shape[0]
    n = min(len(tokens), max_tokens)
    display = [t.replace("▁", " ").strip() or "·" for t in tokens[:n]]

    cols = 4
    rows = (num_heads + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 4))
    fig.patch.set_facecolor("white")
    axes = axes.flatten()

    for h in range(num_heads):
        attn = attentions[layer][h][:n, :n]
        axes[h].imshow(attn, cmap="Blues", aspect="auto", interpolation="nearest",
                       vmin=0, vmax=attn.max())
        axes[h].set_title(f"Cabeza {h}", fontsize=9, fontweight="bold", color=C_NAVY, pad=4)
        axes[h].set_xticks(range(n))
        axes[h].set_xticklabels(display, rotation=90, fontsize=5)
        axes[h].set_yticks(range(n))
        axes[h].set_yticklabels(display, fontsize=5)
        axes[h].tick_params(length=2)

    for h in range(num_heads, len(axes)):
        axes[h].set_visible(False)

    fig.suptitle(
        f"Todas las cabezas de atención  —  Capa {layer}\n"
        "Cada cabeza captura un tipo diferente de dependencia lingüística",
        fontsize=14, fontweight="bold", color=C_NAVY, y=1.01
    )
    plt.tight_layout()
    return fig


# =====================================================================
# COMPONENTES HTML REUTILIZABLES
# =====================================================================

def html_section_header(icon, title, subtitle=""):
    """Cabecera de sección con icono, título y subtítulo opcional."""
    sub = f'<p style="color:#64748B; font-size:0.85rem; margin:4px 0 0 0;">{subtitle}</p>' if subtitle else ""
    return f"""
    <div style="border-left: 4px solid {C_BLUE}; padding: 4px 0 4px 14px; margin-bottom: 18px;">
        <h3 style="color:{C_NAVY}; margin:0; font-size:1.1rem;">{icon} {title}</h3>
        {sub}
    </div>
    """

def html_info_pill(label, value, color=C_BLUE):
    """Badge/pill con etiqueta y valor."""
    return (
        f'<span style="background:{color}18; color:{color}; border:1px solid {color}40; '
        f'border-radius:99px; padding:3px 12px; font-size:0.82rem; font-weight:600; '
        f'margin-right:6px; display:inline-block;">{label}: <strong>{value}</strong></span>'
    )

def html_confidence_bar(score):
    """Barra de confianza personalizada con color semántico."""
    if score >= 0.5:
        color, label, bg = "#059669", "Alta", "#D1FAE5"
    elif score >= 0.1:
        color, label, bg = "#D97706", "Media", "#FEF3C7"
    else:
        color, label, bg = "#DC2626", "Baja", "#FEE2E2"
    pct = min(score / 0.6, 1.0) * 100   # normalizar visualmente
    return f"""
    <div style="margin: 10px 0;">
        <div style="display:flex; justify-content:space-between; margin-bottom:5px;">
            <span style="font-size:0.82rem; color:#64748B; font-weight:600;">Confianza del modelo</span>
            <span style="font-size:0.82rem; font-weight:700; color:{color};">
                {label} &nbsp;·&nbsp; {score:.4f}
            </span>
        </div>
        <div style="background:{C_LGRAY}; border-radius:99px; height:10px; overflow:hidden;">
            <div style="width:{pct:.1f}%; background:{color};
                        height:100%; border-radius:99px;
                        transition: width 0.5s ease;"></div>
        </div>
        <div style="display:flex; justify-content:space-between; margin-top:3px;">
            <span style="font-size:0.72rem; color:#9CA3AF;">0.0</span>
            <span style="font-size:0.72rem; color:#9CA3AF;">Umbral mínimo: 0.01</span>
            <span style="font-size:0.72rem; color:#9CA3AF;">≥ 0.5</span>
        </div>
    </div>
    """


# =====================================================================
# APLICACIÓN PRINCIPAL
# =====================================================================
def main():

    # ── Importar modelo ─────────────────────────────────────────────
    from xlnet_inference import XLNetQA

    # =================================================================
    # SIDEBAR
    # =================================================================
    with st.sidebar:
        st.markdown(
            '<h2 style="color:#F1F5F9; font-size:1.1rem; margin-bottom:4px;">'
            '🏗️ Arquitectura del Modelo</h2>',
            unsafe_allow_html=True
        )
        st.markdown("""
| Parámetro | Valor |
|---|---|
| Modelo base | `xlnet-base-cased` |
| Capas Transformer | 12 |
| Cabezas de atención | 12 |
| Dimensión oculta | 768 |
| Feed-Forward dim | 3 072 |
| Parámetros | ~117 M |
| Tokenizador | SentencePiece |
| Vocab size | ~32 000 |
        """)

        st.divider()
        st.markdown(
            '<h3 style="color:#93C5FD; font-size:0.9rem; margin-bottom:8px;">'
            '⚡ Fine-tuning realizado</h3>',
            unsafe_allow_html=True
        )
        st.markdown("""
- **Dataset:** SQuAD 2.0
- **Ejemplos train:** 800
- **Épocas:** 2
- **Batch size:** 4
- **LR:** 3 × 10⁻⁵
- **Max seq length:** 256
        """)

        st.divider()
        st.markdown(
            '<h3 style="color:#93C5FD; font-size:0.9rem; margin-bottom:8px;">'
            '🔑 Innovaciones XLNet</h3>',
            unsafe_allow_html=True
        )
        st.markdown("""
1. **Permutation LM** — contexto bidireccional sin `[MASK]`
2. **Two-Stream Attention** — content stream + query stream
3. **Transformer-XL** — segment recurrence + relative positional encoding
        """)

        st.divider()
        st.markdown(
            '<h3 style="color:#93C5FD; font-size:0.9rem; margin-bottom:6px;">'
            '📐 Formato de entrada</h3>',
            unsafe_allow_html=True
        )
        st.code("[pregunta] <SEP> [contexto] <SEP> <CLS>", language=None)
        st.markdown(
            '<span style="color:#94A3B8; font-size:0.78rem;">'
            'XLNet coloca <code style="background:rgba(255,255,255,0.1);color:#93C5FD;">&lt;CLS&gt;</code> '
            'al <strong style="color:#E2E8F0;">final</strong> — BERT lo pone al inicio</span>',
            unsafe_allow_html=True
        )

        st.divider()
        st.markdown(
            '<p style="color:#64748B; font-size:0.75rem; text-align:center;">'
            'Proyecto Final · UAO 2026-1<br>'
            'Procesamiento de Datos Secuenciales</p>',
            unsafe_allow_html=True
        )

    # =================================================================
    # HEADER BANNER
    # =================================================================
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, {C_NAVY} 0%, #1E40AF 60%, {C_BLUE} 100%);
                border-radius: 16px; padding: 32px 40px; margin-bottom: 28px;
                box-shadow: 0 4px 20px rgba(27,42,74,0.25);">
        <div style="display:flex; align-items:center; gap:16px;">
            <span style="font-size:2.8rem;">🔍</span>
            <div>
                <h1 style="color:white; margin:0; font-size:1.9rem; font-weight:800;
                           letter-spacing:-0.5px;">
                    XLNet — Question Answering Interactivo
                </h1>
                <p style="color:#93C5FD; margin:6px 0 0 0; font-size:0.95rem; font-weight:500;">
                    Proyecto Final &nbsp;·&nbsp; Procesamiento de Datos Secuenciales
                    &nbsp;·&nbsp; Maestría en IA — UAO 2026-1
                </p>
                <p style="color:#BFDBFE; margin:4px 0 0 0; font-size:0.82rem; font-style:italic;">
                    Yang et al., "XLNet: Generalized Autoregressive Pretraining
                    for Language Understanding", NeurIPS 2019
                </p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # =================================================================
    # CARGAR MODELO
    # @st.cache_resource: se carga UNA sola vez, se reutiliza en todas
    # las interacciones (sin esto el modelo se recargaría ~30s por click)
    # =================================================================
    @st.cache_resource
    def load_model():
        return XLNetQA("./xlnet-qa-finetuned")

    with st.spinner("Cargando modelo XLNet fine-tuneado en SQuAD 2.0..."):
        qa_model = load_model()

    st.markdown(f"""
    <div style="background:#ECFDF5; border:1px solid #6EE7B7; border-radius:10px;
                padding:10px 18px; margin-bottom:20px; display:flex;
                align-items:center; gap:10px;">
        <span style="font-size:1.3rem;">✅</span>
        <div>
            <strong style="color:#065F46;">Modelo listo</strong>
            <span style="color:#047857; font-size:0.88rem; margin-left:8px;">
                xlnet-base-cased &nbsp;·&nbsp; fine-tuneado en SQuAD 2.0
                &nbsp;·&nbsp; ~117M parámetros
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # =================================================================
    # PANEL DE ENTRADA Y RESPUESTA
    # =================================================================
    col_input, col_output = st.columns([1, 1], gap="large")

    # ── Entrada ─────────────────────────────────────────────────────
    with col_input:
        st.markdown(f"""
        <div style="background:white; border-radius:14px; padding:22px 24px;
                    border:1px solid {C_LGRAY};
                    box-shadow: 0 2px 10px rgba(0,0,0,0.05);">
            <h3 style="color:{C_NAVY}; margin:0 0 16px 0; font-size:1rem; font-weight:700;">
                📄 Entrada
            </h3>
        """, unsafe_allow_html=True)

        example_name = st.selectbox(
            "Ejemplos precargados (SQuAD 2.0):",
            list(EXAMPLES.keys()),
            help="Selecciona un ejemplo para cargar automáticamente el contexto y la pregunta."
        )
        example = EXAMPLES[example_name]

        context = st.text_area(
            "Contexto — párrafo donde buscar la respuesta:",
            value=example["context"],
            height=185,
            placeholder="Pega aquí un párrafo de texto en inglés...",
            help="El modelo busca la respuesta DENTRO de este texto. Máximo ~512 tokens."
        )
        question = st.text_input(
            "Pregunta:",
            value=example["question"],
            placeholder="Escribe tu pregunta en inglés...",
            help="Formula la pregunta cuya respuesta se encuentre en el contexto."
        )

        run_button = st.button(
            "🚀  Obtener Respuesta",
            type="primary",
            use_container_width=True,
        )

        st.markdown("</div>", unsafe_allow_html=True)

    # ── Ejecutar inferencia ─────────────────────────────────────────
    # Guardamos en session_state: Streamlit re-ejecuta el script
    # completo en cada interacción, por lo que sin session_state
    # los resultados se perderían al mover un slider.
    if run_button and context and question:
        with st.spinner("Ejecutando inferencia..."):
            st.session_state["result"]        = qa_model.answer(question, context)
            st.session_state["last_question"] = question
            st.session_state["last_context"]  = context
            st.session_state.pop("attentions",  None)
            st.session_state.pop("attn_tokens", None)

    # ── Resultado ───────────────────────────────────────────────────
    with col_output:
        st.markdown(f"""
        <div style="background:white; border-radius:14px; padding:22px 24px;
                    border:1px solid {C_LGRAY};
                    box-shadow: 0 2px 10px rgba(0,0,0,0.05); min-height: 320px;">
            <h3 style="color:{C_NAVY}; margin:0 0 16px 0; font-size:1rem; font-weight:700;">
                ✅ Resultado
            </h3>
        """, unsafe_allow_html=True)

        if "result" in st.session_state:
            result        = st.session_state["result"]
            saved_ctx     = st.session_state.get("last_context",  "")
            saved_q       = st.session_state.get("last_question", "")

            if result["answerable"]:
                # Respuesta destacada
                st.markdown(
                    f'<div style="background:linear-gradient(135deg,{C_NAVY}12,{C_BLUE}10); '
                    f'border-radius:10px; padding:14px 18px; margin-bottom:14px;">'
                    f'<p style="color:#64748B; font-size:0.78rem; font-weight:600; '
                    f'margin:0 0 4px 0; text-transform:uppercase; letter-spacing:0.5px;">Respuesta</p>'
                    f'<p style="color:{C_NAVY}; font-size:1.3rem; font-weight:800; margin:0;">'
                    f'{result["answer"]}</p>'
                    f'</div>',
                    unsafe_allow_html=True
                )

                # Barra de confianza
                st.markdown(html_confidence_bar(result["score"]), unsafe_allow_html=True)

                # Métricas secundarias
                c1, c2, c3 = st.columns(3)
                c1.metric("Score", f"{result['score']:.4f}")
                c2.metric("Char inicio", result["start"])
                c3.metric("Char fin",   result["end"])

                # Contexto con respuesta resaltada
                st.markdown(
                    f'<p style="color:{C_NAVY}; font-weight:600; font-size:0.85rem; '
                    f'margin:16px 0 6px 0;">Respuesta en contexto:</p>',
                    unsafe_allow_html=True
                )
                highlighted = highlight_answer(
                    saved_ctx, result["start"], result["end"], result["answer"]
                )
                st.markdown(
                    f'<div style="background:#F8FAFC; border-left:4px solid {C_GREEN}; '
                    f'border-radius:0 10px 10px 0; padding:14px 18px; '
                    f'line-height:1.9; font-size:0.92rem; color:#374151;">'
                    f'{highlighted}</div>',
                    unsafe_allow_html=True
                )

            else:
                st.markdown(
                    f'<div style="background:#FEF2F2; border:1px solid #FECACA; '
                    f'border-radius:10px; padding:20px; text-align:center;">'
                    f'<p style="font-size:2rem; margin:0;">⚠️</p>'
                    f'<p style="color:#991B1B; font-weight:700; margin:8px 0 4px;">Sin respuesta</p>'
                    f'<p style="color:#DC2626; font-size:0.85rem; margin:0;">'
                    f'Score: {result["score"]:.6f} — por debajo del umbral (0.01)</p>'
                    f'<p style="color:#B45309; font-size:0.82rem; margin:8px 0 0 0; '
                    f'background:#FFFBEB; padding:6px 12px; border-radius:6px;">'
                    f'Característica de SQuAD 2.0: algunas preguntas no tienen respuesta en el contexto.</p>'
                    f'</div>',
                    unsafe_allow_html=True
                )

        elif run_button:
            st.warning("Por favor ingresa un contexto y una pregunta.")
        else:
            st.markdown(
                f'<div style="color:#94A3B8; text-align:center; padding:40px 20px;">'
                f'<p style="font-size:2.5rem; margin:0;">💬</p>'
                f'<p style="font-size:0.9rem; margin:8px 0 0 0;">Selecciona un ejemplo o escribe '
                f'tu pregunta y presiona <strong>Obtener Respuesta</strong></p>'
                f'</div>',
                unsafe_allow_html=True
            )

        st.markdown("</div>", unsafe_allow_html=True)

    # =================================================================
    # SECCIÓN DE ANÁLISIS (tabs de visualización)
    # Solo se muestran cuando hay un resultado disponible
    # =================================================================
    if "result" not in st.session_state:
        return

    result    = st.session_state["result"]
    saved_ctx = st.session_state.get("last_context",  "")
    saved_q   = st.session_state.get("last_question", "")

    st.markdown(
        f'<h2 style="color:{C_NAVY}; font-size:1.25rem; font-weight:700; '
        f'margin:32px 0 4px 0;">🔬 Análisis Detallado de Inferencia</h2>'
        f'<p style="color:#64748B; font-size:0.88rem; margin:0 0 16px 0;">'
        f'Explora cada etapa del proceso interno del modelo.</p>',
        unsafe_allow_html=True
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔤  Tokenización",
        "🏆  Candidatos",
        "📊  Logits",
        "🧠  Mapa de Atención",
        "🔬  Todas las Cabezas",
    ])

    # =================================================================
    # TAB 1 — TOKENIZACIÓN
    # Muestra exactamente qué ve el modelo: los subwords de SentencePiece
    # coloreados por rol (pregunta / contexto / especiales)
    # =================================================================
    with tab1:
        st.markdown(html_section_header(
            "🔤", "Tokenización SentencePiece",
            "Representación exacta de lo que recibe el modelo como entrada numérica"
        ), unsafe_allow_html=True)

        # Leyenda
        col_l1, col_l2, col_l3, col_l4 = st.columns(4)
        with col_l1:
            st.markdown(
                '<span style="background:#DBEAFE;color:#1E40AF;border:1px solid #93C5FD;'
                'border-radius:5px;padding:3px 10px;font-size:0.82rem;font-weight:600;">'
                '· Pregunta</span>', unsafe_allow_html=True
            )
        with col_l2:
            st.markdown(
                '<span style="background:#D1FAE5;color:#065F46;border:1px solid #6EE7B7;'
                'border-radius:5px;padding:3px 10px;font-size:0.82rem;font-weight:600;">'
                '· Contexto</span>', unsafe_allow_html=True
            )
        with col_l3:
            st.markdown(
                '<span style="background:#F1F5F9;color:#64748B;border:1px solid #CBD5E1;'
                'border-radius:5px;padding:3px 10px;font-size:0.82rem;font-weight:600;">'
                '· Especiales</span>', unsafe_allow_html=True
            )
        with col_l4:
            st.markdown(
                f'<span style="color:#64748B;font-size:0.82rem;">'
                f'· = inicio de palabra (▁ en SentencePiece)</span>',
                unsafe_allow_html=True
            )

        st.markdown("---")
        st.markdown(
            render_tokens_html(
                result["tokens"],
                result["context_token_start"],
                result["context_token_end"]
            ),
            unsafe_allow_html=True
        )
        st.markdown("---")

        # Métricas de tokenización
        total   = len(result["tokens"])
        q_toks  = result["context_token_start"]
        c_toks  = result["context_token_end"] - result["context_token_start"]
        sp_toks = total - result["context_token_end"]
        uso_pct = total / 512 * 100

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total tokens", total,     help="Longitud total de la secuencia de entrada")
        c2.metric("Pregunta",     q_toks,    help="Tokens que corresponden a la pregunta")
        c3.metric("Contexto",     c_toks,    help="Tokens del contexto donde busca la respuesta")
        c4.metric("Especiales",   sp_toks,   help="Tokens <SEP> y <CLS>")
        c5.metric("Uso del límite", f"{uso_pct:.0f}%", help="XLNet soporta hasta 512 tokens")

        if total >= 480:
            st.warning(
                f"⚠️ La secuencia usa **{total}/512 tokens** — muy cerca del límite. "
                "El texto puede estar siendo truncado, afectando la calidad de la respuesta."
            )

        st.markdown(
            f'<div style="background:#EFF6FF; border-radius:10px; padding:14px 18px; margin-top:12px;">'
            f'<p style="color:#1E40AF; font-weight:700; margin:0 0 6px 0; font-size:0.88rem;">'
            f'📌 Formato único de XLNet vs BERT</p>'
            f'<p style="color:#3B82F6; font-size:0.83rem; margin:0; font-family:monospace;">'
            f'XLNet: &nbsp;[pregunta] &lt;SEP&gt; [contexto] &lt;SEP&gt; <strong>&lt;CLS&gt;</strong> ← al final<br>'
            f'BERT: &nbsp;&nbsp;<strong>&lt;CLS&gt;</strong> [pregunta] [SEP] [contexto] [SEP] ← al inicio</p>'
            f'<p style="color:#6B7280; font-size:0.8rem; margin:6px 0 0 0;">'
            f'XLNet coloca &lt;CLS&gt; al final porque fue diseñado como modelo autoregresivo, '
            f'donde el último token resume toda la secuencia.</p>'
            f'</div>',
            unsafe_allow_html=True
        )

    # =================================================================
    # TAB 2 — CANDIDATOS + MATRIZ DE PROBABILIDADES
    # Muestra los mejores 5 spans y una visualización 2D de todos
    # los posibles spans con sus scores combinados
    # =================================================================
    with tab2:
        st.markdown(html_section_header(
            "🏆", "Top-5 Respuestas Candidatas",
            "El modelo evalúa todos los pares (inicio, fin) posibles y los rankea por P(inicio) × P(fin)"
        ), unsafe_allow_html=True)

        candidates = get_top_k_spans(
            result["start_logits"], result["end_logits"],
            result["tokens"],
            result["context_token_start"], result["context_token_end"],
            k=5
        )

        df = pd.DataFrame(candidates)[["Rank", "Respuesta candidata", "Score", "Tokens"]]
        df["Score (P·P)"] = df["Score"].apply(lambda x: f"{x:.6f}")
        df = df.drop(columns=["Score"])

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Rank":                st.column_config.NumberColumn("🏅", width=60),
                "Respuesta candidata": st.column_config.TextColumn("Respuesta candidata", width="large"),
                "Score (P·P)":         st.column_config.TextColumn("P(inicio) × P(fin)", width=160),
                "Tokens":              st.column_config.NumberColumn("Longitud (tokens)", width=140),
            }
        )

        st.markdown(
            f'<p style="color:#64748B; font-size:0.82rem; margin: 4px 0 20px 0;">'
            f'El candidato #1 es la respuesta final del modelo. Los siguientes muestran '
            f'la incertidumbre: si #1 y #2 tienen scores similares, el modelo tiene baja confianza.</p>',
            unsafe_allow_html=True
        )

        st.markdown("---")
        st.markdown(html_section_header(
            "🗺️", "Matriz de Probabilidades de Spans",
            "Celda (i, j) = P(inicio=i) × P(fin=j) — visualiza todos los candidatos simultáneamente"
        ), unsafe_allow_html=True)

        st.markdown(
            f'<div style="background:#FFFBEB; border-left:4px solid {C_ORANGE}; '
            f'border-radius:0 8px 8px 0; padding:10px 14px; margin-bottom:16px;">'
            f'<p style="color:#92400E; font-size:0.85rem; margin:0;">'
            f'Las celdas más oscuras indican los spans más probables. '
            f'El triángulo inferior está enmascarado (fin no puede preceder al inicio). '
            f'La celda más oscura corresponde a la respuesta seleccionada.</p>'
            f'</div>',
            unsafe_allow_html=True
        )

        fig_matrix = plot_span_probability_matrix(
            result["start_logits"], result["end_logits"],
            result["tokens"],
            result["context_token_start"], result["context_token_end"]
        )
        st.pyplot(fig_matrix)
        plt.close(fig_matrix)

    # =================================================================
    # TAB 3 — LOGITS
    # Distribución de probabilidades token a token para inicio y fin
    # =================================================================
    with tab3:
        st.markdown(html_section_header(
            "📊", "Distribución de Logits por Token",
            "Scores crudos del modelo convertidos a probabilidades vía softmax"
        ), unsafe_allow_html=True)

        st.markdown(
            f'<div style="background:#F0FDF4; border-left:4px solid {C_GREEN}; '
            f'border-radius:0 8px 8px 0; padding:10px 14px; margin-bottom:16px;">'
            f'<p style="color:#065F46; font-size:0.85rem; margin:0;">'
            f'La barra <strong>verde</strong> más larga = token donde el modelo ubica el INICIO.<br>'
            f'La barra <strong>roja</strong> más larga = token donde el modelo ubica el FIN.<br>'
            f'La <strong>respuesta final</strong> es el span de texto entre ambos picos.</p>'
            f'</div>',
            unsafe_allow_html=True
        )

        fig_logits = plot_logits(
            result["start_logits"], result["end_logits"],
            result["tokens"],
            result["context_token_start"], result["context_token_end"]
        )
        st.pyplot(fig_logits)
        plt.close(fig_logits)

        st.markdown(
            f'<div style="background:#EFF6FF; border-radius:8px; padding:10px 16px; margin-top:8px;">'
            f'<p style="color:#1E40AF; font-size:0.83rem; margin:0; font-family:monospace;">'
            f'start_idx = argmax(softmax(start_logits[contexto])) &nbsp;→&nbsp; token de inicio<br>'
            f'end_idx &nbsp;= argmax(softmax(end_logits[contexto])) &nbsp;→&nbsp; token de fin<br>'
            f'score &nbsp;&nbsp;&nbsp;= P(start) × P(end) &nbsp;·&nbsp; if score &lt; 0.01 → sin respuesta</p>'
            f'</div>',
            unsafe_allow_html=True
        )

    # =================================================================
    # TAB 4 — MAPA DE ATENCIÓN (una capa, una cabeza)
    # =================================================================
    with tab4:
        st.markdown(html_section_header(
            "🧠", "Mapa de Atención — Capa y Cabeza Seleccionable",
            "Visualiza qué tokens atiende cada token al procesar la secuencia"
        ), unsafe_allow_html=True)

        st.markdown(
            f'<div style="background:#F8FAFC; border:1px solid {C_LGRAY}; '
            f'border-radius:8px; padding:12px 16px; margin-bottom:16px;">'
            f'<p style="color:{C_NAVY}; font-weight:700; margin:0 0 4px 0; font-size:0.88rem;">'
            f'Cómo leer este mapa:</p>'
            f'<p style="color:#4B5563; font-size:0.83rem; margin:0; line-height:1.6;">'
            f'• <strong>Fila i</strong> = token Query (el que "pregunta")<br>'
            f'• <strong>Columna j</strong> = token Key (el que "responde")<br>'
            f'• <strong>Celda (i,j)</strong> = cuánta atención presta token_i al token_j<br>'
            f'• Cada fila <strong>suma 1.0</strong> (distribución de probabilidad)<br>'
            f'• <strong>Azul oscuro</strong> = mucha atención &nbsp;·&nbsp; '
            f'<strong>Azul claro</strong> = poca atención</p>'
            f'</div>',
            unsafe_allow_html=True
        )

        if "attentions" not in st.session_state:
            col_btn, col_hint = st.columns([1, 2])
            with col_btn:
                if st.button("⚙️  Calcular pesos de atención", type="secondary", use_container_width=True):
                    with st.spinner("Ejecutando forward pass con output_attentions=True..."):
                        attns, attn_toks = qa_model.get_attention_weights(saved_q, saved_ctx)
                        st.session_state["attentions"]  = attns
                        st.session_state["attn_tokens"] = attn_toks
                    st.rerun()
            with col_hint:
                st.markdown(
                    f'<p style="color:#64748B; font-size:0.82rem; margin-top:10px;">'
                    f'Requiere un segundo forward pass con <code>output_attentions=True</code>. '
                    f'Se guarda en caché hasta la próxima pregunta.</p>',
                    unsafe_allow_html=True
                )
        else:
            attentions  = st.session_state["attentions"]
            attn_tokens = st.session_state["attn_tokens"]
            num_layers  = len(attentions)
            num_heads   = attentions[0].shape[0]

            col_l, col_h, col_info = st.columns([1, 1, 2])
            with col_l:
                layer = st.slider("Capa:", 0, num_layers - 1, num_layers - 1, key="single_layer")
            with col_h:
                head = st.slider("Cabeza:", 0, num_heads - 1, 0, key="single_head")
            with col_info:
                st.markdown(
                    f'<div style="background:#EFF6FF; border-radius:8px; padding:8px 14px; margin-top:4px;">'
                    f'<p style="color:#3B82F6; font-size:0.8rem; margin:0;">'
                    f'<strong>Capas 0-3:</strong> patrones sintácticos locales<br>'
                    f'<strong>Capas 4-8:</strong> dependencias de mediano alcance<br>'
                    f'<strong>Capas 9-11:</strong> relaciones semánticas profundas</p>'
                    f'</div>',
                    unsafe_allow_html=True
                )

            fig_attn = plot_attention_heatmap(attentions, attn_tokens, layer, head)
            st.pyplot(fig_attn)
            plt.close(fig_attn)

    # =================================================================
    # TAB 5 — TODAS LAS CABEZAS EN GRID
    # Muestra que cada cabeza se especializa en relaciones distintas
    # =================================================================
    with tab5:
        st.markdown(html_section_header(
            "🔬", "Comparación de Todas las Cabezas de Atención",
            "Cada cabeza aprende proyecciones distintas de Q, K, V — especialización emergente"
        ), unsafe_allow_html=True)

        st.markdown(
            f'<div style="background:#FDF4FF; border-left:4px solid #9333EA; '
            f'border-radius:0 8px 8px 0; padding:10px 14px; margin-bottom:16px;">'
            f'<p style="color:#6B21A8; font-size:0.85rem; margin:0;">'
            f'En <strong>Multi-Head Attention</strong>, el modelo aprende <strong>h = 12</strong> '
            f'proyecciones lineales distintas de Q, K y V en paralelo. '
            f'Algunas cabezas capturan relaciones <em>locales</em> (tokens adyacentes), '
            f'otras de <em>largo rango</em>; algunas se enfocan en sintaxis, otras en semántica. '
            f'Ver las 12 cabezas juntas revela esta especialización emergente.</p>'
            f'</div>',
            unsafe_allow_html=True
        )

        if "attentions" not in st.session_state:
            st.info(
                "Primero calcula los pesos de atención en la pestaña "
                "**🧠 Mapa de Atención** (botón ⚙️ Calcular pesos de atención)."
            )
        else:
            attentions  = st.session_state["attentions"]
            attn_tokens = st.session_state["attn_tokens"]
            num_layers  = len(attentions)

            col_sl, col_desc = st.columns([1, 2])
            with col_sl:
                layer_all = st.slider(
                    "Capa a comparar:",
                    0, num_layers - 1, 0,
                    key="all_heads_layer",
                    help="Capas tempranas (0-2) → sintaxis local. Capas tardías → semántica global."
                )
            with col_desc:
                zona = "Sintaxis local / patrones posicionales" if layer_all <= 3 \
                       else ("Dependencias de alcance medio" if layer_all <= 7 \
                       else "Relaciones semánticas profundas")
                st.markdown(
                    f'<div style="background:#F8FAFC; border-radius:8px; padding:10px 14px; margin-top:6px;">'
                    f'<p style="color:{C_NAVY}; font-weight:700; margin:0; font-size:0.85rem;">'
                    f'Capa {layer_all}</p>'
                    f'<p style="color:#64748B; font-size:0.82rem; margin:2px 0 0 0;">'
                    f'{zona}</p>'
                    f'</div>',
                    unsafe_allow_html=True
                )

            fig_all = plot_all_heads(attentions, attn_tokens, layer_all)
            st.pyplot(fig_all)
            plt.close(fig_all)

            st.markdown(
                f'<p style="color:#64748B; font-size:0.82rem; margin-top:8px;">'
                f'💡 Observa cómo las cabezas producen patrones completamente distintos '
                f'para la misma entrada — esto es la especialización de Multi-Head Attention. '
                f'Compara la capa 0 con la última para ver cómo evoluciona la representación.</p>',
                unsafe_allow_html=True
            )

    # =================================================================
    # EXPANDER: REFERENCIA RÁPIDA (útil durante la sustentación)
    # =================================================================
    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("📚  Referencia rápida — XLNet y QA Extractivo"):
        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown(f"""
#### ¿Por qué XLNet supera a BERT?

| Aspecto | BERT | XLNet |
|---|---|---|
| Objetivo de preentrenamiento | Masked LM | Permutation LM |
| Contexto | Bidireccional | Bidireccional |
| Usa token `[MASK]` | ✅ Sí | ❌ No |
| Independencia entre tokens | Asume | No asume |
| Memoria entre segmentos | No | Sí (Transformer-XL) |
| Positional encoding | Absoluto | Relativo |
| SQuAD 2.0 EM (modelo large) | 82.8 | **87.9** |
| SQuAD 2.0 F1 (modelo large) | 85.5 | **90.6** |

#### Permutation Language Modeling

En vez de enmascarar tokens, XLNet maximiza la log-verosimilitud
esperada sobre **todas las permutaciones** del orden de factorización:

```
max E_{{z~Z_T}} [ Σ_t log p_θ(x_{{z_t}} | x_{{z<t}}) ]
```

Ejemplo con ["New", "York", "is", "a", "city"]:
- **BERT:** P(New|is,a,city) · P(York|is,a,city) → independencia ❌
- **XLNet** [is,a,city,New,York]: P(New|is,a,city) · P(York|**New**,is,a,city) → dependencia ✅
            """)

        with col_b:
            st.markdown(f"""
#### Pipeline de inferencia QA

```
Entrada: pregunta + contexto
      ↓
1. TOKENIZACIÓN (SentencePiece)
   [pregunta] <SEP> [contexto] <SEP> <CLS>
      ↓
2. EMBEDDING + POSITIONAL ENCODING
   Cada token ID → vector de 768 dims
   Encoding relativo (no absoluto como BERT)
      ↓
3. FORWARD PASS (12 capas Transformer)
   Cada capa:
     Q = X · W_q  →  K = X · W_k  →  V = X · W_v
     Attn = softmax(Q·Kᵀ / √768) · V
   Salidas: start_logits, end_logits
      ↓
4. ENMASCARAR tokens de pregunta (→ -∞)
      ↓
5. argmax(softmax(start_logits)) → token inicio
   argmax(softmax(end_logits))   → token fin
      ↓
6. score = P(inicio) × P(fin)
   score < 0.01 → "sin respuesta" (SQuAD 2.0)
      ↓
7. decode(tokens[inicio:fin+1]) → respuesta
```

#### Two-Stream Self-Attention

| Stream | Ve posición z_t | Ve contenido x_{{z_t}} | Propósito |
|---|:---:|:---:|---|
| **Content (h)** | Sí | Sí | Representación del token |
| **Query (g)**   | Sí | No | Predicción del token |

El Query stream resuelve la ambigüedad de predecir sin
ver el propio token — innovación clave de XLNet.
            """)


if __name__ == "__main__":
    main()
