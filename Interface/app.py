"""
Interface Streamlit — Assistant RAG Université Paris 8 (DSIN).
Lancement : python -m streamlit run Interface/app.py
"""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import html as html_lib
import json
import re
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from rag_engine import DEEPFLOW_ENDPOINTS, DEFAULT_PDF_PATH, DSINRagAgent, translate_result_language

st.set_page_config(
    page_title="Assistant RAG — Université Paris 8 (DSIN)",
    layout="wide",
    initial_sidebar_state="expanded",
)

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LOGO_PATH = ASSETS_DIR / "paris8_logo.svg"
ASSISTANT_AVATAR_PATH = ASSETS_DIR / "paris8_avatar.svg"
USER_AVATAR_PATH = ASSETS_DIR / "user_avatar.svg"

LOGO_SVG = LOGO_PATH.read_text(encoding="utf-8") if LOGO_PATH.exists() else ""
LOGO_B64 = base64.b64encode(LOGO_SVG.encode("utf-8")).decode("ascii") if LOGO_SVG else ""
LOGO_IMG_TAG = (
    f'<img src="data:image/svg+xml;base64,{LOGO_B64}" alt="Logo Université Paris 8" style="height:68px;width:auto;">'
    if LOGO_B64
    else ""
)

ASSISTANT_AVATAR = str(ASSISTANT_AVATAR_PATH) if ASSISTANT_AVATAR_PATH.exists() else None
USER_AVATAR = str(USER_AVATAR_PATH) if USER_AVATAR_PATH.exists() else None
AVATAR_8_SVG = ASSISTANT_AVATAR_PATH.read_text(encoding="utf-8") if ASSISTANT_AVATAR_PATH.exists() else ""
AVATAR_8_B64 = base64.b64encode(AVATAR_8_SVG.encode("utf-8")).decode("ascii") if AVATAR_8_SVG else ""
AVATAR_8_IMG_TAG = (
    f'<img src="data:image/svg+xml;base64,{AVATAR_8_B64}" alt="8" class="loading-logo-8">'
    if AVATAR_8_B64
    else '<span class="loading-logo-8-fallback">8</span>'
)

I18N = {
    "fr": {
        "splash_title": "Assistant Conversationnel RAG — Université Paris 8",
        "splash_text": "Posez une question sur le Guide de l'étudiant de Paris 8",
        "splash_loading": "Chargement de l'assistant DeepFlow Paris 8...",
        "sig_prefix": "Réalisé par",
        "hero_sub": "Master 2 I2A • Projet DeepFlow — Université Paris 8",
        "hero_title": "Assistant RAG — Guide de l'étudiant",
        "hero_desc": "Posez une question sur le Guide de l'étudiant de Paris 8",
        "sidebar_appearance": "Apparence",
        "theme_label": "Thème",
        "theme_light": "Clair",
        "theme_dark": "Sombre",
        "sidebar_language": "Langue",
        "lang_label": "Langue / Language",
        "sidebar_cfg": "Configuration RAG",
        "other_params": "Autres paramètres",
        "workflow_label": "Workflow DeepFlow",
        "wf_tooltip_title": "Qu'est-ce qu'un workflow DeepFlow ?",
        "wf_tooltip_intro": "Le workflow est la méthode utilisée pour chercher dans le Guide de l'étudiant.",
        "wf_tooltip_items": [
            ("Hybrid + Rerank (recommandé)", "le plus précis, repère les questions hors sujet (environ 6 s)."),
            ("Hybrid", "bon équilibre entre qualité et vitesse (environ 1 s)."),
            ("Sparse (BM25)", "le plus rapide, idéal pour les sigles comme CVEC ou CROUS (moins de 1 s)."),
            ("Docling Hybrid", "découpe le guide par pages et titres de sections pour garder sa structure (environ 1 s)."),
        ],
        "asked_at_lbl": "Posée le",
        "answered_at_lbl": "Répondu le",
        "timer_running_lbl": "Préparation de la réponse en cours...",
        "loading_steps": [
            "Lecture de votre question",
            "Recherche dans le Guide de l'étudiant",
            "Sélection des passages les plus utiles",
            "Vérification des informations",
            "Rédaction de la réponse",
        ],
        "loading_final": "Encore quelques instants",
        "error_msg": "Une erreur est survenue lors de la génération de la réponse : {error}",
        "elapsed_lbl": "Durée",
        "workflow_help": (
            "**Qu'est-ce qu'un workflow DeepFlow ?**\n\n"
            "C'est la chaîne de recherche documentaire (découpage + modèle + méthode) utilisée pour retrouver les passages du Guide de l'étudiant.\n\n"
            "**Différences entre les 4 workflows :**\n"
            "- **Hybrid + Rerank (Recommandé)** : combine recherche sémantique (BGE-M3) + mots-clés (BM25) + réordonnancement Cross-Encoder (`bge-reranker-v2-m3`). **Meilleure précision** (`nDCG@10 = 0.8776`, `MRR@10 = 0.8889`) et filtrage fiable des questions hors-sujet, mais plus lent sur CPU (~6.4 s).\n"
            "- **Hybrid (Rapide, sans Rerank)** : même base `Recursive` + `BGE-M3` + `BM25` sans Cross-Encoder. **Meilleur compromis qualité/vitesse** (`nDCG@10 = 0.7880`, `Recall@10 = 0.9444` en ~1.2 s).\n"
            "- **Sparse (BM25 ultra-rapide)** : recherche lexicale pure par mots-clés exacts. **Le plus rapide** (~932 ms, `nDCG@10 = 0.7628`) et très fort sur les sigles (`CVEC`, `CROUS`, `SUAPS`), mais moins adapté aux reformulations.\n"
            "- **Docling Hybrid** : découpage structurel en **619 chunks** fins conservant les numéros de page et titres de section (`nDCG@10 = 0.7069`), utile pour la traçabilité mais plus sensible à la fragmentation."
        ),
        "perf_label": "Perf :",
        "top_k_label": "Nombre de sources (top_k)",
        "abst_label": "Seuil d'abstention (rerank_score)",
        "abst_help": "Utilisé uniquement avec l'endpoint Rerank pour bloquer les questions hors-corpus.",
        "visuals_label": "Aperçus visuels des pages PDF",
        "fallback_label": "Mode secours local si DeepFlow hors ligne",
        "fallback_help": "Effectue une recherche locale dans le PDF si le tunnel ngrok DeepFlow est indisponible.",
        "llm_expander": "LLM externe (optionnel)",
        "llm_caption": "Laissez l'URL vide pour utiliser la synthèse extractive autonome (sans clé API).",
        "llm_url": "URL API (OpenAI / Ollama)",
        "llm_model": "Modèle",
        "llm_key": "Clé API",
        "download_pdf": "Télécharger le Guide de l'étudiant (PDF)",
        "pdf_missing": "Corpus PDF introuvable dans `document/guide_etudiant_2026-2027.pdf`.",
        "replay_splash": "Revoir l'écran de chargement",
        "clear_chat": "Effacer la conversation",
        "clear_confirm_title": "Effacer la conversation ?",
        "clear_confirm_body": "Tous les messages de cette session seront supprimés.",
        "clear_confirm_cancel": "Annuler",
        "clear_confirm_ok": "Effacer",
        "examples_title": "Exemples de questions :",
        "examples": [
            ("Inscription", "Quelles sont les étapes de l'inscription administrative à Paris 8 ?"),
            ("Exonération CVEC", "Qui est exonéré de la CVEC ?"),
            ("Horaires BU", "Quels sont les horaires d'ouverture de la bibliothèque universitaire ?"),
            ("Prêt de livres", "Combien de livres peut-on emprunter et pour combien de temps ?"),
            ("Hors-corpus (Q010)", "Quel est le prix du menu du restaurant gastronomique sur le toit du bâtiment A ?"),
        ],
        "fallback_warn": "Le serveur DeepFlow n'a pas répondu ({reason}). Réponse générée via le **mode secours local sur le PDF**.",
        "status_abstained": "Abstention",
        "status_ok": "Réponse sourcée",
        "method_lbl": "Méthode",
        "latency_lbl": "Latence",
        "top_rerank_lbl": "Top rerank",
        "useful_links": "Liens utiles :",
        "act_copy": "Copier",
        "act_copied": "Copié ✓",
        "act_share": "Partager",
        "act_share_email": "Envoyer par e-mail",
        "act_share_copy": "Copier le texte",
        "act_share_subject": "Réponse Assistant RAG — Université Paris 8",
        "act_download": "Télécharger",
        "act_dl_filename": "reponse_paris8",
        "act_like_title": "Réponse utile",
        "act_dislike_title": "Réponse à améliorer",
        "sources_lbl": "Sources retrouvées",
        "visuals_lbl": "Aperçus du PDF",
        "fullscreen_btn": "Plein écran",
        "viewer_title": "Aperçu du Guide de l'étudiant",
        "viewer_prev": "◀ Précédent",
        "viewer_next": "Suivant ▶",
        "viewer_close": "Fermer",
        "viewer_zoom_out": "Zoom −",
        "viewer_zoom_in": "Zoom +",
        "followups_lbl": "**Questions de suivi suggérées :**",
        "chat_placeholder": "Posez une question sur le Guide de l'étudiant de Paris 8...",
        "spinner_txt": "Interrogation de DeepFlow et génération de la réponse...",
        "page_lbl": "Page",
    },
    "en": {
        "splash_title": "RAG Conversational Assistant — Université Paris 8",
        "splash_text": "Ask a question about the Paris 8 Student Guide",
        "splash_loading": "Loading Paris 8 DeepFlow assistant...",
        "sig_prefix": "Created by",
        "hero_sub": "Master 2 I2A • DeepFlow Project — Université Paris 8",
        "hero_title": "RAG Assistant — Student Guide",
        "hero_desc": "Ask a question about the Paris 8 Student Guide",
        "sidebar_appearance": "Appearance",
        "theme_label": "Theme",
        "theme_light": "Light",
        "theme_dark": "Dark",
        "sidebar_language": "Language",
        "lang_label": "Language / Langue",
        "sidebar_cfg": "RAG Settings",
        "other_params": "Other settings",
        "workflow_label": "DeepFlow Workflow",
        "wf_tooltip_title": "What is a DeepFlow workflow?",
        "wf_tooltip_intro": "The workflow is the method used to search the Student Guide.",
        "wf_tooltip_items": [
            ("Hybrid + Rerank (recommended)", "most accurate, detects off-topic questions (about 6 s)."),
            ("Hybrid", "good balance between quality and speed (about 1 s)."),
            ("Sparse (BM25)", "fastest, ideal for acronyms like CVEC or CROUS (under 1 s)."),
            ("Docling Hybrid", "splits the guide by pages and section headings to preserve its structure (about 1 s)."),
        ],
        "asked_at_lbl": "Asked on",
        "answered_at_lbl": "Answered on",
        "timer_running_lbl": "Preparing answer...",
        "loading_steps": [
            "Reading your question",
            "Searching the Student Guide",
            "Selecting the most relevant passages",
            "Verifying the information",
            "Drafting the answer",
        ],
        "loading_final": "Just a moment longer",
        "error_msg": "An error occurred while generating the answer: {error}",
        "elapsed_lbl": "Elapsed",
        "workflow_help": (
            "**What is a DeepFlow workflow?**\n\n"
            "It is the retrieval pipeline (chunking + embedding + search method) used to find relevant passages in the Student Guide.\n\n"
            "**Differences between the 4 workflows:**\n"
            "- **Hybrid + Rerank (Recommended)**: combines semantic search (BGE-M3) + keyword matching (BM25) + Cross-Encoder reranking (`bge-reranker-v2-m3`). **Highest accuracy** (`nDCG@10 = 0.8776`, `MRR@10 = 0.8889`) and reliable out-of-scope filtering, at higher CPU latency (~6.4 s).\n"
            "- **Hybrid (Fast, no Rerank)**: same `Recursive` + `BGE-M3` + `BM25` search without Cross-Encoder. **Best speed/quality trade-off** (`nDCG@10 = 0.7880`, `Recall@10 = 0.9444` in ~1.2 s).\n"
            "- **Sparse (Ultra-fast BM25)**: pure exact-keyword lexical search. **Fastest** (~932 ms, `nDCG@10 = 0.7628`) and ideal for acronyms (`CVEC`, `CROUS`, `SUAPS`), less effective on paraphrased queries.\n"
            "- **Docling Hybrid**: structural chunking into **619 finer chunks** preserving page numbers and section headings (`nDCG@10 = 0.7069`), useful for traceability though more sensitive to fragmentation."
        ),
        "perf_label": "Perf:",
        "top_k_label": "Number of sources (top_k)",
        "abst_label": "Abstention threshold (rerank_score)",
        "abst_help": "Used with the Rerank endpoint to filter out-of-scope questions.",
        "visuals_label": "PDF page visual previews",
        "fallback_label": "Local PDF fallback if DeepFlow is offline",
        "fallback_help": "Runs local search directly on the PDF if the DeepFlow ngrok tunnel is unreachable.",
        "llm_expander": "External LLM (optional)",
        "llm_caption": "Leave URL empty to use standalone extractive synthesis (no API key required).",
        "llm_url": "API URL (OpenAI / Ollama)",
        "llm_model": "Model",
        "llm_key": "API Key",
        "download_pdf": "Download Student Guide (PDF)",
        "pdf_missing": "PDF corpus not found at `document/guide_etudiant_2026-2027.pdf`.",
        "replay_splash": "Replay loading screen",
        "clear_chat": "Clear conversation",
        "clear_confirm_title": "Clear conversation?",
        "clear_confirm_body": "All messages in this session will be deleted.",
        "clear_confirm_cancel": "Cancel",
        "clear_confirm_ok": "Clear",
        "examples_title": "Example questions:",
        "examples": [
            ("Registration", "Quelles sont les étapes de l'inscription administrative à Paris 8 ?"),
            ("CVEC exemption", "Qui est exonéré de la CVEC ?"),
            ("Library hours", "Quels sont les horaires d'ouverture de la bibliothèque universitaire ?"),
            ("Book loans", "Combien de livres peut-on emprunter et pour combien de temps ?"),
            ("Out-of-scope (Q010)", "Quel est le prix du menu du restaurant gastronomique sur le toit du bâtiment A ?"),
        ],
        "fallback_warn": "DeepFlow server did not respond ({reason}). Answer generated using **local PDF fallback mode**.",
        "status_abstained": "Abstained",
        "status_ok": "Sourced answer",
        "method_lbl": "Method",
        "latency_lbl": "Latency",
        "top_rerank_lbl": "Top rerank",
        "useful_links": "Useful links:",
        "act_copy": "Copy",
        "act_copied": "Copied ✓",
        "act_share": "Share",
        "act_share_email": "Send by email",
        "act_share_copy": "Copy text",
        "act_share_subject": "RAG Assistant Answer — Université Paris 8",
        "act_download": "Download",
        "act_dl_filename": "answer_paris8",
        "act_like_title": "Helpful answer",
        "act_dislike_title": "Needs improvement",
        "sources_lbl": "Retrieved sources",
        "visuals_lbl": "PDF previews",
        "fullscreen_btn": "Fullscreen",
        "viewer_title": "Student Guide Preview",
        "viewer_prev": "◀ Previous",
        "viewer_next": "Next ▶",
        "viewer_close": "Close",
        "viewer_zoom_out": "Zoom −",
        "viewer_zoom_in": "Zoom +",
        "followups_lbl": "**Suggested follow-up questions:**",
        "chat_placeholder": "Ask a question about the Paris 8 Student Guide...",
        "spinner_txt": "Querying DeepFlow and generating answer...",
        "page_lbl": "Page",
    },
}

if "splash_done" not in st.session_state:
    st.session_state.splash_done = False
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None
if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "light"
if "lang" not in st.session_state:
    st.session_state.lang = "fr"
if "animated_msg_indices" not in st.session_state:
    st.session_state.animated_msg_indices = set()
if "pdf_viewer_open" not in st.session_state:
    st.session_state.pdf_viewer_open = False
if "pdf_viewer_visuals" not in st.session_state:
    st.session_state.pdf_viewer_visuals = []
if "pdf_viewer_idx" not in st.session_state:
    st.session_state.pdf_viewer_idx = 0
if "pdf_viewer_zoom" not in st.session_state:
    st.session_state.pdf_viewer_zoom = 100

t = I18N[st.session_state.lang]
is_dark = st.session_state.theme_mode == "dark"
lang_fade_once = bool(st.session_state.pop("_lang_fade_once", False))

# Palette dynamique Clair (Blanc & Rouge) / Sombre (Noir complet & peu de Rouge)
if is_dark:
    bg_app = "#000000"
    bg_sidebar = "#050505"
    bg_card = "#0a0a0a"
    bg_pill = "#121212"
    bg_sig_box = "#0a0a0a"
    text_main = "#f5f5f5"
    text_muted = "#a3a3a3"
    red_accent = "#dc2626"
    border_soft = "#262626"
    sig_black_color = "#f5f5f5"
    shadow_rgba = "rgba(0, 0, 0, 0.8)"
else:
    bg_app = "#ffffff"
    bg_sidebar = "#fef2f2"
    bg_card = "#ffffff"
    bg_pill = "#fef2f2"
    bg_sig_box = "#fef2f2"
    text_main = "#111827"
    text_muted = "#374151"
    red_accent = "#b91c1c"
    border_soft = "#fecaca"
    sig_black_color = "#111827"
    shadow_rgba = "rgba(185, 28, 28, 0.10)"

select_bg = "#262626" if is_dark else bg_card
select_border = "#404040" if is_dark else border_soft

st.markdown(
    f"""
    <style>
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
        background-color: {bg_app} !important;
        color: {text_main} !important;
    }}
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div {{
        background-color: {bg_sidebar} !important;
        color: {text_main} !important;
        border-right: 1px solid {border_soft};
    }}
    [data-testid="stSidebar"] * {{
        color: {text_main};
    }}
    [data-testid="stSidebar"] [data-testid="stSidebarHeader"] {{
        padding: 0.5rem 0.75rem 0 0.75rem !important;
        min-height: auto !important;
    }}
    [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
        padding-top: 0.5rem !important;
        padding-bottom: 1rem !important;
    }}
    [data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
        overflow-y: auto !important;
    }}
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
        gap: 0px !important;
        overflow: visible !important;
    }}
    [data-testid="stSidebar"] [data-testid="stExpanderDetails"] [data-testid="stVerticalBlock"] {{
        gap: 0.65rem !important;
    }}
    [data-testid="stSidebar"] [data-testid="stElementContainer"],
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{
        overflow: visible !important;
    }}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] > p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] > div {{
        margin-top: 0 !important;
        margin-bottom: 0 !important;
    }}
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(iframe) {{
        margin: 0 !important;
        padding: 0 !important;
        height: 0 !important;
        min-height: 0 !important;
        overflow: hidden !important;
    }}
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sidebar-hero-card) {{
        margin-bottom: 28px !important;
    }}
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sidebar-section-title) {{
        margin-bottom: 12px !important;
    }}
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sidebar-section-title--cfg) {{
        margin-bottom: 16px !important;
    }}
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stSegmentedControl"]),
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stButtonGroup"]) {{
        margin-bottom: 28px !important;
    }}
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.wf-header-row) {{
        margin-bottom: 12px !important;
    }}
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stSelectbox"]) {{
        margin-bottom: 16px !important;
    }}
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stExpander"]) {{
        margin-bottom: 12px !important;
    }}
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(hr) {{
        margin-bottom: 12px !important;
    }}
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.stDownloadButton),
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.stButton) {{
        margin-bottom: 12px !important;
    }}
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:last-child {{
        margin-bottom: 0 !important;
    }}
    .sidebar-hero-card {{
        display: flex;
        align-items: center;
        gap: 0.55rem;
        background: {bg_card};
        border: 2px solid {red_accent};
        border-radius: 10px;
        padding: 0.5rem 0.65rem;
        margin: 0;
        box-shadow: 0 3px 10px {shadow_rgba};
    }}
    .sidebar-hero-logo {{
        width: 32px;
        height: 32px;
        flex-shrink: 0;
        border-radius: 8px;
    }}
    .sidebar-hero-body {{
        min-width: 0;
        flex: 1;
    }}
    .sidebar-hero-sub {{
        font-size: 0.61rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: {red_accent} !important;
        font-weight: 700;
        line-height: 1.25;
        overflow-wrap: break-word;
    }}
    .sidebar-hero-title {{
        font-size: 0.84rem;
        font-weight: 800;
        color: {text_main} !important;
        line-height: 1.25;
        margin: 0.1rem 0 0 0;
        overflow-wrap: break-word;
    }}
    .sidebar-section-title {{
        font-size: 0.9rem;
        font-weight: 700;
        line-height: 1.3;
        color: {text_main};
        border-left: 3px solid {red_accent};
        border-bottom: 1px solid {"#4c1d24" if is_dark else "#fbcfe8"};
        padding: 0.05rem 0 0.3rem 0.48rem;
        margin: 0;
    }}
    [data-testid="stSidebar"] hr {{
        margin: 0 !important;
    }}
    [data-testid="stSidebar"] .stButton > button,
    [data-testid="stSidebar"] .stDownloadButton > button {{
        padding: 0.3rem 0.65rem !important;
        min-height: 2.0rem !important;
        font-size: 0.85rem !important;
    }}
    [data-testid="stHeader"],
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    .stChatFloatingInputContainer {{
        background-color: {bg_app} !important;
    }}
    [data-testid="stMainMenu"],
    [data-testid="stStatusWidget"],
    [data-testid="stAppDeployButton"],
    [data-testid="stToolbarActions"],
    #MainMenu {{
        display: none !important;
        visibility: hidden !important;
    }}
    [data-testid="stExpandSidebarButton"],
    [data-testid="stSidebarCollapseButton"] {{
        display: flex !important;
        visibility: visible !important;
    }}
    [data-testid="stChatInput"],
    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] div,
    [data-testid="stChatInput"] textarea {{
        background-color: {bg_card} !important;
        color: {text_main} !important;
        border-color: {border_soft} !important;
    }}
    [data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"],
    [data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"]:disabled,
    [data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"][aria-disabled="true"] {{
        background-color: transparent !important;
        border: none !important;
        border-radius: 0 !important;
        box-shadow: none !important;
        color: {text_main} !important;
    }}
    [data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"]:disabled svg,
    [data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"][aria-disabled="true"] svg {{
        fill: {text_main} !important;
        color: {text_main} !important;
    }}
    [data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"]:not(:disabled):not([aria-disabled="true"]) {{
        background-color: #991b1b !important;
        border: 1px solid #991b1b !important;
        border-radius: 50% !important;
        color: #ffffff !important;
    }}
    [data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"]:not(:disabled):not([aria-disabled="true"]):hover {{
        background-color: #7f1d1d !important;
        border-color: #7f1d1d !important;
    }}
    [data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"]:not(:disabled):not([aria-disabled="true"]) svg {{
        fill: #ffffff !important;
        color: #ffffff !important;
    }}
    [data-testid="stChatInput"] textarea::placeholder {{
        color: {text_muted} !important;
        opacity: 1 !important;
    }}
    [data-testid="stChatMessage"] {{
        background-color: {bg_card} !important;
        border: 1px solid {border_soft};
        border-radius: 10px;
    }}
    .stMarkdown, .stMarkdown p, .stCaption, label {{
        color: {text_main} !important;
    }}
    .stButton > button, .stDownloadButton > button {{
        background-color: {bg_card} !important;
        color: {text_main} !important;
        border: 1px solid {border_soft} !important;
    }}
    .stButton > button:hover, .stDownloadButton > button:hover {{
        border-color: {red_accent} !important;
        color: {red_accent} !important;
    }}
    [data-testid="stSidebar"] [data-testid="stSelectbox"] *,
    [data-testid="stSelectbox"] [data-baseweb="select"] *,
    div[data-baseweb="popover"] *,
    ul[role="listbox"] * {{
        background-color: {select_bg} !important;
        color: {text_main} !important;
        border-color: {select_border} !important;
    }}
    [data-testid="stSidebar"] [data-testid="stSelectbox"] label,
    [data-testid="stSidebar"] [data-testid="stSelectbox"] label *,
    [data-testid="stSidebar"] [data-testid="stSelectbox"] svg {{
        background-color: transparent !important;
        color: {text_main} !important;
        fill: {text_main} !important;
    }}
    [data-testid="stExpander"] {{
        background-color: {bg_card} !important;
        color: {text_main} !important;
        border-color: {border_soft} !important;
    }}
    [data-testid="stChatMessage"] [data-testid="stElementContainer"]:has(iframe) {{
        margin-top: 16px !important;
        margin-bottom: 16px !important;
        width: calc(100% - 0.75rem) !important;
    }}
    [data-testid="stChatMessage"] [data-testid="stExpander"] {{
        background-color: {"#1F0D0F" if is_dark else "#FFF3F3"} !important;
        border: 1px solid {"#4C1D24" if is_dark else "#FFCDD2"} !important;
        border-radius: 10px !important;
        width: calc(100% - 0.75rem) !important;
        margin-right: 0.75rem !important;
        box-sizing: border-box !important;
        overflow: hidden;
    }}
    [data-testid="stChatMessage"] [data-testid="stExpander"] details,
    [data-testid="stChatMessage"] [data-testid="stExpander"] [data-testid="stExpanderDetails"] {{
        background-color: {"#1F0D0F" if is_dark else "#FFF3F3"} !important;
        color: {text_main} !important;
        border-color: {"#4C1D24" if is_dark else "#FFCDD2"} !important;
    }}
    [data-testid="stChatMessage"] [data-testid="stExpander"] summary,
    [data-testid="stChatMessage"] [data-testid="stExpander"] details[open] > summary {{
        background-color: {"#1F0D0F" if is_dark else "#FFF3F3"} !important;
        color: {text_main} !important;
        transition: background-color 0.15s ease;
    }}
    [data-testid="stChatMessage"] [data-testid="stExpander"] summary:hover,
    [data-testid="stChatMessage"] [data-testid="stExpander"] details[open] > summary:hover {{
        background-color: {"#2D1215" if is_dark else "#FFE4E6"} !important;
    }}
    [data-testid="stChatMessage"] [data-testid="stExpander"] summary *,
    [data-testid="stChatMessage"] [data-testid="stExpander"] summary svg {{
        color: {text_main} !important;
        fill: {text_main} !important;
    }}
    [data-testid="stSidebar"] [data-testid="stButtonGroup"] *,
    [data-testid="stSidebar"] [data-baseweb="button-group"] *,
    [data-testid="stSidebar"] [data-testid="stSegmentedControl"] * {{
        background-color: {select_bg} !important;
        color: {text_main} !important;
        border-color: {select_border} !important;
    }}
    [data-testid="stSidebar"] [data-testid="stButtonGroup"] label,
    [data-testid="stSidebar"] [data-testid="stButtonGroup"] label *,
    [data-testid="stSidebar"] [data-testid="stSegmentedControl"] label,
    [data-testid="stSidebar"] [data-testid="stSegmentedControl"] label * {{
        background-color: transparent !important;
        color: {text_main} !important;
    }}
    [data-testid="stSidebar"] [data-testid="stButtonGroup"] button[aria-checked="true"],
    [data-testid="stSidebar"] [data-testid="stButtonGroup"] button[aria-pressed="true"],
    [data-testid="stSidebar"] [data-baseweb="button-group"] button[aria-checked="true"],
    [data-testid="stSidebar"] [data-baseweb="button-group"] button[aria-pressed="true"],
    [data-testid="stSidebar"] [data-testid="stSegmentedControl"] button[aria-checked="true"],
    [data-testid="stSidebar"] [data-testid="stSegmentedControl"] button[aria-pressed="true"],
    [data-testid="stBaseButton-segmented_controlActive"] {{
        background-color: {"#404040" if is_dark else red_accent} !important;
        color: #ffffff !important;
        border: 1px solid {red_accent} !important;
    }}
    [data-testid="stSidebar"] [data-testid="stButtonGroup"] button[aria-checked="true"] *,
    [data-testid="stSidebar"] [data-testid="stButtonGroup"] button[aria-pressed="true"] *,
    [data-testid="stSidebar"] [data-baseweb="button-group"] button[aria-checked="true"] *,
    [data-testid="stSidebar"] [data-baseweb="button-group"] button[aria-pressed="true"] *,
    [data-testid="stBaseButton-segmented_controlActive"] * {{
        background-color: transparent !important;
        color: #ffffff !important;
    }}
    .splash-card {{
        max-width: 680px;
        margin: 2.5rem auto 1.25rem auto;
        background: {bg_card};
        border: 2px solid {red_accent};
        border-top: 8px solid {red_accent};
        border-radius: 16px;
        padding: 2.4rem 2rem 2rem 2rem;
        text-align: center;
        box-shadow: 0 12px 30px {shadow_rgba};
    }}
    .splash-title {{
        font-size: 1.55rem;
        font-weight: 800;
        color: {red_accent};
        margin: 1.1rem 0 0.45rem 0;
    }}
    .splash-text {{
        font-size: 1.08rem;
        font-weight: 600;
        color: {text_main};
        margin: 0 0 1.2rem 0;
    }}
    .signature-line {{
        font-size: 0.98rem;
        margin-top: 0.8rem;
    }}
    .sig-black {{
        color: {sig_black_color};
        font-weight: 600;
    }}
    .sig-red {{
        color: {red_accent};
        font-weight: 800;
    }}
    .examples-inline-label {{
        font-size: 0.92rem;
        font-weight: 700;
        color: {text_main};
        white-space: nowrap;
        margin: 0;
        padding: 0;
        line-height: 1.4;
    }}
    [data-testid="stHorizontalBlock"]:has(.examples-inline-label) {{
        display: flex !important;
        flex-wrap: wrap !important;
        align-items: center !important;
        gap: 12px !important;
        width: 100% !important;
        margin-bottom: 0.5rem !important;
    }}
    [data-testid="stHorizontalBlock"]:has(.examples-inline-label) > [data-testid="stColumn"] {{
        display: flex !important;
        align-items: center !important;
    }}
    [data-testid="stHorizontalBlock"]:has(.examples-inline-label) > [data-testid="stColumn"] [data-testid="stVerticalBlock"],
    [data-testid="stHorizontalBlock"]:has(.examples-inline-label) > [data-testid="stColumn"] [data-testid="stElementContainer"],
    [data-testid="stHorizontalBlock"]:has(.examples-inline-label) > [data-testid="stColumn"] [data-testid="stMarkdownContainer"],
    [data-testid="stHorizontalBlock"]:has(.examples-inline-label) > [data-testid="stColumn"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stHorizontalBlock"]:has(.examples-inline-label) > [data-testid="stColumn"] [data-testid="stButton"] {{
        display: flex !important;
        align-items: center !important;
        margin: 0 !important;
        padding: 0 !important;
        min-height: 0 !important;
    }}
    [data-testid="stHorizontalBlock"]:has(.examples-inline-label) > [data-testid="stColumn"]:first-child {{
        flex: 0 0 auto !important;
        width: auto !important;
        min-width: fit-content !important;
    }}
    [data-testid="stHorizontalBlock"]:has(.examples-inline-label) > [data-testid="stColumn"]:not(:first-child) {{
        flex: 1 1 auto !important;
        width: auto !important;
        min-width: fit-content !important;
    }}
    [data-testid="stHorizontalBlock"]:has(.examples-inline-label) .stButton > button {{
        white-space: nowrap !important;
        width: 100% !important;
        padding-left: 0.85rem !important;
        padding-right: 0.85rem !important;
    }}
    .hero-banner {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.2rem;
        background: {bg_card};
        color: {text_main};
        padding: 1.1rem 1.4rem;
        border-radius: 10px;
        border: 2px solid {red_accent};
        box-sizing: border-box;
        max-width: 100%;
        margin-bottom: 1rem;
        box-shadow: 0 4px 14px {shadow_rgba};
    }}
    .hero-left {{
        display: flex;
        align-items: center;
        gap: 1.1rem;
    }}
    .hero-subtitle {{
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: {red_accent};
        font-weight: 700;
    }}
    .hero-title {{
        font-size: 1.5rem;
        font-weight: 800;
        color: {text_main};
        margin: 0.15rem 0 0.25rem 0;
    }}
    .hero-desc {{
        font-size: 0.96rem;
        color: {text_muted};
        margin: 0;
        font-weight: 500;
    }}
    .hero-sig {{
        text-align: right;
        white-space: nowrap;
        font-size: 0.92rem;
        padding: 0.45rem 0.8rem;
        background: {bg_sig_box};
        border: 1px solid {border_soft};
        border-radius: 8px;
    }}
    .meta-pills {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin: 0.4rem 0 0.8rem 0;
    }}
    .pill {{
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: {bg_pill};
        color: {red_accent};
        border: 1px solid {border_soft};
    }}
    .pill-warn {{
        background: #431407 if {str(is_dark).lower()} else #fff7ed;
        color: #fb923c;
        border-color: #9a3412;
    }}
    .pill-ok {{
        background: {bg_pill};
        color: {red_accent};
        border-color: {red_accent};
    }}
    .footer-sig {{
        text-align: center;
        margin-top: 1.5rem;
        padding: 0.7rem;
        border-top: 1.5px solid {border_soft};
        font-size: 0.92rem;
    }}
    [data-testid="stSidebar"] [data-testid="stSelectbox"] {{
        margin: 0 !important;
    }}
    [data-testid="stSidebar"] [data-testid="stExpander"] {{
        margin: 0 !important;
    }}
    .wf-header-row {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        margin: 0;
        padding: 0;
        position: relative;
    }}
    .wf-label-txt {{
        display: inline-flex;
        align-items: center;
        font-size: 0.88rem;
        font-weight: 600;
        line-height: 1.4;
        color: {text_main};
    }}
    .wf-help-wrap {{
        position: relative;
        display: inline-flex;
        align-items: center;
        flex-shrink: 0;
    }}
    .wf-help-circle {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 20px;
        height: 20px;
        line-height: 1;
        border-radius: 50%;
        border: 1.5px solid {red_accent};
        background: {bg_card};
        color: {red_accent} !important;
        font-size: 0.76rem;
        font-weight: 800;
        cursor: help;
        transition: all 0.15s ease;
    }}
    .wf-help-wrap:hover .wf-help-circle,
    .wf-help-circle.is-active {{
        background: {red_accent};
        color: #ffffff !important;
    }}
    .wf-tooltip-card {{
        display: none;
    }}
    .useful-links-row {{
        margin: 0.4rem 0 0.65rem 0;
        font-size: 0.85rem;
        line-height: 1.5;
        color: {"#f87171" if is_dark else "#b91c1c"};
    }}
    .useful-links-label {{
        font-weight: 700;
        color: {"#f87171" if is_dark else "#b91c1c"};
        margin-right: 0.35rem;
    }}
    .useful-links-row a {{
        color: {"#f87171" if is_dark else "#b91c1c"} !important;
        text-decoration: underline !important;
        font-weight: 600;
    }}
    .useful-links-row a:hover {{
        color: {"#dc2626" if is_dark else "#7f1d1d"} !important;
    }}
    .viewer-indicator {{
        text-align: center;
        font-weight: 700;
        font-size: 0.92rem;
        color: {text_main};
        padding-top: 0.35rem;
    }}
    .viewer-caption {{
        text-align: center;
        font-size: 0.84rem;
        color: {text_muted};
        margin-bottom: 0.4rem;
    }}
    .viewer-scroll-box {{
        max-height: 70vh;
        overflow: auto;
        border: 1px solid {border_soft};
        border-radius: 10px;
        background: {bg_card};
        padding: 0.65rem;
        text-align: center;
    }}
    [data-testid="stDialog"] [role="dialog"] {{
        background-color: {bg_card} !important;
        color: {text_main} !important;
    }}
    .msg-timestamp {{
        font-size: 0.75rem;
        color: {text_muted};
        margin-top: 0.15rem;
        margin-bottom: 0.25rem;
    }}
    .loading-card {{
        background: {"#160b0b" if is_dark else "#fff5f5"};
        border: 1px solid {"#3f1d1d" if is_dark else border_soft};
        border-left: 6px solid {red_accent};
        border-radius: 12px;
        overflow: hidden;
        margin: 0.25rem 0 0.5rem 0;
        box-shadow: 0 3px 12px {shadow_rgba};
    }}
    .loading-card-body {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.85rem;
        padding: 0.85rem 1.05rem;
    }}
    .loading-card-left {{
        display: flex;
        align-items: center;
        gap: 0.8rem;
        min-width: 0;
        flex: 1;
    }}
    .loading-logo-8 {{
        width: 34px;
        height: 34px;
        flex-shrink: 0;
        border-radius: 8px;
        animation: pulse-logo-8 1.8s infinite ease-in-out;
    }}
    .loading-logo-8-fallback {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 34px;
        height: 34px;
        flex-shrink: 0;
        border-radius: 8px;
        background: {red_accent};
        color: #ffffff;
        font-weight: 900;
        font-size: 1.15rem;
        animation: pulse-logo-8 1.8s infinite ease-in-out;
    }}
    @keyframes pulse-logo-8 {{
        0%, 100% {{ transform: scale(1); opacity: 0.9; }}
        50% {{ transform: scale(1.07); opacity: 1; }}
    }}
    .loading-text-wrap {{
        display: flex;
        align-items: baseline;
        flex-wrap: wrap;
        font-size: 0.94rem;
        font-weight: 600;
        color: {text_main};
        line-height: 1.35;
    }}
    .loading-step-a {{
        animation: fadeStepA 0.4s ease;
    }}
    .loading-step-b {{
        animation: fadeStepB 0.4s ease;
    }}
    @keyframes fadeStepA {{
        from {{ opacity: 0.25; transform: translateY(2px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    @keyframes fadeStepB {{
        from {{ opacity: 0.25; transform: translateY(2px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    .loading-dots {{
        display: inline-flex;
        margin-left: 2px;
    }}
    .loading-dots span {{
        animation: dotBlink 1.4s infinite ease-in-out both;
        font-weight: 700;
    }}
    .loading-dots span:nth-child(2) {{ animation-delay: 0.2s; }}
    .loading-dots span:nth-child(3) {{ animation-delay: 0.4s; }}
    @keyframes dotBlink {{
        0%, 80%, 100% {{ opacity: 0.2; }}
        40% {{ opacity: 1; }}
    }}
    .loading-chrono {{
        font-size: 0.82rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
        color: {text_muted};
        white-space: nowrap;
        flex-shrink: 0;
    }}
    .loading-progress-track {{
        width: 100%;
        height: 3px;
        background: {"#2a1212" if is_dark else "#fee2e2"};
        overflow: hidden;
        position: relative;
    }}
    .loading-progress-bar {{
        width: 38%;
        height: 100%;
        background: {red_accent};
        border-radius: 999px;
        position: absolute;
        left: -38%;
        animation: loadingSlide 1.5s infinite ease-in-out;
    }}
    @keyframes loadingSlide {{
        0% {{ left: -38%; }}
        100% {{ left: 100%; }}
    }}
    @media (max-width: 640px) {{
        .loading-card-body {{
            padding: 0.7rem 0.85rem;
            gap: 0.6rem;
        }}
        .loading-logo-8, .loading-logo-8-fallback {{
            width: 28px;
            height: 28px;
        }}
        .loading-text-wrap {{
            font-size: 0.86rem;
        }}
        .loading-chrono {{
            font-size: 0.76rem;
        }}
    }}
    .pill-chrono {{
        margin-left: auto;
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.2rem 0.7rem 0.2rem 0.35rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        background: {bg_pill};
        color: {red_accent};
        border: 1.5px solid {red_accent};
    }}
    .pill-chrono-dot {{
        display: inline-block;
        width: 12px;
        height: 12px;
        border-radius: 50%;
        background: {red_accent};
    }}
    .rag-answer-wrap {{
        margin-top: 0.25rem;
        margin-bottom: 0.4rem;
    }}
    .rag-title-row {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.45rem;
        margin: 0.25rem 0 0.6rem 0;
    }}
    .rag-title-text {{
        color: {"#f87171" if is_dark else "#b91c1c"};
        font-style: italic;
        font-weight: 700;
        font-size: 1.02rem;
        line-height: 1.4;
    }}
    .rag-page-badge {{
        display: inline-flex;
        align-items: center;
        padding: 0.14rem 0.58rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        line-height: 1.3;
        white-space: nowrap;
        color: {"#fca5a5" if is_dark else "#b91c1c"};
        background: {"#3b1219" if is_dark else "#fff1f2"};
        border: 1px solid {"#f87171" if is_dark else "#dc2626"};
        transition: transform 160ms ease, box-shadow 160ms ease, background-color 380ms ease, color 380ms ease, border-color 380ms ease;
    }}
    .rag-page-badge:hover, .rag-source-badge:hover {{
        transform: scale(1.06);
        box-shadow: 0 2px 6px rgba(185, 28, 28, 0.18);
    }}
    .rag-lead-answer {{
        color: {"#f87171" if is_dark else "#b91c1c"};
        font-style: italic;
        margin: 0 0 0.35rem 0;
        line-height: 1.58;
    }}
    .rag-lead-answer a {{
        color: {"#fca5a5" if is_dark else "#991b1b"};
        text-decoration: underline;
    }}
    .rag-source-badge {{
        display: inline-block;
        padding: 0.14rem 0.62rem;
        margin: 0 0 1px 8px;
        vertical-align: middle;
        border-radius: 999px;
        font-size: 0.78rem;
        font-style: italic;
        font-weight: 600;
        line-height: 1.3;
        white-space: nowrap;
        color: {"#fca5a5" if is_dark else "#b91c1c"};
        background: {"#3b1219" if is_dark else "#ffe4e6"};
        border: 1px solid {"#f87171" if is_dark else "#dc2626"};
        transition: transform 160ms ease, box-shadow 160ms ease, background-color 380ms ease, color 380ms ease, border-color 380ms ease;
    }}
    .rag-section-heading {{
        color: {text_main};
        font-weight: 700;
        margin: 0.75rem 0 0.4rem 0;
    }}
    .rag-bullet-list {{
        margin: 0.2rem 0 0 0;
        padding-left: 1.25rem;
    }}
    .rag-bullet-item {{
        color: {text_main};
        margin-bottom: 0.55rem;
        line-height: 1.55;
    }}
    .rag-plain-para {{
        color: {text_main};
        margin: 0 0 0.4rem 0;
        line-height: 1.55;
    }}
    /* Animations légères globales */
    html, body {{
        background-color: {bg_app};
    }}
    .stApp,
    [data-testid="stSidebar"],
    [data-testid="stHeader"],
    [data-testid="stBottom"],
    [data-testid="stChatMessage"],
    [data-testid="stExpander"],
    .pill,
    .pill-chrono,
    .sidebar-hero-card {{
        transition: background-color 380ms ease, color 380ms ease, border-color 380ms ease;
    }}
    .stButton > button,
    .stDownloadButton > button {{
        transition: transform 160ms ease, box-shadow 160ms ease, background-color 180ms ease, color 180ms ease, border-color 180ms ease !important;
    }}
    .stButton > button:hover:not(:disabled),
    .stDownloadButton > button:hover:not(:disabled) {{
        transform: translateY(-1px);
    }}
    .stButton > button:active:not(:disabled),
    .stDownloadButton > button:active:not(:disabled) {{
        transform: translateY(1px) scale(0.985);
    }}
    [data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"] {{
        transition: background-color 220ms ease, color 220ms ease, transform 160ms ease !important;
    }}
    [data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"]:not(:disabled):not([aria-disabled="true"]):hover {{
        transform: scale(1.05);
    }}
    [data-testid="stChatMessage"] [data-testid="stExpander"] summary svg {{
        transition: transform 220ms ease !important;
    }}
    [data-testid="stChatMessage"] [data-testid="stExpander"] details[open] > summary svg {{
        transform: rotate(180deg);
    }}
    [data-testid="stChatMessage"] [data-testid="stExpander"] details[open] > [data-testid="stExpanderDetails"] {{
        animation: expanderOpen 220ms ease-out;
    }}
    @keyframes expanderOpen {{
        from {{ opacity: 0; transform: translateY(-4px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    @keyframes msgEnterUp {{
        from {{ opacity: 0; transform: translateY(8px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    .msg-enter-anim {{
        animation: msgEnterUp 280ms cubic-bezier(0.22, 1, 0.36, 1);
    }}
    @keyframes langTextFade {{
        0% {{ opacity: 0.15; }}
        100% {{ opacity: 1; }}
    }}
    {"" if not lang_fade_once else '.stApp .block-container, [data-testid="stSidebar"] { animation: langTextFade 300ms ease-out; }'}
    @media (prefers-reduced-motion: reduce) {{
        *, *::before, *::after {{
            animation-duration: 0.01ms !important;
            animation-iteration-count: 1 !important;
            transition-duration: 0.01ms !important;
            transform: none !important;
        }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Écran de chargement (Splash screen blanc & rouge Paris 8)
# ------------------------------------------------------------------
if not st.session_state.splash_done:
    st.markdown(
        f"""
        <div class="splash-card">
            {LOGO_IMG_TAG}
            <div class="splash-title">{t["splash_title"]}</div>
            <p class="splash-text">{t["splash_text"]}</p>
            <div class="signature-line">
                <span class="sig-black">{t["sig_prefix"]}</span>
                <span class="sig-red">ANTON NELCON Steve</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _, col_c, _ = st.columns([1, 2, 1])
    with col_c:
        bar = st.progress(0, text=t["splash_loading"])
        for pct in range(0, 101, 20):
            time.sleep(0.18)
            bar.progress(pct, text=t["splash_loading"])
    st.session_state.splash_done = True
    st.rerun()

# ------------------------------------------------------------------
# Barre latérale : Apparence, Langue, Paramètres DeepFlow & PDF
# ------------------------------------------------------------------
with st.sidebar:
    sidebar_logo_html = (
        f'<img src="data:image/svg+xml;base64,{AVATAR_8_B64}" alt="8" class="sidebar-hero-logo">'
        if AVATAR_8_B64
        else ""
    )
    st.markdown(
        f"""
        <div class="sidebar-hero-card">
            {sidebar_logo_html}
            <div class="sidebar-hero-body">
                <div class="sidebar-hero-sub">{t["hero_sub"]}</div>
                <div class="sidebar-hero-title">{t["hero_title"]}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="sidebar-section-title sidebar-section-title--first">{t["sidebar_appearance"]}</div>', unsafe_allow_html=True)
    theme_choice = st.segmented_control(
        t["theme_label"],
        options=["light", "dark"],
        default=st.session_state.theme_mode,
        format_func=lambda m: t["theme_light"] if m == "light" else t["theme_dark"],
        width="stretch",
        label_visibility="collapsed",
    ) or st.session_state.theme_mode

    st.markdown(f'<div class="sidebar-section-title">{t["sidebar_language"]}</div>', unsafe_allow_html=True)
    lang_choice = st.segmented_control(
        t["lang_label"],
        options=["fr", "en"],
        default=st.session_state.lang,
        format_func=lambda l: "Français" if l == "fr" else "English",
        width="stretch",
        label_visibility="collapsed",
    ) or st.session_state.lang

    if theme_choice != st.session_state.theme_mode or lang_choice != st.session_state.lang:
        if lang_choice != st.session_state.lang:
            st.session_state._lang_fade_once = True
        st.session_state.theme_mode = theme_choice
        st.session_state.lang = lang_choice
        st.rerun()

    st.markdown(f'<div class="sidebar-section-title sidebar-section-title--cfg">{t["sidebar_cfg"]}</div>', unsafe_allow_html=True)

    tooltip_items_html = "".join(
        f'<div class="wf-tooltip-item"><strong>{name}</strong><br>{desc}</div>'
        for name, desc in t["wf_tooltip_items"]
    )
    st.markdown(
        f"""
        <div class="wf-header-row">
            <span class="wf-label-txt">{t["workflow_label"]}</span>
            <div class="wf-help-wrap">
                <span class="wf-help-circle" id="wf-help-btn" role="button" tabindex="0" aria-label="{t['wf_tooltip_title']}">?</span>
                <div class="wf-tooltip-card" id="wf-tooltip-source">
                    <div style="font-weight:800;color:{red_accent};margin-bottom:6px;font-size:0.86rem;">{t["wf_tooltip_title"]}</div>
                    <div style="margin-bottom:4px;">{t["wf_tooltip_intro"]}</div>
                    {tooltip_items_html}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    components.html(
        f"""
        <script>
        /* lang:{st.session_state.lang} */
        (function() {{
            const doc = window.parent.document;
            const win = window.parent;
            const btn = doc.getElementById("wf-help-btn");
            const src = doc.getElementById("wf-tooltip-source");
            if (!btn || !src) return;

            let tip = doc.getElementById("deepflow-wf-tooltip");
            if (!tip) {{
                tip = doc.createElement("div");
                tip.id = "deepflow-wf-tooltip";
                doc.body.appendChild(tip);
            }}
            tip.style.cssText = [
                "display:none",
                "position:fixed",
                "width:min(380px, calc(100vw - 24px))",
                "max-height:calc(100vh - 24px)",
                "overflow-y:auto",
                "box-sizing:border-box",
                "z-index:999999",
                "background:{"#141414" if is_dark else "#ffffff"}",
                "color:{text_main}",
                "border:1.5px solid {red_accent}",
                "border-top:4px solid {red_accent}",
                "border-radius:10px",
                "padding:12px 14px",
                "box-shadow:0 12px 32px {"rgba(0,0,0,0.85)" if is_dark else "rgba(17,24,39,0.22)"}",
                "font-family:inherit",
                "font-size:0.82rem",
                "line-height:1.45",
                "white-space:normal",
                "word-wrap:break-word"
            ].join(";");
            function syncTipContent() {{
                const currentSrc = doc.getElementById("wf-tooltip-source");
                if (currentSrc) {{
                    tip.innerHTML = currentSrc.innerHTML;
                    tip.querySelectorAll(".wf-tooltip-item").forEach(function(el) {{
                        el.style.marginTop = "7px";
                        el.style.paddingTop = "7px";
                        el.style.borderTop = "1px dashed {border_soft}";
                    }});
                }}
            }}
            syncTipContent();

            let closeTimer = null;
            const reducedMotion = win.matchMedia && win.matchMedia("(prefers-reduced-motion: reduce)").matches;
            function positionTip() {{
                syncTipContent();
                const rect = btn.getBoundingClientRect();
                tip.style.display = "block";
                const tipW = tip.offsetWidth || 380;
                const tipH = tip.offsetHeight || 240;
                let left = rect.right + 12;
                if (left + tipW > win.innerWidth - 12) {{
                    left = Math.max(12, win.innerWidth - tipW - 12);
                }}
                let top = rect.top - 8;
                if (top + tipH > win.innerHeight - 12) {{
                    top = Math.max(12, win.innerHeight - tipH - 12);
                }}
                if (top < 12) top = 12;
                tip.style.left = left + "px";
                tip.style.top = top + "px";
                if (!reducedMotion) {{
                    tip.style.transition = "none";
                    tip.style.opacity = "0";
                    tip.style.transform = "translateX(-8px)";
                    win.requestAnimationFrame(function() {{
                        tip.style.transition = "opacity 200ms ease, transform 200ms ease";
                        tip.style.opacity = "1";
                        tip.style.transform = "translateX(0)";
                    }});
                }} else {{
                    tip.style.opacity = "1";
                    tip.style.transform = "none";
                }}
                btn.classList.add("is-active");
            }}
            function hideTip() {{
                tip.style.display = "none";
                btn.classList.remove("is-active");
            }}
            function scheduleHide() {{
                clearTimeout(closeTimer);
                closeTimer = setTimeout(hideTip, 180);
            }}
            function cancelHide() {{
                clearTimeout(closeTimer);
            }}

            btn.onmouseenter = function() {{ cancelHide(); positionTip(); }};
            btn.onmouseleave = scheduleHide;
            tip.onmouseenter = cancelHide;
            tip.onmouseleave = scheduleHide;
            btn.onclick = function(e) {{
                e.stopPropagation();
                cancelHide();
                if (tip.style.display === "block") {{
                    hideTip();
                }} else {{
                    positionTip();
                }}
            }};

            if (!win.__deepflowTipBound) {{
                win.__deepflowTipBound = true;
                doc.addEventListener("click", function(e) {{
                    const t = doc.getElementById("deepflow-wf-tooltip");
                    const b = doc.getElementById("wf-help-btn");
                    if (!t || t.style.display !== "block") return;
                    if (!t.contains(e.target) && b && !b.contains(e.target)) {{
                        t.style.display = "none";
                        b.classList.remove("is-active");
                    }}
                }});
            }}
        }})();
        </script>
        """,
        height=0,
    )

    endpoint_names = list(DEEPFLOW_ENDPOINTS.keys())
    selected_endpoint = st.selectbox(
        t["workflow_label"],
        options=endpoint_names,
        index=0,
        label_visibility="collapsed",
    )

    with st.expander(t["other_params"], expanded=False):
        top_k = st.slider(t["top_k_label"], min_value=1, max_value=10, value=5)
        abstention_threshold = st.slider(
            t["abst_label"],
            min_value=0.0,
            max_value=0.50,
            value=0.0,
            step=0.02,
            help=t["abst_help"],
        )
        include_visuals = st.checkbox(t["visuals_label"], value=True)
        allow_fallback = st.checkbox(
            t["fallback_label"],
            value=True,
            help=t["fallback_help"],
        )

    llm_url = ""
    llm_model = "mistral"
    llm_key = ""

    st.divider()
    if DEFAULT_PDF_PATH.exists():
        st.download_button(
            label=t["download_pdf"],
            data=DEFAULT_PDF_PATH.read_bytes(),
            file_name=DEFAULT_PDF_PATH.name,
            mime="application/pdf",
            use_container_width=True,
        )
    else:
        st.warning(t["pdf_missing"])

    if st.button(t["replay_splash"], use_container_width=True):
        st.session_state.splash_done = False
        st.rerun()

    if st.button(t["clear_chat"], use_container_width=True):
        st.session_state.messages = []
        st.session_state.animated_msg_indices = set()
        st.session_state.pending_question = None
        st.rerun()

# ------------------------------------------------------------------
# En-tête principal (Logo Paris 8 + Titre + Signature)
# ------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-left">
            {LOGO_IMG_TAG}
            <div>
                <div class="hero-subtitle">{t["hero_sub"]}</div>
                <div class="hero-title">{t["hero_title"]}</div>
                <p class="hero-desc">{t["hero_desc"]}</p>
            </div>
        </div>
        <div class="hero-sig">
            <span class="sig-black">{t["sig_prefix"]}</span><br>
            <span class="sig-red">ANTON NELCON Steve</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Exemples rapides
# ------------------------------------------------------------------
ex_cols = st.columns(1 + len(t["examples"]), vertical_alignment="center")
with ex_cols[0]:
    st.markdown(f'<div class="examples-inline-label">{t["examples_title"]}</div>', unsafe_allow_html=True)
for col, (label, q_text) in zip(ex_cols[1:], t["examples"]):
    if col.button(label, use_container_width=True, key=f"ex_{label}"):
        st.session_state.pending_question = q_text

# ------------------------------------------------------------------
# Affichage d'un résultat RAG
# ------------------------------------------------------------------
def _strip_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFD", text.lower())
        if unicodedata.category(ch) != "Mn"
    )


def _extract_topic(query: str, lang: str) -> str:
    """Extrait un sujet court et grammatical à partir de la question, sans ajouter de faits."""
    q = (query or "").strip().rstrip("?!. \t\n")
    if not q:
        return "votre demande" if lang != "en" else "your request"

    if lang == "en":
        patterns = [
            r"^(?:what\s+are\s+|what\s+is\s+|what['’]s\s+)",
            r"^(?:where\s+are\s+|where\s+is\s+|where\s+can\s+i\s+find\s+)",
            r"^(?:when\s+are\s+|when\s+is\s+|when\s+does\s+|when\s+do\s+)",
            r"^(?:how\s+do\s+i\s+|how\s+can\s+i\s+|how\s+to\s+)",
            r"^(?:can\s+i\s+|could\s+you\s+tell\s+me\s+(?:about\s+)?|tell\s+me\s+about\s+)",
        ]
        topic = q
        for pat in patterns:
            updated = re.sub(pat, "", topic, flags=re.IGNORECASE).strip()
            if updated:
                topic = updated
                break
        if len(topic) > 1 and topic[0].isupper() and not topic[:2].isupper() and not topic.startswith("Paris"):
            topic = topic[0].lower() + topic[1:]
        return topic

    patterns_fr = [
        r"^(?:qu['’]est[- ]ce\s+que\s+c['’]est\s+(?:que\s+)?|qu['’]est[- ]ce\s+qu[e'’]\s*|c['’]est\s+quoi\s+)",
        r"^(?:quel(?:le)?s?\s+sont\s+|quel(?:le)?\s+est\s+)",
        r"^(?:o[uù]\s+se\s+trouve(?:nt)?\s+|o[uù]\s+est\s+|o[uù]\s+sont\s+)",
        r"^(?:comment\s+(?:faire\s+pour\s+|puis[- ]je\s+|peut[- ]on\s+)?)",
        r"^(?:quand\s+(?:a\s+lieu\s+|commence(?:nt)?\s+|se\s+d[eé]roule(?:nt)?\s+|est[- ]ce\s+que\s+)?)",
        r"^(?:pouvez[- ]vous\s+m['’]indiquer\s+|je\s+voudrais\s+savoir\s+)",
    ]
    topic = q
    for pat in patterns_fr:
        updated = re.sub(pat, "", topic, flags=re.IGNORECASE).strip()
        if updated:
            topic = updated
            break

    # Ajuste les articles après "sur" (ex: "du ..." -> "le ...", "de la ..." -> "la ...")
    if re.match(r"^de\s+la\s+", topic, flags=re.IGNORECASE):
        topic = re.sub(r"^de\s+", "", topic, count=1, flags=re.IGNORECASE)
    elif re.match(r"^de\s+l['’]", topic, flags=re.IGNORECASE):
        topic = re.sub(r"^de\s+", "", topic, count=1, flags=re.IGNORECASE)
    elif re.match(r"^du\s+", topic, flags=re.IGNORECASE):
        topic = "le " + topic[3:]
    elif re.match(r"^des\s+", topic, flags=re.IGNORECASE):
        topic = "les " + topic[4:]

    if len(topic) > 1 and topic[0].isupper() and not topic[:2].isupper() and not topic.startswith("Paris"):
        topic = topic[0].lower() + topic[1:]
    return topic


def build_answer_intro(query: str, lang: str) -> str:
    """Construit une phrase d'introduction neutre adaptée à la question."""
    q_norm = _strip_accents(query or "")
    is_en = lang == "en"

    if "inscription" in q_norm or "registration" in q_norm:
        return (
            "Here is the information about the administrative registration steps at Paris 8:"
            if is_en
            else "Voici les informations sur les étapes de l'inscription administrative à Paris 8 :"
        )
    if "cvec" in q_norm:
        if "exoner" in q_norm or "exempt" in q_norm:
            return (
                "Here is the information about CVEC exemption:"
                if is_en
                else "Voici les informations sur l'exonération de la CVEC :"
            )
        return (
            "Here is the information about CVEC:"
            if is_en
            else "Voici les informations sur la CVEC :"
        )
    if ("horaire" in q_norm or "ouverture" in q_norm or "hours" in q_norm) and (
        "bu" in q_norm.split() or "bibliotheque" in q_norm or "library" in q_norm
    ):
        return (
            "Here is the information about the university library opening hours:"
            if is_en
            else "Voici les informations sur les horaires de la bibliothèque universitaire :"
        )
    if any(w in q_norm for w in ("pret", "emprunt", "livre", "loan", "borrow", "book")):
        return (
            "Here is the information about book loans:"
            if is_en
            else "Voici les informations sur le prêt de livres :"
        )

    return (
        "Here is what the Student Guide states on this topic:"
        if is_en
        else "Voici ce que le Guide de l'étudiant indique à ce sujet :"
    )


def _format_inline_html(text: str) -> str:
    """Échappe le HTML et convertit **gras**, *italique* et URLs/emails cliquables."""
    escaped = html_lib.escape(text)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<em>\1</em>", escaped)
    escaped = re.sub(
        r"(https?://[^\s<>)\]]+)",
        lambda m: f'<a href="{m.group(1)}" target="_blank" rel="noopener noreferrer">{m.group(1)}</a>',
        escaped,
    )
    escaped = re.sub(
        r"([\w.+-]+@[\w-]+\.[\w.-]+)",
        r'<a href="mailto:\1">\1</a>',
        escaped,
    )
    return escaped


def _format_page_ref(raw_page: Any) -> str:
    """Formate une référence de page issue des métadonnées d'une source ('p. 23' ou 'p. 23-24')."""
    if raw_page is None or isinstance(raw_page, bool):
        return ""
    if isinstance(raw_page, int):
        return f"p. {raw_page}" if raw_page > 0 else ""
    if isinstance(raw_page, (list, tuple, set)):
        nums = sorted({int(p) for p in raw_page if isinstance(p, int) or (isinstance(p, str) and p.isdigit())})
        nums = [n for n in nums if n > 0]
        if not nums:
            return ""
        return f"p. {nums[0]}" if nums[0] == nums[-1] else f"p. {nums[0]}-{nums[-1]}"
    if isinstance(raw_page, str):
        val = raw_page.strip()
        m = re.match(r"^(?:p\.?\s*)?(\d+)(?:\s*[-–]\s*(\d+))?$", val, flags=re.IGNORECASE)
        if m:
            p1, p2 = m.group(1), m.group(2)
            return f"p. {p1}-{p2}" if p2 and p2 != p1 else f"p. {p1}"
    return ""


def _build_source_page_map(enriched_sources: list[dict[str, Any]] | None) -> dict[str, str]:
    """Associe chaque rang de source ('1', '2', ...) à sa page exacte issue de ses métadonnées."""
    mapping: dict[str, str] = {}
    if not enriched_sources:
        return mapping
    for src in enriched_sources:
        rank = src.get("rank")
        if rank is None:
            continue
        raw_page = src.get("pages") if src.get("pages") is not None else src.get("page_range")
        if raw_page is None:
            raw_page = src.get("resolved_page")
        page_label = _format_page_ref(raw_page)
        if page_label:
            mapping[str(rank)] = page_label
    return mapping


def _extract_source_badges(text: str, source_pages: dict[str, str] | None = None) -> tuple[str, str]:
    """Extrait tous les [Source N] d'un texte et retourne (texte_nettoyé, badges_inline)."""
    sources = re.findall(r"\*{0,2}\[Source\s+(\d+)\]\*{0,2}", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*\*{0,2}\[Source\s+\d+\]\*{0,2}", "", text, flags=re.IGNORECASE).strip()
    if not sources:
        return cleaned, ""
    page_map = source_pages or {}
    badge_parts: list[str] = []
    for n in sources:
        page_lbl = page_map.get(n, "")
        label_html = f"Source {n}&nbsp;&nbsp;{html_lib.escape(page_lbl)}" if page_lbl else f"Source {n}"
        badge_parts.append(f'<span class="rag-source-badge">{label_html}</span>')
    return cleaned, "".join(badge_parts)


def render_answer_html(answer_md: str, enriched_sources: list[dict[str, Any]] | None = None) -> str:
    """Formate la réponse RAG en HTML avec titre/réponse principale rouges, badges de pages et sources."""
    source_pages = _build_source_page_map(enriched_sources)
    lines = [ln.strip() for ln in answer_md.splitlines()]
    blocks: list[str] = ['<div class="rag-answer-wrap">']
    in_list = False
    lead_done = False
    title_seen = False

    def close_list() -> None:
        nonlocal in_list
        if in_list:
            blocks.append("</ul>")
            in_list = False

    for line in lines:
        if not line:
            continue

        # Détection du titre principal (FR ou EN traduit), avec éventuels numéros de pages (p. X, p. Y)
        bold_match = re.match(r"^\*\*(.+?)\*\*\s*:?\s*$", line)
        if not title_seen and bold_match:
            inner = bold_match.group(1).strip().rstrip(":").strip()
            if any(kw in inner.lower() for kw in ("guide de l'étudiant", "guide de l’étudiant", "student guide", "d'après", "d’après", "according to")):
                title_seen = True
                pages = re.findall(r"\bp\.?\s*(\d+)\b", inner, flags=re.IGNORECASE)
                clean_title = re.sub(r"\s*\([^)]*\bp\.?\s*\d+[^)]*\)\s*", " ", inner, flags=re.IGNORECASE)
                clean_title = re.sub(r"\s{2,}", " ", clean_title).strip().rstrip(":").strip()
                page_badges = "".join(f'<span class="rag-page-badge">p. {p}</span>' for p in pages)
                blocks.append(
                    f'<div class="rag-title-row">'
                    f'<span class="rag-title-text">{html_lib.escape(clean_title)}</span>'
                    f'{page_badges}'
                    f'</div>'
                )
                continue

        # Sous-titres de section (ex: **Précisions complémentaires :** / **Additional details:**)
        if bold_match and not re.search(r"\[Source\s+\d+\]", line, flags=re.IGNORECASE):
            close_list()
            heading_txt = bold_match.group(1).strip()
            blocks.append(f'<div class="rag-section-heading">{html_lib.escape(heading_txt)}</div>')
            continue

        # Puces (- ... ou * ...)
        if re.match(r"^[-*]\s+", line):
            if not in_list:
                blocks.append('<ul class="rag-bullet-list">')
                in_list = True
            bullet_body = re.sub(r"^[-*]\s+", "", line)
            cleaned_body, src_html = _extract_source_badges(bullet_body, source_pages)
            blocks.append(
                f'<li class="rag-bullet-item">{_format_inline_html(cleaned_body)}{src_html}</li>'
            )
            continue

        close_list()
        cleaned_para, src_html = _extract_source_badges(line, source_pages)
        if not lead_done:
            lead_done = True
            blocks.append(f'<p class="rag-lead-answer">{_format_inline_html(cleaned_para)}{src_html}</p>')
        else:
            blocks.append(f'<p class="rag-plain-para">{_format_inline_html(cleaned_para)}{src_html}</p>')

    close_list()
    blocks.append("</div>")
    return "\n".join(blocks)


def build_action_payload(user_q: str, intro_txt: str, res: dict, lang: str) -> str:
    """Construit le texte complet pour Copier / Partager / Télécharger."""
    parts: list[str] = []
    if user_q:
        q_lbl = "Question :" if lang != "en" else "Question:"
        parts.append(f"{q_lbl} {user_q}")
    if intro_txt:
        parts.append(intro_txt)
    if res.get("answer_md"):
        parts.append(res["answer_md"])
    if res.get("useful_links"):
        links_lbl = I18N[lang]["useful_links"]
        links_lines = [f"- {lnk['label']}: {lnk['href']}" for lnk in res["useful_links"][:5]]
        parts.append(f"{links_lbl}\n" + "\n".join(links_lines))
    return "\n\n".join(parts)


def render_action_bar(user_q: str, intro_txt: str, res: dict, msg_idx: int) -> None:
    """Affiche la barre d'actions interactive (Copier, Partager, Télécharger, 👍/👎) sans rerun."""
    payload = build_action_payload(user_q, intro_txt, res, st.session_state.lang)
    fb_hash = hashlib.sha1(f"{msg_idx}:{user_q}".encode("utf-8", errors="ignore")).hexdigest()[:12]
    fb_key = f"deepflow_fb_{fb_hash}"

    btn_bg = "#1F0D0F" if is_dark else "#FFF3F3"
    btn_border = "#4C1D24" if is_dark else "#FFCDD2"
    btn_hover_bg = "#2D1215" if is_dark else "#FFE4E6"
    btn_hover_txt = "#f87171" if is_dark else "#b91c1c"
    btn_hover_border = "#dc2626" if is_dark else "#b91c1c"
    btn_txt = "#f5f5f5" if is_dark else "#111827"
    active_bg = "#3f1519" if is_dark else "#FEE2E2"

    payload_json = json.dumps(payload).replace("</", "<\\/")
    subject_json = json.dumps(t["act_share_subject"]).replace("</", "<\\/")
    copy_lbl_json = json.dumps(t["act_copy"]).replace("</", "<\\/")
    copied_lbl_json = json.dumps(t["act_copied"]).replace("</", "<\\/")
    dl_name_json = json.dumps(f"{t['act_dl_filename']}_{msg_idx + 1}.txt").replace("</", "<\\/")
    fb_key_json = json.dumps(fb_key)

    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <style>
      html, body {{
        margin: 0;
        padding: 0;
        background: transparent;
        font-family: "Source Sans Pro", "Segoe UI", system-ui, -apple-system, sans-serif;
      }}
      .action-bar {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 8px;
        width: 100%;
        box-sizing: border-box;
      }}
      .act-btn {{
        display: inline-flex;
        align-items: center;
        gap: 5px;
        background: {btn_bg};
        color: {btn_txt};
        border: 1px solid {btn_border};
        border-radius: 8px;
        padding: 5px 10px;
        font-size: 12.5px;
        font-weight: 600;
        line-height: 1.2;
        cursor: pointer;
        transition: transform 160ms ease, box-shadow 160ms ease, background-color 200ms ease, color 200ms ease, border-color 200ms ease;
        white-space: nowrap;
        text-decoration: none;
      }}
      .act-btn:hover {{
        background: {btn_hover_bg};
        color: {btn_hover_txt};
        border-color: {btn_hover_border};
        transform: translateY(-1px);
      }}
      .act-btn:active {{
        transform: translateY(1px) scale(0.98);
      }}
      #lbl-copy {{
        display: inline-block;
        transition: opacity 150ms ease;
      }}
      .act-btn.is-active {{
        background: {active_bg};
        color: {btn_hover_txt};
        border-color: {btn_hover_border};
      }}
      @media (prefers-reduced-motion: reduce) {{
        *, *::before, *::after {{
          transition-duration: 0.01ms !important;
          transform: none !important;
        }}
      }}
      .fb-group {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        margin-left: auto;
      }}
      .act-btn-icon {{
        padding: 5px 9px;
      }}
      .share-fallback {{
        display: none;
        flex-wrap: wrap;
        align-items: center;
        gap: 8px;
        margin-top: 8px;
        padding: 6px 8px;
        background: {btn_bg};
        border: 1px solid {btn_border};
        border-radius: 8px;
      }}
      .share-fallback.is-open {{
        display: flex;
      }}
      @media (max-width: 480px) {{
        .fb-group {{
          margin-left: 0;
        }}
      }}
    </style>
    </head>
    <body>
      <div class="action-bar">
        <button type="button" class="act-btn" id="btn-copy"><span id="lbl-copy">{html_lib.escape(t["act_copy"])}</span></button>
        <button type="button" class="act-btn" id="btn-share"><span>{html_lib.escape(t["act_share"])}</span></button>
        <button type="button" class="act-btn" id="btn-dl"><span>{html_lib.escape(t["act_download"])}</span></button>
        <div class="fb-group">
          <button type="button" class="act-btn act-btn-icon" id="btn-up" title="{html_lib.escape(t['act_like_title'])}">👍</button>
          <button type="button" class="act-btn act-btn-icon" id="btn-down" title="{html_lib.escape(t['act_dislike_title'])}">👎</button>
        </div>
      </div>
      <div class="share-fallback" id="share-fallback">
        <a class="act-btn" id="btn-email" href="#">{html_lib.escape(t["act_share_email"])}</a>
        <button type="button" class="act-btn" id="btn-share-copy"><span id="lbl-share-copy">{html_lib.escape(t["act_share_copy"])}</span></button>
        <button type="button" class="act-btn act-btn-icon" id="btn-share-close">✕</button>
      </div>
      <script>
        (function() {{
          const payload = {payload_json};
          const subject = {subject_json};
          const copyLbl = {copy_lbl_json};
          const copiedLbl = {copied_lbl_json};
          const dlName = {dl_name_json};
          const fbKey = {fb_key_json};

          function syncHeight() {{
            if (window.frameElement) {{
              window.frameElement.style.height = document.body.scrollHeight + "px";
            }}
          }}
          if (window.ResizeObserver) {{
            new ResizeObserver(syncHeight).observe(document.body);
          }}
          setTimeout(syncHeight, 0);

          function copyText(text) {{
            if (navigator.clipboard && navigator.clipboard.writeText) {{
              return navigator.clipboard.writeText(text).catch(function() {{
                return fallbackCopy(text);
              }});
            }}
            return fallbackCopy(text);
          }}
          function fallbackCopy(text) {{
            const ta = document.createElement("textarea");
            ta.value = text;
            ta.style.position = "fixed";
            ta.style.opacity = "0";
            document.body.appendChild(ta);
            ta.focus();
            ta.select();
            try {{ document.execCommand("copy"); }} catch (e) {{}}
            document.body.removeChild(ta);
            return Promise.resolve();
          }}

          const btnCopy = document.getElementById("btn-copy");
          const lblCopy = document.getElementById("lbl-copy");
          let copyTimer = null;
          btnCopy.addEventListener("click", function() {{
            copyText(payload).then(function() {{
              lblCopy.style.opacity = "0";
              setTimeout(function() {{
                lblCopy.textContent = copiedLbl;
                lblCopy.style.opacity = "1";
              }}, 110);
              btnCopy.classList.add("is-active");
              clearTimeout(copyTimer);
              copyTimer = setTimeout(function() {{
                lblCopy.style.opacity = "0";
                setTimeout(function() {{
                  lblCopy.textContent = copyLbl;
                  lblCopy.style.opacity = "1";
                }}, 110);
                btnCopy.classList.remove("is-active");
              }}, 2000);
            }});
          }});

          const btnShare = document.getElementById("btn-share");
          const shareFallback = document.getElementById("share-fallback");
          const btnEmail = document.getElementById("btn-email");
          const btnShareCopy = document.getElementById("btn-share-copy");
          const lblShareCopy = document.getElementById("lbl-share-copy");
          const btnShareClose = document.getElementById("btn-share-close");

          const bodyClip = payload.length > 1600 ? payload.slice(0, 1600) + "..." : payload;
          btnEmail.href = "mailto:?subject=" + encodeURIComponent(subject) + "&body=" + encodeURIComponent(bodyClip);

          btnShare.addEventListener("click", async function() {{
            if (navigator.share) {{
              try {{
                await navigator.share({{ title: subject, text: payload }});
                return;
              }} catch (err) {{
                if (err && err.name === "AbortError") return;
              }}
            }}
            shareFallback.classList.toggle("is-open");
            syncHeight();
          }});

          btnShareCopy.addEventListener("click", function() {{
            const orig = lblShareCopy.textContent;
            copyText(payload).then(function() {{
              lblShareCopy.textContent = copiedLbl;
              setTimeout(function() {{ lblShareCopy.textContent = orig; }}, 2000);
            }});
          }});
          btnShareClose.addEventListener("click", function() {{
            shareFallback.classList.remove("is-open");
            syncHeight();
          }});

          document.getElementById("btn-dl").addEventListener("click", function() {{
            const blob = new Blob([payload], {{ type: "text/plain;charset=utf-8" }});
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = dlName;
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            setTimeout(function() {{ URL.revokeObjectURL(url); }}, 1000);
          }});

          const btnUp = document.getElementById("btn-up");
          const btnDown = document.getElementById("btn-down");
          let storage = null;
          try {{ storage = window.parent.localStorage; }} catch (e) {{}}
          if (!storage) {{
            try {{ storage = window.localStorage; }} catch (e) {{}}
          }}

          function applyVote(vote) {{
            btnUp.classList.toggle("is-active", vote === "up");
            btnDown.classList.toggle("is-active", vote === "down");
          }}
          if (storage) {{
            try {{ applyVote(storage.getItem(fbKey) || ""); }} catch (e) {{}}
          }}
          function toggleVote(target) {{
            let cur = "";
            if (storage) {{
              try {{ cur = storage.getItem(fbKey) || ""; }} catch (e) {{}}
            }}
            const next = cur === target ? "" : target;
            if (storage) {{
              try {{
                if (next) storage.setItem(fbKey, next);
                else storage.removeItem(fbKey);
              }} catch (e) {{}}
            }}
            applyVote(next);
          }}
          btnUp.addEventListener("click", function() {{ toggleVote("up"); }});
          btnDown.addEventListener("click", function() {{ toggleVote("down"); }});
        }})();
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=40)


def render_assistant_message(res: dict, msg_idx: int) -> None:
    if res.get("lang", "fr") != st.session_state.lang:
        translate_result_language(
            res,
            target_lang=st.session_state.lang,
            llm_url=llm_url or None,
            llm_key=llm_key,
            llm_model=llm_model,
        )

    if res.get("fallback_used"):
        st.warning(t["fallback_warn"].format(reason=res.get("fallback_reason")))

    rerank_badge = ""
    if res["enriched_sources"] and res["enriched_sources"][0].get("rerank_score") is not None:
        rr = res["enriched_sources"][0]["rerank_score"]
        rerank_badge = f"<span class='pill'>{t['top_rerank_lbl']} : {rr:.4f}</span>"

    status_class = "pill-warn" if res["abstained"] else "pill-ok"
    status_label = t["status_abstained"] if res["abstained"] else t["status_ok"]
    ts_pill = f"<span class='pill'>{t['answered_at_lbl']} {res['answered_at']}</span>" if res.get("answered_at") else ""
    dur_pill = (
        f"<span class='pill-chrono'><span class='pill-chrono-dot'></span>{t['elapsed_lbl']} : {res['total_elapsed_s']:.2f} s</span>"
        if res.get("total_elapsed_s") is not None
        else ""
    )

    st.markdown(
        f"""
        <div class="meta-pills">
            <span class="pill {status_class}">{status_label}</span>
            <span class="pill">{t['method_lbl']} : {res['method']}</span>
            <span class="pill">{t['latency_lbl']} : {res['latency_ms']:.0f} ms</span>
            {ts_pill}
            <span class="pill">{res['generation_mode']}</span>
            {rerank_badge}
            {dur_pill}
        </div>
        """,
        unsafe_allow_html=True,
    )

    user_q = res.get("query") or (
        st.session_state.messages[msg_idx - 1].get("content", "")
        if msg_idx > 0 and msg_idx - 1 < len(st.session_state.messages)
        else ""
    )
    intro_txt = ""
    if not res.get("abstained") and res.get("enriched_sources"):
        intro_txt = build_answer_intro(user_q, st.session_state.lang)
        st.markdown(intro_txt)

    should_animate = msg_idx not in st.session_state.animated_msg_indices
    st.session_state.animated_msg_indices.add(msg_idx)
    anim_open = '<div class="msg-enter-anim">' if should_animate else ""
    anim_close = "</div>" if should_animate else ""

    if not res.get("abstained") and res.get("method") != "conversational":
        st.markdown(f"{anim_open}{render_answer_html(res['answer_md'], res.get('enriched_sources'))}{anim_close}", unsafe_allow_html=True)
    elif should_animate:
        conv_html = _format_inline_html(res["answer_md"]).replace("\n\n", "</p><p>").replace("\n", "<br>")
        st.markdown(f'<div class="msg-enter-anim"><p>{conv_html}</p></div>', unsafe_allow_html=True)
    else:
        st.markdown(res["answer_md"])

    if res.get("useful_links"):
        links_html = " &bull; ".join(
            f'<a href="{html_lib.escape(lnk["href"], quote=True)}" target="_blank" rel="noopener noreferrer">{html_lib.escape(lnk["label"])}</a>'
            for lnk in res["useful_links"][:5]
        )
        st.markdown(
            f'<div class="useful-links-row"><span class="useful-links-label">{html_lib.escape(t["useful_links"])}</span>{links_html}</div>',
            unsafe_allow_html=True,
        )

    render_action_bar(user_q, intro_txt, res, msg_idx)

    with st.expander(f"{t['sources_lbl']} ({len(res['enriched_sources'])})", expanded=False):
        for src in res["enriched_sources"]:
            page_txt = f"{t['page_lbl']} {src['resolved_page']}" if src["resolved_page"] else f"{t['page_lbl']} ?"
            score_txt = f"score={src['score']:.4f}" if isinstance(src["score"], (int, float)) else "score=?"
            rr_txt = f" | rerank={src['rerank_score']:.4f}" if isinstance(src["rerank_score"], (int, float)) else ""
            st.markdown(f"**[Source {src['rank']}]** `{src['src_file']}` — **{page_txt}** — chunk `#{src['chunk_id']}` ({score_txt}{rr_txt})")
            st.write(src["content"])
            st.divider()

    if res.get("visuals"):
        with st.expander(f"{t['visuals_lbl']} ({len(res['visuals'])})", expanded=False):
            vcols = st.columns(len(res["visuals"]))
            for v_idx, (vcol, vis) in enumerate(zip(vcols, res["visuals"])):
                vcol.image(base64.b64decode(vis["b64"]), caption=vis["caption"], use_container_width=True)
                if vcol.button(
                    t["fullscreen_btn"],
                    key=f"fs_{msg_idx}_{v_idx}",
                    use_container_width=True,
                ):
                    st.session_state.pdf_viewer_open = True
                    st.session_state.pdf_viewer_visuals = res["visuals"]
                    st.session_state.pdf_viewer_idx = v_idx
                    st.session_state.pdf_viewer_zoom = 100
                    st.rerun()

    if res.get("followups") and msg_idx == len(st.session_state.messages) - 1:
        st.caption(t["followups_lbl"])
        fcols = st.columns(len(res["followups"]))
        for f_idx, (fcol, fq) in enumerate(zip(fcols, res["followups"])):
            if fcol.button(fq, key=f"followup_{msg_idx}_{f_idx}", use_container_width=True):
                st.session_state.pending_question = fq
                st.rerun()


# Historique des échanges (avec avatars personnalisés Paris 8 et Utilisateur)
for idx, msg in enumerate(st.session_state.messages):
    avatar = USER_AVATAR if msg["role"] == "user" else ASSISTANT_AVATAR
    with st.chat_message(msg["role"], avatar=avatar):
        if msg["role"] == "user":
            if idx not in st.session_state.animated_msg_indices:
                st.session_state.animated_msg_indices.add(idx)
                st.markdown(f"<div class='msg-enter-anim'>{html_lib.escape(msg['content'])}</div>", unsafe_allow_html=True)
            else:
                st.markdown(msg["content"])
            if msg.get("timestamp"):
                st.markdown(f"<div class='msg-timestamp'>{t['asked_at_lbl']} {msg['timestamp']}</div>", unsafe_allow_html=True)
        else:
            render_assistant_message(msg["result"], idx)

# Saisie utilisateur
user_input = st.chat_input(t["chat_placeholder"])
active_query = st.session_state.pending_question or user_input
st.session_state.pending_question = None

if active_query:
    asked_dt = datetime.now()
    asked_ts = asked_dt.strftime("%d/%m/%Y %H:%M:%S")
    st.session_state.messages.append({"role": "user", "content": active_query, "timestamp": asked_ts})
    user_msg_idx = len(st.session_state.messages) - 1
    st.session_state.animated_msg_indices.add(user_msg_idx)
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(f"<div class='msg-enter-anim'>{html_lib.escape(active_query)}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='msg-timestamp'>{t['asked_at_lbl']} {asked_ts}</div>", unsafe_allow_html=True)

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        timer_placeholder = st.empty()
        agent = DSINRagAgent(
            endpoints=DEEPFLOW_ENDPOINTS,
            llm_url=llm_url or None,
            llm_key=llm_key,
            llm_model=llm_model,
            pdf_path=DEFAULT_PDF_PATH,
        )
        t0 = time.perf_counter()
        loading_steps = t["loading_steps"]
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(
                    agent.ask,
                    query=active_query,
                    endpoint_name=selected_endpoint,
                    top_k=top_k,
                    abstention_threshold=abstention_threshold,
                    include_visuals=include_visuals,
                    allow_local_fallback=allow_fallback,
                    lang=st.session_state.lang,
                )
                while not fut.done():
                    elapsed = time.perf_counter() - t0
                    raw_idx = int(elapsed // 2.0)
                    if raw_idx < len(loading_steps):
                        step_idx = raw_idx
                        step_text = loading_steps[step_idx]
                    else:
                        step_idx = len(loading_steps)
                        step_text = t["loading_final"]
                    fade_cls = "loading-step-a" if step_idx % 2 == 0 else "loading-step-b"
                    chrono_str = (
                        f"{elapsed:.1f}".replace(".", ",") + " s"
                        if st.session_state.lang == "fr"
                        else f"{elapsed:.1f} s"
                    )
                    timer_placeholder.markdown(
                        f"""
                        <div class="loading-card">
                            <div class="loading-card-body">
                                <div class="loading-card-left">
                                    {AVATAR_8_IMG_TAG}
                                    <div class="loading-text-wrap">
                                        <span class="{fade_cls}">{step_text}</span><span class="loading-dots"><span>.</span><span>.</span><span>.</span></span>
                                    </div>
                                </div>
                                <span class="loading-chrono">{chrono_str}</span>
                            </div>
                            <div class="loading-progress-track">
                                <div class="loading-progress-bar"></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    time.sleep(0.1)
                result = fut.result()
        except Exception as exc:
            timer_placeholder.empty()
            st.error(t["error_msg"].format(error=str(exc)))
        else:
            total_elapsed = time.perf_counter() - t0
            timer_placeholder.empty()
            result["query"] = active_query
            result["answered_at"] = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
            result["total_elapsed_s"] = total_elapsed
            st.session_state.messages.append({"role": "assistant", "result": result})
            render_assistant_message(result, len(st.session_state.messages) - 1)


def _close_pdf_viewer() -> None:
    st.session_state.pdf_viewer_open = False


@st.dialog(t["viewer_title"], width="large", on_dismiss=_close_pdf_viewer)
def show_pdf_viewer() -> None:
    visuals = st.session_state.get("pdf_viewer_visuals") or []
    if not visuals:
        st.session_state.pdf_viewer_open = False
        return

    total = len(visuals)
    idx = max(0, min(st.session_state.get("pdf_viewer_idx", 0), total - 1))
    st.session_state.pdf_viewer_idx = idx
    zoom = st.session_state.get("pdf_viewer_zoom", 100)

    c_prev, c_ind, c_next, c_zout, c_zin, c_close = st.columns([1.3, 1.0, 1.3, 1.0, 1.0, 1.1])
    with c_prev:
        if st.button(t["viewer_prev"], disabled=(idx == 0), use_container_width=True, key="pv_prev"):
            st.session_state.pdf_viewer_idx = idx - 1
            st.rerun()
    with c_ind:
        st.markdown(f'<div class="viewer-indicator">{idx + 1} / {total}</div>', unsafe_allow_html=True)
    with c_next:
        if st.button(t["viewer_next"], disabled=(idx >= total - 1), use_container_width=True, key="pv_next"):
            st.session_state.pdf_viewer_idx = idx + 1
            st.rerun()
    with c_zout:
        if st.button(t["viewer_zoom_out"], disabled=(zoom <= 75), use_container_width=True, key="pv_zout"):
            st.session_state.pdf_viewer_zoom = max(75, zoom - 25)
            st.rerun()
    with c_zin:
        if st.button(t["viewer_zoom_in"], disabled=(zoom >= 225), use_container_width=True, key="pv_zin"):
            st.session_state.pdf_viewer_zoom = min(225, zoom + 25)
            st.rerun()
    with c_close:
        if st.button(f"✕ {t['viewer_close']}", use_container_width=True, key="pv_close"):
            st.session_state.pdf_viewer_open = False
            st.rerun()

    vis = visuals[idx]
    caption_safe = html_lib.escape(vis.get("caption", ""))
    st.markdown(f'<div class="viewer-caption">{caption_safe} &nbsp;({zoom}%)</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="viewer-scroll-box"><img src="data:image/png;base64,{vis["b64"]}" alt="{caption_safe}" style="width:{zoom}%;max-width:none;height:auto;border-radius:6px;"></div>',
        unsafe_allow_html=True,
    )


if st.session_state.get("pdf_viewer_open") and st.session_state.get("pdf_viewer_visuals"):
    show_pdf_viewer()
