"""
Moteur RAG DeepFlow pour l'interface Streamlit — Université Paris 8 (DSIN).
Adapté de notebook/agent_rag_dsin_paris8.ipynb (sans dépendance Jupyter/IPython).
"""

from __future__ import annotations

import base64
import html as html_lib
import json
import re
import time
from pathlib import Path
from typing import Any

import requests

try:
    import pymupdf
except ImportError:
    try:
        import fitz as pymupdf
    except ImportError:
        pymupdf = None


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PDF_PATH = PROJECT_ROOT / "document" / "guide_etudiant_2026-2027.pdf"

DEEPFLOW_ENDPOINTS: dict[str, dict[str, Any]] = {
    "recursive_bge-m3_hybrid + Rerank (Recommandé)": {
        "url": "https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/fd40064c-ab2d-4d50-a430-205c16978f43/chat",
        "api_key": "zIx0adTPhrOzCsFSz7iwOFVc3DFH1WEruY685gxkl8k",
        "has_rerank": True,
        "metrics": "nDCG@10 = 0.8776 | MRR@10 = 0.8889",
        "description": "Meilleure précision + détection hors-sujet via Cross-Encoder (BAAI/bge-reranker-v2-m3).",
    },
    "recursive_bge-m3_hybrid (Rapide, sans Rerank)": {
        "url": "https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/b45ff104-ca35-4056-b0c7-4b9ca263efee/chat",
        "api_key": "zJwd2G7mY40YL1K-Mpxng_-NLEuNNuwHE_JwxQCdVlo",
        "has_rerank": False,
        "metrics": "nDCG@10 = 0.7880 | Recall@10 = 0.9444",
        "description": "Meilleur compromis vitesse/qualité (~1.2 s).",
    },
    "recursive_bge-m3_sparse (BM25 ultra-rapide)": {
        "url": "https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/2059c6d7-c745-49fb-a70e-77c6ffdf37bc/chat",
        "api_key": "kRI1C7c7laFHxVf714EA2jhAPHdnjn3y1I6nca15i0o",
        "has_rerank": False,
        "metrics": "nDCG@10 = 0.7628 | ~932 ms",
        "description": "Idéal pour les sigles et termes exacts (CVEC, SUAPS, CROUS, DAP).",
    },
    "docling_bge-m3_hybrid (Métadonnées page/section)": {
        "url": "https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/2900ba60-eb5b-4610-9e22-3cf4c8de35d1/chat",
        "api_key": "zh6NvX0aP8e1U8SVx0pcQp4OhOS0-peSQ9XAn_PYLAA",
        "has_rerank": False,
        "metrics": "nDCG@10 = 0.6699 | 619 chunks",
        "description": "Chunks Docling avec numéros de page et titres de section.",
    },
}

FR_STOPWORDS = {
    "alors", "aucun", "aussi", "autre", "avant", "avec", "avoir", "cette", "ceux",
    "chaque", "comme", "comment", "dans", "depuis", "des", "deux", "donc", "dont",
    "elles", "encore", "entre", "etant", "etre", "faire", "fait", "faut", "hors",
    "leurs", "mais", "meme", "merci", "moins", "nous", "paris", "parce", "plus",
    "pour", "pourquoi", "quand", "quel", "quelle", "quelles", "quels", "sans",
    "sera", "sont", "sous", "suis", "tous", "tout", "toute", "toutes", "tres",
    "trop", "une", "vers", "vous", "etudiant", "etudiants", "universite", "est",
    "les", "une", "des", "aux", "par", "sur", "qui", "que", "quoi", "comment",
}


def find_retrieval_json(obj: Any) -> dict[str, Any] | None:
    """Extrait récursivement le bloc contenant 'retrieved_chunks' dans la réponse SSE DeepFlow."""
    if isinstance(obj, dict):
        if "retrieved_chunks" in obj:
            return obj
        for value in obj.values():
            res = find_retrieval_json(value)
            if res is not None:
                return res
    elif isinstance(obj, list):
        for item in obj:
            res = find_retrieval_json(item)
            if res is not None:
                return res
    elif isinstance(obj, str):
        try:
            return find_retrieval_json(json.loads(obj))
        except json.JSONDecodeError:
            pass
    return None


def call_deepflow_endpoint(query: str, endpoint_cfg: dict[str, Any], timeout: int = 90) -> dict[str, Any]:
    """Appelle un endpoint DeepFlow en streaming SSE et retourne latence, méthode et chunks."""
    headers = {
        "X-API-Key": endpoint_cfg["api_key"],
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    payload = {"query": query}
    events = []
    start = time.perf_counter()

    with requests.post(
        endpoint_cfg["url"],
        headers=headers,
        json=payload,
        stream=True,
        timeout=(10, timeout),
    ) as response:
        response.raise_for_status()
        response.encoding = "utf-8"
        event_type = "message"
        data_lines: list[str] = []
        for line in response.iter_lines(decode_unicode=True):
            if line == "":
                if data_lines:
                    raw_data = "\n".join(data_lines)
                    try:
                        data = json.loads(raw_data)
                    except json.JSONDecodeError:
                        data = raw_data
                    events.append({"event": event_type, "data": data})
                event_type = "message"
                data_lines = []
            elif line.startswith("event:"):
                event_type = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip(" "))
        if data_lines:
            raw_data = "\n".join(data_lines)
            try:
                data = json.loads(raw_data)
            except json.JSONDecodeError:
                data = raw_data
            events.append({"event": event_type, "data": data})

    latency_ms = (time.perf_counter() - start) * 1000
    retrieval = find_retrieval_json(events)
    if retrieval is None:
        raise ValueError("Aucun bloc 'retrieved_chunks' trouvé dans la réponse DeepFlow.")
    return {
        "latency_ms": latency_ms,
        "method": retrieval.get("method", "unknown"),
        "chunks": retrieval.get("retrieved_chunks", []),
    }


def _translate_via_google(text: str, target_lang: str, source_lang: str = "auto") -> str | None:
    """Traduit un texte brut via l'endpoint public Google Translate sans clé API."""
    try:
        resp = requests.get(
            "https://translate.googleapis.com/translate_a/single",
            params={
                "client": "gtx",
                "sl": source_lang,
                "tl": target_lang,
                "dt": "t",
                "q": text,
            },
            timeout=8,
        )
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, list) and data and isinstance(data[0], list):
            parts = [seg[0] for seg in data[0] if isinstance(seg, list) and seg and isinstance(seg[0], str)]
            joined = "".join(parts).strip()
            if joined:
                return joined
    except Exception:
        return None
    return None


def _translate_via_mymemory(text: str, target_lang: str, source_lang: str = "fr") -> str | None:
    """Solution de secours via MyMemory si Google Translate est indisponible."""
    src = source_lang if source_lang in ("fr", "en") else ("fr" if target_lang == "en" else "en")
    try:
        resp = requests.get(
            "https://api.mymemory.translated.net/get",
            params={"q": text[:490], "langpair": f"{src}|{target_lang}"},
            timeout=8,
        )
        resp.raise_for_status()
        translated = resp.json().get("responseData", {}).get("translatedText", "").strip()
        if translated:
            return translated
    except Exception:
        return None
    return None


def translate_text(
    text: str,
    target_lang: str,
    source_lang: str = "auto",
    llm_url: str | None = None,
    llm_key: str = "",
    llm_model: str = "mistral",
) -> str:
    """Traduit un texte Markdown vers `target_lang` ('fr' ou 'en') en préservant les citations [Source N]."""
    if not text or not text.strip() or target_lang not in ("fr", "en"):
        return text
    if source_lang == target_lang:
        return text

    if llm_url:
        lang_name = "English" if target_lang == "en" else "French"
        headers = {"Content-Type": "application/json"}
        if llm_key:
            headers["Authorization"] = f"Bearer {llm_key}"
        try:
            resp = requests.post(
                llm_url,
                headers=headers,
                json={
                    "model": llm_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                f"Translate the user's text into {lang_name}. "
                                "Preserve all Markdown formatting, URLs, and citations like [Source 1] or **[Source 1]** exactly as written."
                            ),
                        },
                        {"role": "user", "content": text},
                    ],
                    "temperature": 0.0,
                },
                timeout=30,
            )
            resp.raise_for_status()
            out = resp.json()["choices"][0]["message"]["content"].strip()
            if out:
                return out
        except Exception:
            pass

    translated_lines: list[str] = []
    cite_re = re.compile(r"(\s*\*\*\[Source\s+\d+\]\*\*|\s*\[Source\s+\d+\])\s*$")
    for line in text.splitlines():
        if not line.strip():
            translated_lines.append(line)
            continue
        bullet_prefix = ""
        work = line
        if work.lstrip().startswith("- "):
            indent = len(work) - len(work.lstrip())
            bullet_prefix = work[:indent] + "- "
            work = work.lstrip()[2:]

        trailing_cite = ""
        m = cite_re.search(work)
        if m:
            trailing_cite = m.group(1)
            work = work[: m.start()]

        work_stripped = work.strip()
        if not work_stripped:
            translated_lines.append(line)
            continue

        tr = _translate_via_google(work_stripped, target_lang, source_lang=source_lang)
        if not tr:
            tr = _translate_via_mymemory(work_stripped, target_lang, source_lang=source_lang)
        if not tr:
            tr = work_stripped
        translated_lines.append(f"{bullet_prefix}{tr}{trailing_cite}")

    return "\n".join(translated_lines)


def translate_result_language(
    res: dict[str, Any],
    target_lang: str,
    llm_url: str | None = None,
    llm_key: str = "",
    llm_model: str = "mistral",
) -> dict[str, Any]:
    """Met à jour `answer_md`, `followups` et `generation_mode` dans `res` pour la langue cible (avec cache)."""
    if target_lang not in ("fr", "en"):
        return res

    ans_cache = res.setdefault("answer_md_by_lang", {})
    fup_cache = res.setdefault("followups_by_lang", {})
    mode_cache = res.setdefault("generation_mode_by_lang", {})

    orig_lang = res.get("lang", "fr")
    if orig_lang not in ans_cache and "answer_md" in res:
        ans_cache[orig_lang] = res["answer_md"]
    if orig_lang not in fup_cache and "followups" in res:
        fup_cache[orig_lang] = res["followups"]
    if orig_lang not in mode_cache and "generation_mode" in res:
        mode_cache[orig_lang] = res["generation_mode"]

    if target_lang not in ans_cache:
        src_lang = "fr" if target_lang == "en" else "en"
        base_ans = ans_cache.get(src_lang, res.get("answer_md", ""))
        ans_cache[target_lang] = translate_text(
            base_ans,
            target_lang=target_lang,
            source_lang=src_lang,
            llm_url=llm_url,
            llm_key=llm_key,
            llm_model=llm_model,
        )

    if target_lang not in fup_cache:
        src_lang = "fr" if target_lang == "en" else "en"
        base_fups = fup_cache.get(src_lang, res.get("followups", []))
        fup_cache[target_lang] = [
            translate_text(q, target_lang=target_lang, source_lang=src_lang, llm_url=llm_url, llm_key=llm_key, llm_model=llm_model)
            for q in base_fups
        ]

    if target_lang not in mode_cache:
        base_mode = res.get("generation_mode", "")
        mode_map = {
            "en": {
                "Synthèse contextuelle DSIN (autonome)": "DSIN contextual synthesis (standalone)",
                "Abstention (aucun passage)": "Abstention (no passage)",
                "Abstention (hors périmètre)": "Abstention (out of scope)",
            },
            "fr": {
                "DSIN contextual synthesis (standalone)": "Synthèse contextuelle DSIN (autonome)",
                "Abstention (no passage)": "Abstention (aucun passage)",
                "Abstention (out of scope)": "Abstention (hors périmètre)",
            },
        }
        mode_cache[target_lang] = mode_map.get(target_lang, {}).get(base_mode, base_mode)

    res["answer_md"] = ans_cache[target_lang]
    res["followups"] = fup_cache[target_lang]
    res["generation_mode"] = mode_cache[target_lang]
    res["lang"] = target_lang
    return res


class DSINRagAgent:
    """Agent RAG DSIN Paris 8 avec synthèse extractive/LLM, abstention et résolution PDF."""

    def __init__(
        self,
        endpoints: dict[str, dict[str, Any]] | None = None,
        llm_url: str | None = None,
        llm_key: str = "",
        llm_model: str = "gpt-4o-mini",
        pdf_path: Path | None = None,
    ):
        self.endpoints = endpoints or DEEPFLOW_ENDPOINTS
        self.llm_url = llm_url.strip() if llm_url else None
        self.llm_key = llm_key.strip() if llm_key else ""
        self.llm_model = llm_model.strip() if llm_model else "gpt-4o-mini"
        self.pdf_path = Path(pdf_path) if pdf_path else DEFAULT_PDF_PATH
        self._pdf_doc = None
        self._page_texts: list[str] | None = None

    @staticmethod
    def _clean_pdf_text(text: str) -> str:
        text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    @staticmethod
    def _stem_fr(word: str) -> str:
        w = word.lower()
        for suffix in ("ements", "ement", "ations", "ation", "iques", "ique", "istes", "iste", "euses", "euse", "ances", "ance", "ents", "ent", "ions", "ion", "ees", "es", "er", "ir", "e", "s"):
            if len(w) > len(suffix) + 3 and w.endswith(suffix):
                return w[:-len(suffix)]
        return w

    def _stems(self, text: str) -> set[str]:
        words = re.findall(r"[a-zA-ZÀ-ÿ0-9]{3,}", text.lower())
        return {self._stem_fr(w) for w in words if w not in FR_STOPWORDS}

    @staticmethod
    def _split_sentences(content: str) -> list[str]:
        cleaned = DSINRagAgent._clean_pdf_text(content)
        cleaned = re.sub(r"\s*[■▪▫●➢►]\s*", ". ", cleaned)
        parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÉÈÀÂÊÎÔÛÜÇ0-9])", cleaned)
        return [p.strip() for p in parts if len(p.strip()) >= 25]

    def _get_pdf_doc(self):
        if self._pdf_doc is None and pymupdf is not None and self.pdf_path.exists():
            self._pdf_doc = pymupdf.open(str(self.pdf_path))
            self._page_texts = [self._clean_pdf_text(page.get_text("text")) for page in self._pdf_doc]
        return self._pdf_doc

    def _resolve_page_number(self, chunk: dict[str, Any]) -> int | None:
        meta = chunk.get("metadata", {})
        if isinstance(meta.get("page"), int):
            return meta["page"]
        self._get_pdf_doc()
        if not self._page_texts:
            return None
        content = self._clean_pdf_text(chunk.get("content", ""))
        snippet = re.sub(r"\s+", " ", content[:110]).strip().lower()
        if len(snippet) >= 25:
            for idx, ptext in enumerate(self._page_texts, start=1):
                if snippet[:60] in ptext.lower():
                    return idx
        c_stems = self._stems(content[:250])
        if not c_stems:
            return None
        best_page, best_overlap = None, 0
        for idx, ptext in enumerate(self._page_texts, start=1):
            p_stems = self._stems(ptext)
            overlap = len(c_stems & p_stems)
            if overlap > best_overlap:
                best_overlap = overlap
                best_page = idx
        return best_page if best_overlap >= 4 else None

    def _local_pdf_fallback(self, query: str, top_k: int = 5) -> dict[str, Any]:
        """Recherche de secours directement sur le PDF si le serveur DeepFlow est injoignable."""
        start = time.perf_counter()
        self._get_pdf_doc()
        if not self._page_texts:
            return {"latency_ms": 0.0, "method": "local_pdf_unavailable", "chunks": []}

        q_stems = self._stems(query)
        scored_pages = []
        for idx, ptext in enumerate(self._page_texts, start=1):
            p_stems = self._stems(ptext)
            if not q_stems:
                continue
            overlap = len(q_stems & p_stems) / max(1, len(q_stems))
            if overlap > 0:
                scored_pages.append((overlap, idx, ptext))

        scored_pages.sort(key=lambda x: x[0], reverse=True)
        chunks = []
        for score, page_num, ptext in scored_pages[:top_k]:
            chunks.append({
                "content": ptext[:1400],
                "score": round(min(0.99, score), 4),
                "rerank_score": round(min(0.99, score), 4),
                "metadata": {"page": page_num, "chunk_id": f"pdf_p{page_num}", "source": self.pdf_path.name},
            })
        return {
            "latency_ms": (time.perf_counter() - start) * 1000,
            "method": "local_pdf_fallback",
            "chunks": chunks,
        }

    @staticmethod
    def _extract_links_from_text(text: str) -> list[tuple[str, str]]:
        links: list[tuple[str, str]] = []
        seen: set[str] = set()
        for m in re.finditer(r"(https?://[^\s<>)\]]+|www\.[^\s<>)\]]+)", text):
            raw = m.group(0).rstrip(".,;:!?")
            href = raw if raw.startswith("http") else f"https://{raw}"
            if href not in seen:
                seen.add(href)
                links.append((raw, href))
        for m in re.finditer(r"[\w.+-]+@[\w-]+\.[\w.-]+", text):
            email = m.group(0).rstrip(".,;:!?")
            href = f"mailto:{email}"
            if href not in seen:
                seen.add(href)
                links.append((email, href))
        return links

    def _extract_visuals(self, query: str, enriched_sources: list[dict[str, Any]], max_visuals: int = 2) -> list[dict[str, Any]]:
        doc = self._get_pdf_doc()
        if doc is None or pymupdf is None:
            return []
        visuals: list[dict[str, Any]] = []
        seen_pages: set[int] = set()
        q_words = [w for w in re.findall(r"[a-zA-ZÀ-ÿ0-9]{4,}", query.lower()) if w not in FR_STOPWORDS]

        for src in enriched_sources:
            page_num = src.get("resolved_page")
            if not page_num or page_num in seen_pages or not (1 <= page_num <= len(doc)):
                continue
            seen_pages.add(page_num)
            page = doc[page_num - 1]
            highlights = []
            for word in q_words[:5]:
                for rect in page.search_for(word)[:3]:
                    highlights.append(page.add_highlight_annot(rect))
            pix = page.get_pixmap(dpi=120)
            for annot in highlights:
                page.delete_annot(annot)
            img_b64 = base64.b64encode(pix.tobytes("png")).decode("ascii")
            visuals.append({
                "page": page_num,
                "caption": f"Aperçu page {page_num} — {self.pdf_path.name}",
                "b64": img_b64,
            })
            if len(visuals) >= max_visuals:
                break
        return visuals

    @staticmethod
    def _clean_sentence(sent: str) -> str:
        """Nettoie les artefacts PDF (puces isolées, en-têtes répétitifs, espaces)."""
        s = re.sub(r"^[\s•●▪▫■➢►–\-*]+", "", sent).strip()
        s = re.sub(r"\bGuide de l['’]étudiant\s+2026[-–]2027\b", "", s, flags=re.I).strip()
        s = re.sub(r"\b\d{1,3}\s+DEVENIR ÉTUDIANT\s*[‚,]?\s*PARIS\s*8\b", "", s, flags=re.I).strip()
        s = re.sub(r"\s{2,}", " ", s).strip(" \t\r\n,;:")
        if s and s[0].islower():
            return ""
        if s and s[-1] not in ".!?":
            s += "."
        return s

    def _smart_extractive_synthesis(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        has_rerank: bool = False,
        resolved_pages: dict[int, int | None] | None = None,
    ) -> tuple[str, list[str]]:
        q_stems = self._stems(query)
        q_lower = query.lower()

        relevant_chunks = []
        for rank, ch in enumerate(chunks, start=1):
            rr = ch.get("rerank_score")
            sc = ch.get("score", 0.0)
            if has_rerank and rr is not None:
                if rr >= 0.25 or rank <= 2:
                    relevant_chunks.append((rank, float(rr), ch))
            else:
                if sc >= 0.65 or rank <= 3:
                    relevant_chunks.append((rank, float(sc), ch))

        scored_sents = []
        seen_norm: set[str] = set()
        for rank, ch_weight, ch in relevant_chunks:
            sents = self._split_sentences(ch.get("content", ""))
            for s_idx, raw_sent in enumerate(sents):
                sent = self._clean_sentence(raw_sent)
                if len(sent) < 28:
                    continue
                norm = re.sub(r"\W+", "", sent.lower())[:70]
                if norm in seen_norm:
                    continue
                seen_norm.add(norm)

                s_stems = self._stems(sent)
                overlap_stems = q_stems & s_stems
                overlap_ratio = len(overlap_stems) / max(1, len(q_stems))

                if len(overlap_stems) == 0 and rank > 1:
                    continue

                info_bonus = 0.0
                if re.search(r"(https?://|www\.|bât\.|salle|bureau|\d+\s*h|\d+\s*livre|\d+\s*mois|\d+\s*semaine|mensualit|exonér|boursier|cvec|suaps|crous|dap|parcoursup|monmaster)", sent, re.I):
                    info_bonus += 0.35
                if ("qui" in q_lower or "exonér" in q_lower) and re.search(r"(sont|les étudiants|boursier|réfugié|demandeur)", sent, re.I):
                    info_bonus += 0.30
                if ("horaire" in q_lower or "ouvert" in q_lower) and re.search(r"(\d+\s*h|lundi|vendredi|ouvert)", sent, re.I):
                    info_bonus += 0.45
                if ("combien" in q_lower or "temps" in q_lower) and re.search(r"(\d+|semaine|mois|livre|prolongation)", sent, re.I):
                    info_bonus += 0.40
                if len(sent) < 40 and "." not in raw_sent:
                    info_bonus -= 0.35

                total_score = (
                    overlap_ratio * 2.4
                    + len(overlap_stems) * 0.45
                    + ch_weight * (1.8 if has_rerank else 0.9)
                    + info_bonus
                    - 0.12 * (rank - 1)
                )
                scored_sents.append((total_score, rank, s_idx, sent, overlap_stems))

        scored_sents.sort(key=lambda x: x[0], reverse=True)

        chosen = []
        per_rank_count: dict[int, int] = {}
        for item in scored_sents:
            score, rank, _, _, ov = item
            if per_rank_count.get(rank, 0) >= 3:
                continue
            if len(chosen) >= 1 and len(ov) == 0 and score < 1.0:
                continue
            chosen.append(item)
            per_rank_count[rank] = per_rank_count.get(rank, 0) + 1
            if len(chosen) >= 5:
                break

        if not chosen:
            msg = "Les passages retrouvés ne permettent pas de formuler une réponse précise. Consultez les sources ci-dessous."
            return msg, []

        lead_item = chosen[0]
        rest_items = sorted(chosen[1:], key=lambda x: (x[1], x[2]))

        cited_pages = []
        if resolved_pages:
            seen_p: set[int] = set()
            for _, rank, _, _, _ in chosen:
                p = resolved_pages.get(rank)
                if isinstance(p, int) and p not in seen_p:
                    seen_p.add(p)
                    cited_pages.append(p)
        cited_pages.sort()

        if cited_pages:
            pages_str = ", ".join(f"p. {p}" for p in cited_pages)
            header = f"**D'après le Guide de l'étudiant 2026–2027 ({pages_str}) :**"
        else:
            header = "**D'après le Guide de l'étudiant 2026–2027 :**"

        lead_line = f"{lead_item[3]} **[Source {lead_item[1]}]**"
        bullet_lines = [f"- {sent} **[Source {rank}]**" for _, rank, _, sent, _ in rest_items]

        sections = [header, "", lead_line]
        if bullet_lines:
            sections.append("")
            sections.append("**Précisions complémentaires :**")
            sections.extend(bullet_lines)

        return "\n".join(sections), [lead_line, *bullet_lines]

    def _llm_synthesis(self, query: str, chunks: list[dict[str, Any]], lang: str = "fr") -> str:
        context_blocks = []
        for idx, ch in enumerate(chunks[:5], start=1):
            meta = ch.get("metadata", {})
            page = meta.get("page", "?")
            context_blocks.append(f"[Source {idx} | chunk #{meta.get('chunk_id', '?')} | page {page}]\n{ch.get('content', '')}")
        if lang == "en":
            system_prompt = (
                "You are the official RAG AI assistant of DSIN (Information Systems and Digital Directorate) "
                "at Université Paris 8. Answer clearly, accurately, and concisely in English ONLY from the "
                "provided sources. Cite your sources as [Source 1], [Source 2]. If the information is not "
                "in the sources, state it clearly without inventing anything."
            )
            user_prompt = f"Question: {query}\n\nDocumentary sources:\n" + "\n\n".join(context_blocks)
        else:
            system_prompt = (
                "Tu es l'assistant IA RAG officiel de la DSIN (Direction des Systèmes d'Information et du Numérique) "
                "de l'Université Paris 8. Réponds en français de manière claire, précise et concise UNIQUEMENT à partir "
                "des sources fournies. Cite tes sources sous la forme [Source 1], [Source 2]. Si l'information n'est pas "
                "dans les sources, indique-le clairement sans rien inventer."
            )
            user_prompt = f"Question : {query}\n\nSources documentaires :\n" + "\n\n".join(context_blocks)
        headers = {"Content-Type": "application/json"}
        if self.llm_key:
            headers["Authorization"] = f"Bearer {self.llm_key}"
        resp = requests.post(
            self.llm_url,
            headers=headers,
            json={
                "model": self.llm_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.1,
            },
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    @staticmethod
    def _suggest_followups(query: str, enriched_sources: list[dict[str, Any]], abstained: bool = False, lang: str = "fr") -> list[str]:
        if lang == "en":
            if abstained:
                return [
                    "What are the steps for administrative registration at Paris 8?",
                    "What are the university library opening hours?",
                    "How can I contact the Paris 8 student digital helpdesk?",
                ]
            combined = " ".join(s["content"].lower() for s in enriched_sources[:3])
            suggestions = []
            if "cvec" in combined or "inscription" in combined:
                suggestions.append("Who is exempt from the CVEC at Paris 8?")
            if "bibliothèque" in combined or "prêt" in combined or "livre" in combined:
                suggestions.append("How many books can be borrowed and for how long?")
            if "bourse" in combined or "crous" in combined:
                suggestions.append("What financial aid and scholarships are available?")
            if "sport" in combined or "suaps" in combined:
                suggestions.append("How do I register for sports activities (SUAPS)?")
            if not suggestions:
                suggestions = [
                    "How do I activate my Paris 8 digital account (e-P8)?",
                    "What are the university library opening hours?",
                ]
            return [s for s in suggestions if s.lower() != query.lower()][:3]
        if abstained:
            return [
                "Quelles sont les étapes de l'inscription administrative à Paris 8 ?",
                "Quels sont les horaires d'ouverture de la bibliothèque universitaire ?",
                "Comment contacter l'assistance étudiante numérique de Paris 8 ?",
            ]
        combined = " ".join(s["content"].lower() for s in enriched_sources[:3])
        suggestions = []
        if "cvec" in combined or "inscription" in combined:
            suggestions.append("Qui est exonéré de la CVEC à Paris 8 ?")
        if "bibliothèque" in combined or "prêt" in combined or "livre" in combined:
            suggestions.append("Combien de livres peut-on emprunter et pour combien de temps ?")
        if "bourse" in combined or "crous" in combined:
            suggestions.append("Quelles sont les aides financières et bourses disponibles ?")
        if "sport" in combined or "suaps" in combined:
            suggestions.append("Comment s'inscrire aux activités sportives (SUAPS) ?")
        if not suggestions:
            suggestions = [
                "Comment activer son compte numérique Paris 8 (e-P8) ?",
                "Quels sont les horaires de la bibliothèque universitaire ?",
            ]
        return [s for s in suggestions if s.lower() != query.lower()][:3]

    @staticmethod
    def _handle_conversational_intent(query: str, endpoint_name: str, lang: str = "fr") -> dict[str, Any] | None:
        """Répond naturellement aux salutations, remerciements et demandes d'aide sans déclencher d'abstention."""
        norm = re.sub(r"[!?.,;:'\"()]+", " ", query.lower()).strip()
        norm = re.sub(r"\s+", " ", norm)

        greetings = {
            "bonjour", "bonsoir", "salut", "coucou", "hello", "hi", "hey", "yo",
            "bonjour tout le monde", "bonjour a tous", "bonjour à tous",
        }
        thanks = {
            "merci", "merci beaucoup", "merci bien", "super merci", "parfait merci",
            "thanks", "thank you", "au revoir", "a bientot", "à bientôt", "bye", "bonne journee", "bonne journée",
        }
        identity = {
            "qui es tu", "qui es-tu", "tu es qui", "c est quoi", "que fais tu",
            "que peux tu faire", "aide", "help", "who are you", "what can you do",
        }

        answer_fr = answer_en = None
        followups_fr = [
            "Quelles sont les étapes de l'inscription administrative à Paris 8 ?",
            "Qui est exonéré de la CVEC ?",
            "Quels sont les horaires d'ouverture de la bibliothèque universitaire ?",
        ]
        followups_en = [
            "What are the steps for administrative registration at Paris 8?",
            "Who is exempt from the CVEC at Paris 8?",
            "What are the university library opening hours?",
        ]

        if norm in greetings:
            answer_fr = (
                "Bonjour ! Je suis l'assistant RAG de l'**Université Paris 8 (DSIN)**.\n\n"
                "Posez-moi vos questions sur le **Guide de l'étudiant 2026–2027** "
                "(inscription administrative, CVEC, bibliothèque universitaire, bourses CROUS, sport/SUAPS, vie de campus…)."
            )
            answer_en = (
                "Hello! I am the **Université Paris 8 (DSIN)** RAG assistant.\n\n"
                "Ask me any question about the **2026–2027 Student Guide** "
                "(administrative registration, CVEC, university library, CROUS scholarships, sports/SUAPS, campus life…)."
            )
        elif norm in thanks:
            answer_fr = (
                "Avec plaisir ! N'hésitez pas si vous avez d'autres questions sur le **Guide de l'étudiant 2026–2027** de Paris 8."
            )
            answer_en = (
                "You're welcome! Feel free to ask if you have any other questions about the Paris 8 **2026–2027 Student Guide**."
            )
        elif norm in identity:
            answer_fr = (
                "Je suis l'assistant documentaire de l'**Université Paris 8 (DSIN)**, propulsé par **DeepFlow**.\n\n"
                "Je recherche les passages les plus pertinents dans le **Guide de l'étudiant 2026–2027** "
                "et vous affiche une réponse sourcée avec les numéros de pages et aperçus du PDF."
            )
            answer_en = (
                "I am the **Université Paris 8 (DSIN)** document assistant, powered by **DeepFlow**.\n\n"
                "I search the most relevant passages in the **2026–2027 Student Guide** "
                "and provide sourced answers with page numbers and PDF previews."
            )
        else:
            return None

        ans = answer_en if lang == "en" else answer_fr
        fups = followups_en if lang == "en" else followups_fr
        gen_mode = "Conversational greeting" if lang == "en" else "Accueil conversationnel"
        return {
            "query": query.strip(),
            "lang": lang,
            "endpoint": endpoint_name,
            "method": "conversational",
            "latency_ms": 0.0,
            "abstained": False,
            "fallback_used": False,
            "fallback_reason": None,
            "generation_mode": gen_mode,
            "answer_md": ans,
            "answer_md_by_lang": {"fr": answer_fr, "en": answer_en},
            "followups_by_lang": {"fr": followups_fr, "en": followups_en},
            "generation_mode_by_lang": {"fr": "Accueil conversationnel", "en": "Conversational greeting"},
            "enriched_sources": [],
            "useful_links": [],
            "visuals": [],
            "followups": fups,
        }

    @staticmethod
    def _strip_conversational_prefix(query: str) -> str:
        """Retire une salutation initiale ('Bonjour, ...') avant la recherche DeepFlow."""
        cleaned = re.sub(
            r"^(bonjour|bonsoir|salut|coucou|hello|hi|hey)\b[\s,!.:;-]*",
            "",
            query.strip(),
            flags=re.I,
        ).strip()
        return cleaned if len(cleaned) >= 4 else query.strip()

    def ask(
        self,
        query: str,
        endpoint_name: str | None = None,
        top_k: int = 5,
        abstention_threshold: float = 0.08,
        include_visuals: bool = True,
        allow_local_fallback: bool = True,
        lang: str = "fr",
    ) -> dict[str, Any]:
        if not query or not query.strip():
            raise ValueError("Veuillez saisir une question non vide.")
        if endpoint_name is None:
            endpoint_name = next(iter(self.endpoints))

        conv_resp = self._handle_conversational_intent(query.strip(), endpoint_name, lang=lang)
        if conv_resp is not None:
            return conv_resp

        search_query = self._strip_conversational_prefix(query.strip())
        ep_cfg = self.endpoints[endpoint_name]
        has_rerank = bool(ep_cfg.get("has_rerank"))

        fallback_used = False
        fallback_reason = None
        try:
            ret = call_deepflow_endpoint(search_query, ep_cfg)
        except Exception as exc:
            if not allow_local_fallback:
                raise
            fallback_used = True
            fallback_reason = str(exc)
            ret = self._local_pdf_fallback(search_query, top_k=top_k)

        chunks = ret["chunks"][:top_k]
        abstained = False
        top_rerank = chunks[0].get("rerank_score") if chunks else None

        resolved_pages_map = {
            idx: self._resolve_page_number(ch)
            for idx, ch in enumerate(chunks, start=1)
        }

        if not chunks:
            abstained = True
            if lang == "en":
                answer_md = (
                    "**Information not found in the indexed documentation.**\n\n"
                    "No relevant passage was returned for this question."
                )
                gen_mode = "Abstention (no passage)"
            else:
                answer_md = (
                    "**Information non trouvée dans la documentation indexée.**\n\n"
                    "Aucun passage pertinent n'a été retourné pour cette question."
                )
                gen_mode = "Abstention (aucun passage)"
        elif has_rerank and not fallback_used and top_rerank is not None and top_rerank < abstention_threshold:
            abstained = True
            if lang == "en":
                answer_md = (
                    "**Information not found in the indexed documentation.**\n\n"
                    f"The Cross-Encoder relevance score (`rerank_score = {top_rerank:.4f}`) is below "
                    f"the abstention threshold (`{abstention_threshold:.2f}`). To prevent hallucinations, the agent abstains.\n\n"
                    "*DSIN advice: contact the student helpdesk "
                    "(https://apps.univ-paris8.fr/assistance.etudiants) or your academic office.*"
                )
                gen_mode = "Abstention (out of scope)"
            else:
                answer_md = (
                    "**Information non trouvée dans la documentation indexée.**\n\n"
                    f"Le score de pertinence Cross-Encoder (`rerank_score = {top_rerank:.4f}`) est inférieur "
                    f"au seuil d'abstention (`{abstention_threshold:.2f}`). Pour éviter toute hallucination, l'agent s'abstient.\n\n"
                    "*Conseil DSIN : contactez le guichet d'assistance étudiante "
                    "(https://apps.univ-paris8.fr/assistance.etudiants) ou votre secrétariat pédagogique.*"
                )
                gen_mode = "Abstention (hors périmètre)"
        elif self.llm_url:
            answer_md = self._llm_synthesis(query.strip(), chunks, lang=lang)
            gen_mode = f"LLM ({self.llm_model})"
        else:
            answer_md, _ = self._smart_extractive_synthesis(
                search_query,
                chunks,
                has_rerank=has_rerank,
                resolved_pages=resolved_pages_map,
            )
            if lang == "en":
                answer_md = translate_text(answer_md, target_lang="en", source_lang="fr")
                gen_mode = "DSIN contextual synthesis (standalone)"
            else:
                gen_mode = "Synthèse contextuelle DSIN (autonome)"

        enriched_sources = []
        useful_links = []
        seen_hrefs: set[str] = set()

        for label, href in self._extract_links_from_text(answer_md):
            if href not in seen_hrefs:
                seen_hrefs.add(href)
                useful_links.append({"label": label, "href": href})

        for idx, ch in enumerate(chunks, start=1):
            meta = ch.get("metadata", {})
            src_file = meta.get("source", ch.get("source_file", "guide_etudiant_2026-2027.pdf"))
            resolved_page = resolved_pages_map.get(idx)
            raw_content = self._clean_pdf_text(ch.get("content", ""))

            for label, href in self._extract_links_from_text(raw_content):
                if href not in seen_hrefs:
                    seen_hrefs.add(href)
                    useful_links.append({"label": label, "href": href})

            enriched_sources.append({
                "rank": idx,
                "chunk_id": meta.get("chunk_id", "?"),
                "src_file": src_file,
                "resolved_page": resolved_page,
                "score": ch.get("score"),
                "rerank_score": ch.get("rerank_score"),
                "content": raw_content,
            })

        visuals = [] if (abstained or not include_visuals) else self._extract_visuals(query.strip(), enriched_sources, max_visuals=2)
        followups = self._suggest_followups(query.strip(), enriched_sources, abstained=abstained, lang=lang)

        return {
            "query": query.strip(),
            "lang": lang,
            "endpoint": endpoint_name,
            "method": ret["method"],
            "latency_ms": ret["latency_ms"],
            "abstained": abstained,
            "fallback_used": fallback_used,
            "fallback_reason": fallback_reason,
            "generation_mode": gen_mode,
            "answer_md": answer_md,
            "answer_md_by_lang": {lang: answer_md},
            "followups_by_lang": {lang: followups},
            "generation_mode_by_lang": {lang: gen_mode},
            "enriched_sources": enriched_sources,
            "useful_links": useful_links,
            "visuals": visuals,
            "followups": followups,
        }
