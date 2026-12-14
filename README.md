# Projet DeepFlow — Axe 1 : Évaluation expérimentale du Retrieval RAG & Démonstrateur POC

> **Master 2 I2A — Université Paris 8 (2026–2027)**  
> **Étudiant :** ANTON NELCON Steve  
> **Partenaire :** DSIN — Université Paris 8 (Sanghun BANG)  
> **Corpus :** `document/guide_etudiant_2026-2027.pdf` (Guide de l'étudiant 2026–2027)

---

## Présentation du projet

Ce dépôt regroupe l'ensemble des travaux réalisés dans le cadre de **l'Axe 1 du Projet DeepFlow** : la conception, l'évaluation expérimentale rigoureuse et la mise en production d'un **assistant conversationnel d'information et d'orientation universitaire** pour la DSIN de l'Université Paris 8.

L'étude compare systématiquement **12 configurations de retrieval** (2 parseurs × 2 modèles d'embeddings × 3 modes de recherche) + **1 configuration bonus avec Reranking** (`BAAI/bge-reranker-v2-m3`) sur un jeu de vérité terrain annoté à 100 %, et aboutit à un **démonstrateur web Streamlit** prêt pour la passation vers l'Axe 3.

---

## Architecture du projet

```mermaid
flowchart LR
    A["Corpus PDF<br/>guide_etudiant_2026-2027.pdf"] --> B["Ingestion DeepFlow<br/>Docling (619 chunks)<br/>Recursive (181 chunks + extract_plain_text)"]
    B --> C["Indexation PGVector<br/>4 bases vectorielles<br/>MiniLM-L6-v2 vs BGE-M3"]
    C --> D["Retrieval & Reranking<br/>Dense / Sparse / Hybrid<br/>+ BGE-Reranker-v2-M3"]
    D --> E["API Endpoints SSE<br/>/chat + X-API-Key"]
    E --> F["POC Streamlit<br/>Interface/app.py & rag_engine.py"]
    E --> G["Agent Notebook<br/>notebook/agent_rag_dsin_paris8.ipynb"]
```

### Arborescence du dépôt

```text
ProjetDeepFlow/
├── Interface/                         # Application Streamlit (POC Assistant RAG DSIN)
│   ├── app.py                         # Interface web (Clair/Sombre, FR/EN, aperçus PDF, suivi)
│   ├── rag_engine.py                  # Client SSE DeepFlow, synthèse, hors-corpus & pymupdf
│   ├── lancer_interface.bat           # Lanceur Windows sans invite Email
│   ├── requirements.txt               # Dépendances Python
│   └── README.md                      # Guide de lancement de l'interface
├── notebook/                          # Notebooks Jupyter & Agent interactif
│   ├── axe1_Steve.ipynb               # Notebook d'évaluation complet (10 graphiques intégrés)
│   ├── axe1_Steve.html                # Export HTML autonome (lisible sans Jupyter)
│   └── agent_rag_dsin_paris8.ipynb    # Agent IA RAG DSIN Paris 8 (interface ipywidgets)
├── document/                          # Livrables PDF, corpus et support de soutenance
│   ├── Soutenance_ANTONNELCON_Steve.pdf # Présentation de soutenance (53 slides + annexes)
│   ├── Livrable1_ANTONNELCON_Steve.pdf .. Livrable5_ANTONNELCON_Steve.pdf
│   ├── cahier_des_charges_axe1_Steve.pdf
│   └── guide_etudiant_2026-2027.pdf   # Corpus officiel Université Paris 8
├── json/                              # Jeu de test, vérité terrain et qrels
│   ├── questions.json                 # 10 questions fixes (Q001–Q010)
│   ├── ground_truth_axe1.json         # Extraits exacts, pages PDF et réponses de référence
│   └── qrels_*.json (x4)              # Annotations vérifiées sur 100 % des chunks
├── axe1_final_results/                # 120 + 10 runs JSON bruts, CSV comparatifs & 10 figures PNG
├── md/                                # Documentation détaillée & référentiel API
│   ├── README.md
│   ├── explication.md
│   └── test_configurations.md
├── images/                            # 12 configs + 7 exécutions + 9 captures de l'interface Streamlit
└── screenshots/                       # 6 captures globales de la plateforme DeepFlow
```

---

## Résultats clés du benchmark (Axe 1)

| Indicateur / Vérification | Résultat observé |
| :--- | :--- |
| **Meilleure configuration (protocole 12 configs)** | **`recursive_bge-m3_hybrid`** — 1re sur tous les indicateurs : `nDCG@10 = 0.7880`, `Recall@10 = 0.9444`, `MRR@10 = 0.7568`, `HitRate@10 = 1.0000`, `Precision@10 = 0.1333` (`1196 ms`) |
| **Meilleur compromis rapidité / qualité** | **`recursive_bge-m3_sparse`** (`nDCG@10 = 0.7628`, `Recall@10 = 0.9074`, `HitRate@10 = 1.0000`, `932 ms`) |
| **Validation statistique (`BGE-M3` vs `MiniLM`)** | Test de Wilcoxon apparié : `W = 351.0`, `p = 3.72e-04` (`p < 0.001`), gain moyen `+0.2328` de `nDCG@10` |
| **Robustesse des qrels (stricts vs étendus)** | Corrélation de Spearman `rho = 1.0000` (`p = 1.33e-79`) — classement strictement invariant |
| **13e config bonus (`+ BGE-Reranker-v2-M3`)** | **`nDCG@10 = 0.8776`** (`+0.090`), **`MRR@10 = 0.8889`** (`+0.132`), question hors-corpus `Q010` calibrée à `0.0631` (`6444 ms` sur CPU) |

### Graphiques comparatifs (`axe1_final_results/`)

| Comparaison globale des 12 configurations | Impact du Reranking (`13e config bonus`) |
| :---: | :---: |
| ![Scores et latence des 12 configurations](axe1_final_results/fig2_12_configs_scores_latency.png) | ![Comparaison avec et sans Rerank](axe1_final_results/fig6_bonus_rerank_comparison.png) |

| Front de Pareto Qualité / Latence | Profils individuels des 12 configurations |
| :---: | :---: |
| ![Front de Pareto](axe1_final_results/fig7_pareto_quality_latency.png) | ![Profils individuels](axe1_final_results/fig10_12_configs_individual_profiles.png) |

---

## Captures de la plateforme DeepFlow (`screenshots/`)

| Bases de connaissances PGVector (4 index actifs) | Pipeline d'alimentation Recursive nettoyé |
| :---: | :---: |
| ![Bases de connaissances](screenshots/01_bases_connaissances.png) | ![Pipeline Recursive](screenshots/02_pipeline_alimentation_recursive.png) |

| Workflow gagnant (`recursive_bge-m3_hybrid`) | Workflow Bonus + Rerank (`BGE-Reranker-v2-M3`) |
| :---: | :---: |
| ![Workflow meilleure config](screenshots/04_workflow_meilleure_config.png) | ![Workflow Bonus Rerank](screenshots/05_workflow_bonus_rerank.png) |

| Endpoints SSE publiés & clés `X-API-Key` | Exécution réussie du pipeline Bonus Rerank |
| :---: | :---: |
| ![Endpoints publiés](screenshots/06_endpoints_publies.png) | ![Exécution Bonus Rerank](images/execution_05_bonus_rerank.png) |

---

## Démonstrateur POC Streamlit (`Interface/`)

L'application Streamlit (`Interface/app.py` + `Interface/rag_engine.py`) consomme directement les endpoints SSE DeepFlow et propose :
- Sélection parmi les **4 workflows validés** (`recursive_bge-m3_hybrid + Rerank`, `recursive_bge-m3_hybrid`, `recursive_bge-m3_sparse`, `docling_bge-m3_hybrid`)
- Réglage de `top_k` et du seuil d'abstention hors-corpus (`rerank_score`)
- **Mode Clair / Sombre** et interface bilingue **FR / EN**
- **Aperçus visuels PDF** (`pymupdf`) avec résolution automatique de la page du guide étudiant et surlignage des termes
- Mode secours local si le serveur DeepFlow est hors ligne

### Aperçus de l'interface

| Accueil & Thème Clair | Réponse sourcée & Aperçu PDF |
| :---: | :---: |
| ![Interface Streamlit 1](images/01_Interface.png) | ![Interface Streamlit 2](images/02_Interface.png) |

| Mode Sombre & Détails des sources | Version Anglaise (EN) & Contrôles |
| :---: | :---: |
| ![Interface Streamlit 3](images/03_Interface.png) | ![Interface Streamlit EN](images/0401_Interface.png) |

### Lancement rapide en local

```powershell
pip install -r Interface/requirements.txt
python -m streamlit run Interface/app.py
```

Ou sous Windows via le lanceur dédié :

```powershell
.\Interface\lancer_interface.bat
```

Ouvrir ensuite `http://localhost:8501` dans le navigateur.

---

## Documentation, Livrables & Soutenance

- **Soutenance (53 slides avec architecture et annexes)** : [document/Soutenance_ANTONNELCON_Steve.pdf](document/Soutenance_ANTONNELCON_Steve.pdf)
- **Cahier des charges technique** : [document/cahier_des_charges_axe1_Steve.pdf](document/cahier_des_charges_axe1_Steve.pdf)
- **Livrables 1 à 5** : `document/Livrable1_ANTONNELCON_Steve.pdf` à `document/Livrable5_ANTONNELCON_Steve.pdf`
- **Notebook d'analyse (interactif & HTML)** : [notebook/axe1_Steve.ipynb](notebook/axe1_Steve.ipynb) · [notebook/axe1_Steve.html](notebook/axe1_Steve.html)
- **Agent conversationnel Jupyter (`ipywidgets`)** : [notebook/agent_rag_dsin_paris8.ipynb](notebook/agent_rag_dsin_paris8.ipynb)
- **Méthodologie & référentiel des endpoints** : [md/explication.md](md/explication.md) · [md/test_configurations.md](md/test_configurations.md)
