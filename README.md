# Projet DeepFlow — Axe 1 : Assistant conversationnel d'information et d'orientation universitaire

> **Université Paris 8 (Vincennes – Saint-Denis) • Master 2 I2A • Soutenance 2026–2027**  
> **Étudiant :** ANTON NELCON Steve  
> **Partenaire :** DSIN — Université Paris 8 (Sanghun BANG)  
> **Corpus :** [`document/guide_etudiant_2026-2027.pdf`](document/guide_etudiant_2026-2027.pdf)

---

## Sommaire

1. [Introduction, Contexte & Problématique](#1-introduction-contexte--problématique)
2. [Architecture globale & Répartition des 4 Axes](#2-architecture-globale--répartition-des-4-axes)
3. [Benchmark & Résultats clés (12 + 1 configurations)](#3-benchmark--résultats-clés-12--1-configurations)
4. [Démonstrateur POC Streamlit (`Interface/`)](#4-démonstrateur-poc-streamlit-interface)
5. [Livrables du projet](#5-livrables-du-projet)
6. [Captures de la plateforme DeepFlow](#6-captures-de-la-plateforme-deepflow)

---

## 1. Introduction, Contexte & Problématique

### Contexte DSIN & Université Paris 8
- **L'Université Paris 8 (Vincennes – Saint-Denis)** est une université publique francilienne accueillant **plus de 22 000 étudiants** (Licences, Masters, Doctorats, étudiants internationaux) avec une forte diversité de démarches administratives (inscriptions, CVEC, bourses CROUS, BU, accessibilité PMR, sport SUAPS).
- **Besoin de la DSIN** (Direction du Système d'Information et du Numérique, resp. **Sanghun BANG**) : réduire la charge d'orientation et moderniser l'accès à l'information universitaire.
- **Corpus de référence** : [`guide_etudiant_2026-2027.pdf`](document/guide_etudiant_2026-2027.pdf) (plus de **100 pages denses**), où la recherche classique par mots-clés reste insuffisante.

### Objectif du projet
Concevoir un **assistant conversationnel RAG fiable et sourcé** capable de répondre en langage naturel en citant les pages exactes du guide.  
L'**Axe 1** joue un rôle critique : si le module de *Retrieval* ne remonte pas les bons passages dans le Top-10, la génération (Axe 3) produira des réponses incomplètes ou des hallucinations.

### Problématique de l'Axe 1
> *« Comment configurer le découpage (`Docling` vs `Recursive`), l'embedding (`MiniLM` vs `BGE-M3`), la recherche (`Sparse`, `Dense`, `Hybrid`) et le réordonnancement sur un corpus administratif francophone afin de maximiser la pertinence Top-10 tout en maîtrisant la latence et les questions hors-corpus ? »*

---

## 2. Architecture globale & Répartition des 4 Axes

### Répartition des 4 Axes du projet
- **Axe 1 (ANTON NELCON Steve)** : Optimisation des embeddings, du retrieval RAG sur DeepFlow & Démonstrateur POC.
- **Axe 2** : Orchestration agentique et routage intelligent.
- **Axe 3** : Fiabilité des réponses et prévention des hallucinations.
- **Axe 4** : Mémoire conversationnelle et évaluation continue.

### Pipeline technique (Architecture en 4 étages)

```mermaid
flowchart LR
    A["1. Corpus & Vérité Terrain<br/>guide_etudiant_2026-2027.pdf<br/>10 questions (Q001–Q010)"] --> B["2. Ingestion DeepFlow<br/>Docling (619 chunks)<br/>Recursive (181 chunks + extract_plain_text)"]
    B --> C["3. Indexation PGVector<br/>4 bases vectorielles isolées<br/>MiniLM-L6-v2 vs BGE-M3"]
    C --> D["4. Retrieval & Reranking<br/>12 + 1 Workflows SSE<br/>+ BGE-Reranker-v2-M3"]
    D --> E["5. Applications Clientes<br/>POC Streamlit (Interface/app.py)<br/>Agent Notebook (ipywidgets)"]
```

### Arborescence du dépôt `ProjetDeepFlow/`

```text
ProjetDeepFlow/
├── Interface/                         # Application Streamlit (POC Assistant RAG DSIN)
│   ├── app.py                         # Interface web (Clair/Sombre, FR/EN, aperçus PDF, suivi)
│   ├── rag_engine.py                  # Client SSE DeepFlow, synthèse, hors-corpus & pymupdf
│   ├── lancer_interface.bat           # Lanceur Windows sans invite Email
│   ├── requirements.txt               # Dépendances Python
│   └── README.md                      # Guide de lancement de l'interface
├── notebook/                          # Notebooks Jupyter & Agent interactif
│   ├── axe1_Steve.ipynb               # Notebook principal d'évaluation (10 graphiques intégrés)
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

## 3. Benchmark & Résultats clés (12 + 1 configurations)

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

## 4. Démonstrateur POC Streamlit (`Interface/`)

L'application Streamlit ([`Interface/app.py`](Interface/app.py) + [`Interface/rag_engine.py`](Interface/rag_engine.py)) consomme directement les endpoints SSE DeepFlow et propose :
- Sélection parmi les **4 workflows validés** (`recursive_bge-m3_hybrid + Rerank`, `recursive_bge-m3_hybrid`, `recursive_bge-m3_sparse`, `docling_bge-m3_hybrid`)
- Réglage de `top_k` et du seuil d'abstention hors-corpus (`rerank_score` à `0.15`)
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

---

## 5. Livrables du projet

| Livrable | Fichier / Lien | Description |
| :--- | :--- | :--- |
| **Notebook principal (Axe 1)** | [**`notebook/axe1_Steve.ipynb`**](notebook/axe1_Steve.ipynb) | Notebook complété et exécuté : benchmark des 12 + 1 configs, 10 graphiques, tests statistiques (Wilcoxon, Spearman) et analyse argumentée |
| **Export HTML du Notebook** | [`notebook/axe1_Steve.html`](notebook/axe1_Steve.html) | Version autonome consultable directement dans un navigateur |
| **Agent IA RAG DSIN Paris 8** | [`notebook/agent_rag_dsin_paris8.ipynb`](notebook/agent_rag_dsin_paris8.ipynb) | Interface interactive `ipywidgets` (clair/sombre, aperçus PDF, suivi) |
| **Support de soutenance (53 slides)** | [`document/Soutenance_ANTONNELCON_Steve.pdf`](document/Soutenance_ANTONNELCON_Steve.pdf) | Présentation complète (8 parties, architecture, résultats, passation Axe 3 et 6 annexes) |
| **Cahier des charges technique** | [`document/cahier_des_charges_axe1_Steve.pdf`](document/cahier_des_charges_axe1_Steve.pdf) | Dossier technique complet avec architecture, 10 graphiques et preuves d'exécution |
| **Livrables officiels 1 à 5** | [`document/Livrable1_ANTONNELCON_Steve.pdf`](document/Livrable1_ANTONNELCON_Steve.pdf) · [`Livrable2`](document/Livrable2_ANTONNELCON_Steve.pdf) · [`Livrable3`](document/Livrable3_ANTONNELCON_Steve.pdf) · [`Livrable4`](document/Livrable4_ANTONNELCON_Steve.pdf) · [`Livrable5`](document/Livrable5_ANTONNELCON_Steve.pdf) | Les 5 livrables officiels du projet DeepFlow |
| **Démonstrateur Streamlit** | [`Interface/app.py`](Interface/app.py) · [`Interface/rag_engine.py`](Interface/rag_engine.py) | Application web POC prête pour la passation vers l'Axe 3 |
| **Documentation & API** | [`md/explication.md`](md/explication.md) · [`md/test_configurations.md`](md/test_configurations.md) | Méthodologie détaillée et référentiel des endpoints SSE |

---

## 6. Captures de la plateforme DeepFlow

| Bases de connaissances PGVector (4 index actifs) | Pipeline d'alimentation Recursive nettoyé |
| :---: | :---: |
| ![Bases de connaissances](screenshots/01_bases_connaissances.png) | ![Pipeline Recursive](screenshots/02_pipeline_alimentation_recursive.png) |

| Workflow gagnant (`recursive_bge-m3_hybrid`) | Workflow Bonus + Rerank (`BGE-Reranker-v2-M3`) |
| :---: | :---: |
| ![Workflow meilleure config](screenshots/04_workflow_meilleure_config.png) | ![Workflow Bonus Rerank](screenshots/05_workflow_bonus_rerank.png) |

| Endpoints SSE publiés & clés `X-API-Key` | Exécution réussie du pipeline Bonus Rerank |
| :---: | :---: |
| ![Endpoints publiés](screenshots/06_endpoints_publies.png) | ![Exécution Bonus Rerank](images/execution_05_bonus_rerank.png) |
