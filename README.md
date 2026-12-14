# Projet DeepFlow — Axe 1 : Assistant conversationnel d'information et d'orientation universitaire

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-POC_Web-FF4B4B?logo=streamlit&logoColor=white)
![DeepFlow](https://img.shields.io/badge/DeepFlow-PGVector_%26_SSE-800020)
![Embeddings](https://img.shields.io/badge/Embeddings-BGE--M3_%7C_MiniLM-16A34A)
![Université Paris 8](https://img.shields.io/badge/Université_Paris_8-Master_2_I2A-800020)

> **Université Paris 8 (Vincennes – Saint-Denis) • Master 2 I2A • Soutenance 2026–2027**  
> **Étudiant :** ANTON NELCON Steve  
> **Partenaire :** DSIN — Université Paris 8 (Sanghun BANG)  
> **Corpus :** [`document/guide_etudiant_2026-2027.pdf`](document/guide_etudiant_2026-2027.pdf)

---

## Sommaire

1. [Introduction, Contexte & Problématique](#1-introduction-contexte--problématique)
2. [Architecture globale & Répartition des 4 Axes](#2-architecture-globale--répartition-des-4-axes)
3. [Méthodologie en 8 étapes & Benchmark (12 + 1 configs)](#3-méthodologie-en-8-étapes--benchmark-12--1-configs)
   - [Tableau comparatif complet (12 + 1 configurations)](#tableau-comparatif-complet-12--1-configurations)
   - [Difficultés rencontrées & Solutions apportées](#difficultés-rencontrées--solutions-apportées)
   - [Les 5 questions du jury (Soutenance)](#les-5-questions-du-jury-soutenance)
4. [Démonstrateur POC Streamlit & Agent Jupyter](#4-démonstrateur-poc-streamlit--agent-jupyter)
5. [Passation vers l'Axe 3 (Contrat d'intégration)](#5-passation-vers-laxe-3-contrat-dintégration)
6. [Livrables du projet](#6-livrables-du-projet)
7. [Captures de la plateforme DeepFlow](#7-captures-de-la-plateforme-deepflow)
8. [Conclusion, Perspectives & Remerciements](#8-conclusion-perspectives--remerciements)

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
│   ├── Soutenance_ANTONNELCON_Steve.pdf # Présentation de soutenance (54 slides + annexes)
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

## 3. Méthodologie en 8 étapes & Benchmark (12 + 1 configs)

Pour garantir une démarche rigoureuse et reproductible, l'ensemble des travaux de l'Axe 1 a été découpé en **8 étapes séquentielles** :

| Étape | Titre | Récapitulatif & Livrable associé |
| :---: | :--- | :--- |
| **1 / 8** | **Préparation des 10 questions** | Jeu de test fixe (`Q001`–`Q010`) : 7 factuelles, 2 multi-contextes, 1 hors-corpus (`Q010`) — [`json/questions.json`](json/questions.json) |
| **2 / 8** | **Constitution de la vérité terrain** | Annotation manuelle du PDF original : **17 extraits sourcés** avec pages exactes et pertinence graduée (`2` exact, `1` partiel, `Q010` = `[]`) — [`json/ground_truth_axe1.json`](json/ground_truth_axe1.json) |
| **3 / 8** | **4 bases d'indexation & Protocole commun** | 4 bases PGVector isolées (`Docling` 619 chunks vs `Recursive` 181 chunks × `all-MiniLM-L6-v2` 384d vs `BAAI/bge-m3` 1024d), `top_k = 10` |
| **4 / 8** | **12 Workflows SSE & Diagnostic Q001** | Matrice `2 × 2 × 3` (Hybrid, Dense, Sparse) publiée sur DeepFlow et interrogée via client Python SSE (`call_deepflow()`) |
| **5 / 8** | **Construction & audit des 4 Qrels** | Audit manuel sur **100 % des 800 chunks** (`619` Docling + `181` Recursive) — `4 × json/qrels_*.json`, fonction `evaluate_retrieval()` |
| **6 / 8** | **Exécution du benchmark automatisé** | **120 appels** (12 configs × 10 Q) + **10 appels** bonus Rerank (`100 % HTTP 200`), sauvegardés dans [`axe1_final_results/`](axe1_final_results/) |
| **7 / 8** | **Comparaison finale des 12 configs** | Analyse des effets isolés (Chunking, Embedding, Mode) et classement final : **#1 `recursive_bge-m3_hybrid`** (`nDCG@10 = 0.7880`) |
| **8 / 8** | **Analyses avancées, Bonus Rerank & Bilan** | Tests statistiques (Wilcoxon `p = 3.72e-04`, Spearman `rho = 1.0000`), Pareto Qualité/Latence et **13e config `+ BGE-Reranker-v2-M3`** (`nDCG@10 = 0.8776`) |

### Détail Étape 1 — Les 10 questions choisies (`json/questions.json`)

| ID | Type | Question (`query`) |
| :---: | :--- | :--- |
| **Q001** | `multi-contextes` | Quelles sont les étapes de l'inscription administrative à Paris 8 (candidature, CVEC, paiement, carte d'étudiant) ? |
| **Q002** | `factuelle` | Peut-on payer ses droits d'inscription en plusieurs fois, et jusqu'à quand ? |
| **Q003** | `factuelle` | Qui est exonéré de la CVEC ? |
| **Q004** | `factuelle` | Combien de livres peut-on emprunter à la BU et pour combien de temps ? |
| **Q005** | `factuelle` | Quels sont les horaires d'ouverture du CROUS sur le campus de Paris 8 ? |
| **Q006** | `factuelle` | Quelles sont les conditions d'âge pour une première bourse sur critères sociaux ? |
| **Q007** | `multi-contextes` | Que peut faire un étudiant à mobilité réduite pour signaler un problème d'accessibilité sur le campus ou se faire accompagner ? |
| **Q008** | `factuelle` | Quelle démarche et quelles dates pour un étudiant étranger hors Espace économique européen qui s'inscrit pour la première fois en licence ? |
| **Q009** | `factuelle` | Quel service de l'université propose des activités sportives gratuites aux étudiants, et lesquelles ? |
| **Q010** | `sans_reponse` *(piège hors-corpus)* | Quel est le taux de réussite en première année de licence ? |

### Résultats principaux du benchmark (`axe1_final_results/`)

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

### Tableau comparatif complet (12 + 1 configurations)

Résultats mesurés sur les **9 questions avec réponse** (`Q001`–`Q009`, `top_k = 10`, issues de [`axe1_final_results/comparison.csv`](axe1_final_results/comparison.csv)) :

| Rang | Configuration | `nDCG@10` | `Recall@10` | `MRR@10` | `HitRate@10` | `Precision@10` | Latence moy. |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bonus** | **`recursive_bge-m3_hybrid + Rerank`** | **`0.8776`** | `0.9444` | **`0.8889`** | **`1.0000`** | `—` | `6 444 ms` *(CPU)* |
| **1** | **`recursive_bge-m3_hybrid`** | **`0.7880`** | **`0.9444`** | **`0.7568`** | **`1.0000`** | **`0.1333`** | `1 196 ms` |
| **2** | **`recursive_bge-m3_sparse`** | `0.7628` | `0.9074` | `0.7444` | `1.0000` | `0.1222` | **`932 ms`** |
| **3** | `recursive_minilm_sparse` | `0.7628` | `0.9074` | `0.7444` | `1.0000` | `0.1222` | `958 ms` |
| **4** | `recursive_bge-m3_dense` | `0.7410` | `0.9074` | `0.7454` | `1.0000` | `0.1222` | `982 ms` |
| **5** | `docling_minilm_sparse` | `0.6987` | `0.7778` | `0.7444` | `0.8889` | `0.1111` | `1 081 ms` |
| **6** | `docling_bge-m3_sparse` | `0.6987` | `0.7778` | `0.7444` | `0.8889` | `0.1111` | `945 ms` |
| **7** | `docling_bge-m3_hybrid` | `0.6699` | `0.7778` | `0.6704` | `0.8889` | `0.1111` | `1 057 ms` |
| **8** | `docling_bge-m3_dense` | `0.6506` | `0.8056` | `0.6049` | `0.8889` | `0.1222` | `1 000 ms` |
| **9** | `docling_minilm_hybrid` | `0.6065` | `0.7778` | `0.5807` | `0.8889` | `0.1111` | `1 105 ms` |
| **10** | `recursive_minilm_hybrid` | `0.5282` | `0.7222` | `0.4815` | `0.7778` | `0.1111` | `991 ms` |
| **11** | `docling_minilm_dense` | `0.4824` | `0.6667` | `0.4630` | `0.7778` | `0.0889` | `941 ms` |
| **12** | `recursive_minilm_dense` | `0.3013` | `0.4444` | `0.2815` | `0.4444` | `0.0667` | `914 ms` |

### Difficultés rencontrées & Solutions apportées

| Difficulté technique | Impact observé | Solution mise en place |
| :--- | :--- | :--- |
| **Bruit JSON dans le pipeline Recursive** | Chunks pollués par des métadonnées structurelles | Nettoyage en amont via `extract_plain_text` → **181 chunks propres** |
| **Saturation RAM lors de l'ingestion** | Erreurs / instabilité sur l'indexation `BGE-M3` | Réduction du paramètre `batch_size = 4` dans le nœud Embeddings |
| **Troncature & biais anglophone de `MiniLM`** | Effondrement en Dense (`0.3013` sur 256 tokens) | Passage à `BAAI/bge-m3` (1024d, multilingue, 8 192 tokens) |
| **Latence CPU du Cross-Encoder Rerank** | Temps de réponse `6 444 ms` sur CPU (×5,4) | Mode rapide `Hybrid` sans Rerank (`1 196 ms`) + fenêtre `top_k = 5` pour l'Axe 3 |

### Les 5 questions du jury (Soutenance)

| # | Question du jury | Réponse étayée par les résultats (Axe 1) |
| :---: | :--- | :--- |
| **Q1** | **Pourquoi `BAAI/bge-m3` surpasse-t-il `all-MiniLM-L6-v2` ?** | `BGE-M3` (1024d, multilingue, contexte 8 192 tokens) domine statistiquement `MiniLM` (384d, anglophone, 256 tokens) avec un gain moyen de **`+0.2328` en `nDCG@10`** (Wilcoxon `W = 351.0`, `p = 3.72e-04`) et évite l'effondrement en Recursive Dense (`0.7410` vs `0.3013`). |
| **Q2** | **Pourquoi `Recursive` nettoyé surpasse-t-il `Docling` ?** | Les 4 meilleures configs sont en `Recursive` (181 chunks de ~2 000 car. après nettoyage JSON via `extract_plain_text`). `Docling` (619 chunks de 512 tokens) fragmente les listes et tableaux multi-items, faisant chuter le rappel sur `Q005` (CROUS) à `0.0000` sur 5 configs/6 contre `1.0000` en `Recursive BGE-M3`. |
| **Q3** | **Quel est l'apport du Reranking et quelles sont ses limites ?** | L'ajout du Cross-Encoder `BAAI/bge-reranker-v2-m3` propulse `nDCG@10` de `0.7880` à **`0.8776`** (`+11,4 %`) et `MRR@10` de `0.7568` à **`0.8889`** (`+17,5 %`), tout en isolant `Q010` (`rerank_score = 0.0631`). Limite : latence CPU (`6 444 ms`, ×5,4). |
| **Q4** | **Quelle combinaison recommander selon les 3 critères ?** | 3 optimums de Pareto : **(1) Précision max** : `recursive_bge-m3_hybrid + Rerank` (`0.8776`) ; **(2) Compromis Qualité/Vitesse** : `recursive_bge-m3_hybrid` (`0.7880` en `1 196 ms`) ; **(3) Rapidité** : `recursive_bge-m3_sparse` (`0.7628` en `932 ms`). |
| **Q5** | **Quelle architecture est la plus adaptée à Paris 8 ?** | **`recursive_bge-m3_hybrid`** sur CPU (ou **`+ Rerank`** sur GPU / Top-5 filtré) : couvre à la fois les sigles exacts (`BM25`), le français naturel (`BGE-M3`), les procédures complètes (181 chunks) et le filtrage anti-hallucination (`rerank_score < 0.15`). |

---

## 4. Démonstrateur POC Streamlit & Agent Jupyter

### Interface Web Streamlit (`Interface/`)

L'application Streamlit ([`Interface/app.py`](Interface/app.py) + [`Interface/rag_engine.py`](Interface/rag_engine.py)) consomme directement les endpoints SSE DeepFlow et propose :
- Sélection parmi les **4 workflows validés** (`recursive_bge-m3_hybrid + Rerank`, `recursive_bge-m3_hybrid`, `recursive_bge-m3_sparse`, `docling_bge-m3_hybrid`)
- Réglage de `top_k` et du seuil d'abstention hors-corpus (`rerank_score` à `0.15`)
- **Mode Clair / Sombre** et interface bilingue **FR / EN**
- **Aperçus visuels PDF** (`pymupdf`) avec résolution automatique de la page du guide étudiant et surlignage des termes
- **Mode secours local** si le serveur DeepFlow est hors ligne

### Aperçus de l'interface

| Accueil & Thème Clair | Réponse sourcée & Aperçu PDF |
| :---: | :---: |
| ![Interface Streamlit 1](images/01_Interface.png) | ![Interface Streamlit 2](images/02_Interface.png) |

| Mode Sombre & Détails des sources | Version Anglaise (EN) & Contrôles |
| :---: | :---: |
| ![Interface Streamlit 3](images/03_Interface.png) | ![Interface Streamlit EN](images/0401_Interface.png) |

### Prérequis, lancement & scénario de démo live

```powershell
# 1. Installer les dépendances
pip install -r Interface/requirements.txt

# 2. Lancer l'application Streamlit (http://localhost:8501)
python -m streamlit run Interface/app.py
# Ou sous Windows via le lanceur dédié :
.\Interface\lancer_interface.bat
```

**Scénario de test recommandé (3 clics) :**
1. **Inscription (`Q001`)** → vérifier les sources citées et l'aperçu PDF surligné.
2. **Sigle exact (`Q003` — CVEC)** → comparer les workflows `Hybrid` vs `Sparse`.
3. **Question hors-corpus (`Q010` — Taux de réussite L1)** → vérifier le déclenchement de l'abstention (`rerank_score = 0.0631 < 0.15`).

### Agent interactif Jupyter (`notebook/agent_rag_dsin_paris8.ipynb`)

Un second démonstrateur interactif sous `ipywidgets` est disponible dans [`notebook/agent_rag_dsin_paris8.ipynb`](notebook/agent_rag_dsin_paris8.ipynb) (mode clair/sombre, liens `#page=<N>`, surlignage `<mark>`, aperçus PDF et questions de suivi automatiques) :

```powershell
pip install jupyterlab
python -m jupyter lab notebook/agent_rag_dsin_paris8.ipynb
```

---

## 5. Passation vers l'Axe 3 (Contrat d'intégration)

L'Axe 1 livre à l'équipe **Axe 3 (Génération LLM)** un socle Retrieval prêt à l'emploi sans aucun setup PGVector à refaire :

| Élément transmis | Spécification / Règle recommandée |
| :--- | :--- |
| **4 Endpoints SSE & Clés `X-API-Key`** | Référencés dans [`md/test_configurations.md`](md/test_configurations.md) et [`md/cles_api_deepflow.md`](md/cles_api_deepflow.md) |
| **Moteur recommandé** | **`recursive_bge-m3_hybrid + Rerank`** (précision max `nDCG@10 = 0.8776`) ou **`recursive_bge-m3_hybrid`** (`1 196 ms` sur CPU) |
| **Fenêtre de contexte (`top_k`)** | **`top_k = 5`** (`87,0 %` des informations utiles dès 5 extraits, `100 % HitRate` dès `k = 3`, zéro bruit) |
| **Garde anti-hallucination** | **Bloquer l'appel LLM si `rerank_score < 0.15`** et renvoyer une réponse d'abstention (*« Hors guide »*, prouvé sur `Q010 = 0.0631`) |
| **Grounding & Évaluation Axe 3** | Forcer la citation `[Source N] + page` et mesurer *Faithfulness* & taux d'hallucination sur `questions.json` + `ground_truth_axe1.json` |

---

## 6. Livrables du projet

| Livrable | Fichier / Lien | Description |
| :--- | :--- | :--- |
| **Notebook principal (Axe 1)** | [**`notebook/axe1_Steve.ipynb`**](notebook/axe1_Steve.ipynb) | Notebook complété et exécuté : benchmark des 12 + 1 configs, 10 graphiques, tests statistiques (Wilcoxon, Spearman) et analyse argumentée |
| **Export HTML du Notebook** | [`notebook/axe1_Steve.html`](notebook/axe1_Steve.html) | Version autonome consultable directement dans un navigateur |
| **Agent IA RAG DSIN Paris 8** | [`notebook/agent_rag_dsin_paris8.ipynb`](notebook/agent_rag_dsin_paris8.ipynb) | Interface interactive `ipywidgets` (clair/sombre, aperçus PDF, suivi) |
| **Support de soutenance (54 slides)** | [`document/Soutenance_ANTONNELCON_Steve.pdf`](document/Soutenance_ANTONNELCON_Steve.pdf) | Présentation complète (8 parties, architecture, résultats, passation Axe 3 et 7 annexes) |
| **Cahier des charges technique** | [`document/cahier_des_charges_axe1_Steve.pdf`](document/cahier_des_charges_axe1_Steve.pdf) | Dossier technique complet avec architecture, 10 graphiques et preuves d'exécution |
| **Livrables officiels 1 à 5** | [`document/Livrable1_ANTONNELCON_Steve.pdf`](document/Livrable1_ANTONNELCON_Steve.pdf) · [`Livrable2`](document/Livrable2_ANTONNELCON_Steve.pdf) · [`Livrable3`](document/Livrable3_ANTONNELCON_Steve.pdf) · [`Livrable4`](document/Livrable4_ANTONNELCON_Steve.pdf) · [`Livrable5`](document/Livrable5_ANTONNELCON_Steve.pdf) | Les 5 livrables officiels du projet DeepFlow |
| **Démonstrateur Streamlit** | [`Interface/app.py`](Interface/app.py) · [`Interface/rag_engine.py`](Interface/rag_engine.py) | Application web POC prête pour la passation vers l'Axe 3 |
| **Documentation & API** | [`md/explication.md`](md/explication.md) · [`md/test_configurations.md`](md/test_configurations.md) · [`md/analyse_topk_et_limites.md`](md/analyse_topk_et_limites.md) | Méthodologie détaillée, référentiel des endpoints SSE et étude `top_k` / limites |

---

## 7. Captures de la plateforme DeepFlow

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

## 8. Conclusion, Perspectives & Remerciements

### Bilan de l'Axe 1
Ce travail a permis de bâtir et de valider expérimentalement un socle de **Retrieval RAG reproductible et prêt pour la production** pour l'Université Paris 8 :
- **100 % des 800 chunks** audités manuellement sur 4 bases PGVector isolées.
- Une architecture gagnante claire : **`recursive_bge-m3_hybrid`** (`nDCG@10 = 0.7880`, `1 196 ms`) et **`+ BGE-Reranker-v2-M3`** (`nDCG@10 = 0.8776`, `MRR@10 = 0.8889`).
- Un **démonstrateur POC Streamlit** complet et bilingue prêt pour la passation vers l'**Axe 3**.
- **Impact concret pour les 22 000 étudiants & la DSIN :** réduction de la charge d'orientation, réponses sourcées à la page près et **zéro hallucination** sur le hors-corpus (`rerank_score < 0.15`).

### Perspectives d'évolution
- **Déploiement GPU du Cross-Encoder (`BGE-Reranker-v2-M3`)** pour ramener la latence de réordonnancement sous la seconde.
- **Extension multi-corpus** : intégration d'autres documents institutionnels de Paris 8 (règlements des études, calendriers universitaires, guides UFR).
- **Intégration complète Axes 2, 3 & 4** : routage agentique, génération LLM sous garde anti-hallucination (`rerank_score >= 0.15`) et évaluation continue (*Faithfulness* / retours utilisateurs).

### Remerciements & Auteur
- **Auteur :** **ANTON NELCON Steve** — Master 2 I2A (Ingénierie en Intelligence Artificielle), Université Paris 8 (2026–2027)
- **Partenaire :** **DSIN — Université Paris 8**, avec les remerciements à **Sanghun BANG** pour l'accompagnement, l'accès à la plateforme DeepFlow et les retours tout au long du projet.

---

<p align="center">
  <em>Projet DeepFlow — Axe 1 • Université Paris 8 (Vincennes – Saint-Denis) • Master 2 I2A</em>
</p>
