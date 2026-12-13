# Explication complète du projet Axe 1 (étapes 1 à 7)

**Étudiant :** ANTON NELCON Steve  
**Projet :** Master 2 I2A — Évaluation expérimentale du Retrieval (DeepFlow)  
**Corpus :** `guide_etudiant_2026-2027.pdf`

Ce document explique pas à pas comment passer du PDF brut (`guide_etudiant_2026-2027.pdf`) jusqu'aux résultats finaux, aux 4 fichiers `qrels`, aux 120 appels API, aux 4 graphiques et à l'analyse finale dans `axe1_Steve.ipynb`.

## Vue globale du pipeline (du début au résultat)

| Étape | Entrée | Action réalisée | Fichier / Sortie produite |
| --- | --- | --- | --- |
| 1 | `guide_etudiant_2026-2027.pdf` | Rédiger 10 questions fixes (factuelles, multi-contextes, 1 sans réponse) | `questions.json` |
| 2 | `guide_etudiant_2026-2027.pdf` + `questions.json` | Relever manuellement dans le PDF la réponse attendue et les extraits exacts | `ground_truth_axe1.json` |
| 3 | `guide_etudiant_2026-2027.pdf` | Créer et indexer 4 bases séparées dans DeepFlow (Chunking x Embedding) | 4 Knowledge Bases actives |
| 4 | 4 Knowledge Bases | Créer et publier 12 workflows + 12 endpoints API (Sparse, Dense, Hybrid) | `test_configurations.md` |
| 5 | `ground_truth_axe1.json` + chunks des 4 bases | Associer chaque extrait du PDF aux vrais `(document_id, chunk_id)` | 4 fichiers `qrels_*.json` |
| 6 | 12 endpoints + `questions.json` + 4 `qrels` | Lancer les 120 appels API et calculer les métriques de retrieval | `axe1_final_results/` (JSON + CSV) |
| 7 | `comparison.csv` + réponses brutes | Produire les 4 graphiques et rédiger l'analyse argumentée | `axe1_Steve.ipynb` + 4 PNG |

## Architecture du projet

### 1. Architecture globale (de l'indexation à l'évaluation)

```mermaid
flowchart TD
    PDF["guide_etudiant_2026-2027.pdf"] --> ING1["Pipeline Ingestion Docling (512 tokens)"]
    PDF --> ING2["Pipeline Ingestion Recursive (extract_plain_text + 2000/200)"]

    ING1 --> KB1["KB 1 : bsh_axe1 (Docling + MiniLM, 619 chunks, 384d)"]
    ING1 --> KB2["KB 2 : steve_axe1_docling_bgem3 (Docling + BGE-M3, 619 chunks, 1024d)"]
    ING2 --> KB3["KB 3 : steve_axe1_recursive_minilm (Recursive + MiniLM, 181 chunks, 384d)"]
    ING2 --> KB4["KB 4 : steve_axe1_recursive_bgem3 (Recursive + BGE-M3, 181 chunks, 1024d)"]

    KB1 --> WF1["3 Workflows + 3 Endpoints (Sparse / Dense / Hybrid)"]
    KB2 --> WF2["3 Workflows + 3 Endpoints (Sparse / Dense / Hybrid)"]
    KB3 --> WF3["3 Workflows + 3 Endpoints (Sparse / Dense / Hybrid)"]
    KB4 --> WF4["3 Workflows + 3 Endpoints + 1 Bonus Rerank"]

    WF1 --> API["120 Appels API SSE + 10 Appels Bonus (questions.json)"]
    WF2 --> API
    WF3 --> API
    WF4 --> API

    GT["ground_truth_axe1.json + 4 fichiers qrels_*.json"] --> EVAL["evaluate_retrieval() dans axe1_Steve.ipynb"]
    API --> EVAL

    EVAL --> OUT1["axe1_final_results/ (JSON bruts, benchmark.csv, comparison.csv)"]
    EVAL --> OUT2["6 Graphiques PNG + Tests statistiques (Spearman, Wilcoxon)"]
    EVAL --> OUT3["axe1_Steve.ipynb + axe1_Steve.html"]
```

### 2. Architecture interne des pipelines DeepFlow

#### A. Pipelines d'alimentation (Ingestion)

```mermaid
flowchart LR
    S["Source (PDF)"] --> P["Document Parser"]
    P -->|"Docling (natif)"| CD["Text Chunker (docling, 512 tok)"]
    P -->|"Recursive (nettoyé)"| EX["Script extract_plain_text (supprime le JSON)"]
    EX --> CR["Text Chunker (recursive, 2000/200)"]
    CD --> EMB["Embeddings (MiniLM 384d ou BGE-M3 1024d, batch_size=4)"]
    CR --> EMB
    EMB --> PG["PGVector Store (cosine)"]
    PG --> E["End"]
```

#### B. Pipelines de recherche (Retrieval)

```mermaid
flowchart LR
    Q["Input (query)"] --> VR["Vector Retrieval (Sparse / Dense / Hybrid alpha=0.5, top_k=10)"]
    VR --> SC["Script (serialize_retrieval_json)"]
    SC --> R["Réponse (answer = script.answer)"]
    R --> E["End (Flux SSE)"]
```

#### C. Pipeline bonus avec Cross-Encoder Rerank (13e config)

```mermaid
flowchart LR
    Q2["Input (query)"] --> VR2["Vector Retrieval (Hybrid alpha=0.5, top_k=20)"]
    VR2 --> RR["Rerank (BAAI/bge-reranker-v2-m3, top_k=10)"]
    RR --> SC2["Script (serialize_retrieval_json)"]
    SC2 --> R2["Réponse (answer = script.answer)"]
    R2 --> E2["End (Flux SSE)"]
```

### 3. Architecture des fichiers du dossier de rendu

```text
ProjetDeepFlow/
├── README.md                          # Point d'entrée principal
├── Notebook/                          # Notebook complété (axe1_Steve.ipynb) et export Web (axe1_Steve.html)
├── document/                          # Cahier des charges PDF et corpus guide_etudiant_2026-2027.pdf
├── json/                              # questions.json, ground_truth_axe1.json et 4 qrels_*.json
├── md/                                # explication.md et test_configurations.md
├── images/                            # 12 captures HD des 12 configs DeepFlow + 3 captures d'exécutions réussies
├── screenshots/                       # 6 captures HD globales DeepFlow (bases, ingestion, Rerank, endpoints)
└── axe1_final_results/                # Résultats bruts (12 dossiers + bonus Rerank), CSV et 10 PNG (fig1 à fig10)
```

## Étape 1 — Préparer les 10 questions (`questions.json`)

Avant de tester le moindre modèle, on fixe un jeu d'évaluation commun de **10 questions** (`Q001` à `Q010`) qui ne changera jamais entre les 12 configurations (et qui sert aussi pour l'Axe 3) :

- **7 questions factuelles** (`Q002`, `Q003`, `Q004`, `Q005`, `Q006`, `Q008`, `Q009`) : réponse précise localisée dans une section du guide (ex. paiement en 3 fois, exonérés de la CVEC, nombre de livres empruntables à la BU, horaires du CROUS, condition d'âge bourse, DAP hors EEE, SUAPS).
- **2 questions multi-contextes** (`Q001`, `Q007`) : la réponse complète nécessite de retrouver plusieurs passages dispersés sur différentes pages du PDF (ex. `Q001` demande candidature p. 21 + inscription/paiement/carte p. 26 + CVEC p. 27).
- **1 question sans réponse** (`Q010` : *taux de réussite en première année de licence*) : information absente du guide, ajoutée volontairement pour observer comment les moteurs réagissent quand il n'y a rien de pertinent à retrouver.

Dans `axe1_Steve.ipynb`, la première cellule de code vérifie automatiquement que `questions.json` contient bien 10 objets uniques `Q001` à `Q010`.

## Étape 2 — Constituer la vérité terrain (`ground_truth_axe1.json`)

C'est l'étape qui produit le JSON que tu m'as montré (`ground_truth.json`, copié à l'identique sous le nom `ground_truth_axe1.json` exigé par le sujet).

**Comment ce fichier est obtenu :**
1. On ouvre **directement le PDF original** (`guide_etudiant_2026-2027.pdf`), sans utiliser les réponses d'un LLM ou d'un moteur de recherche (pour ne pas biaiser l'évaluation).
2. Pour chaque question (`Q001` à `Q010`), on cherche manuellement dans le PDF (via le sommaire et `Ctrl+F`) tous les passages qui permettent de répondre.
3. On remplit un objet JSON par question avec 6 champs :
   - `question_id` : identifiant (`Q001` à `Q010`).
   - `question` et `type` : recopiés exactement depuis `questions.json`.
   - `document` : `guide_etudiant_2026-2027.pdf`.
   - `reference_answer` : la réponse attendue rédigée proprement à partir du PDF.
   - `relevant_evidence` : la liste des **extraits textuels exacts** copiés du PDF, chacun avec :
     - `page` : numéro de page exact dans le PDF ;
     - `section` : titre de la section correspondante ;
     - `text` : citation exacte du passage ;
     - `relevance` : note de pertinence graduée (**2** = passage essentiel / répond directement, **1** = passage utile ou complémentaire, **0** = non pertinent).
4. Pour `Q010` (`sans_reponse`), on vérifie par recherche dans tout le PDF qu'aucun passage ne donne le taux de réussite en L1, donc `relevant_evidence` vaut `[]`.

**Exemple concret sur `Q001` :** la question demande 4 éléments (candidature, CVEC, paiement, carte d'étudiant). On obtient donc 4 extraits dans `relevant_evidence` :
- Page 26 (Première inscription, `relevance = 2`)
- Page 27 (CVEC obligatoire avant inscription, `relevance = 2`)
- Page 26 (Paiement des droits et délivrance de la carte d'étudiant, `relevance = 2`)
- Page 21 (Candidature Parcoursup en L1, `relevance = 1`)

## Étape 3 — Créer et indexer les 4 bases DeepFlow

Le protocole impose de croiser **2 méthodes de découpage (Chunking)** et **2 modèles d'embedding**, ce qui fait **4 bases séparées** (on ne mélange jamais deux chunkings ou deux embeddings dans une même base) :

| Base (KB) | Chunking | Embedding | Dimensions | Chunks |
| --- | --- | --- | --- | ---: |
| `bsh_axe1` | Docling (512 tokens) | `all-MiniLM-L6-v2` | 384d / cosine | 619 |
| `steve_axe1_docling_bgem3` | Docling (512 tokens) | `BAAI/bge-m3` | 1024d / cosine | 619 |
| `steve_axe1_recursive_minilm` | Recursive texte brut (2000/200) | `all-MiniLM-L6-v2` | 384d / cosine | 181 |
| `steve_axe1_recursive_bgem3` | Recursive texte brut (2000/200) | `BAAI/bge-m3` | 1024d / cosine | 181 |

![Les 4 bases d'indexation DeepFlow actives](../screenshots/01_bases_connaissances.png)

**Deux points techniques importants résolus à cette étape :**
1. **Nettoyage du JSON sérialisé en Recursive :** par défaut dans DeepFlow, le nœud `Document Parser` produit un document JSON sérialisé (`{"metadata": ..., "content": [...]}`). Si on branche directement `Text Chunker (strategy = recursive)` dessus, les chunks contiennent du code JSON brut au lieu du texte. Nous avons inséré un nœud script Python (`extract_plain_text`) entre `Document Parser` et `Text Chunker` sur les deux bases Recursive pour extraire uniquement le texte français propre -> `181` chunks propres sans JSON.
2. **Déblocage de `BAAI/bge-m3` sur CPU :** avec le réglage par défaut `batch_size = 32`, le modèle `BAAI/bge-m3` (568M paramètres, 1024 dimensions) saturait la RAM du serveur CPU. En réduisant `batch_size` à `4` dans le nœud `Embeddings` et en lançant les deux indexations l'une après l'autre, `steve_axe1_docling_bgem3` (619 chunks) et `steve_axe1_recursive_bgem3` (181 chunks) se sont indexées proprement.

![Pipeline d'alimentation Recursive avec extract_plain_text et batch_size=4](../screenshots/02_pipeline_alimentation_recursive.png)

![Vérification des 181 chunks Recursive en texte français propre sans JSON](../screenshots/03_chunks_propres_recursive.png)

## Étape 4 — Configurer les 12 workflows, URLs et clés API (`test_configurations.md`)

Pour chacune des 4 bases, on teste **3 modes de recherche** (`Sparse` BM25, `Dense` vecteurs, `Hybrid` avec `alpha = 0.5`), soit `4 x 3 = 12` configurations, toutes avec `top_k = 10` et `min_score = 0.0`.

**Deux corrections indispensables effectuées dans DeepFlow :**
1. **Correction du nœud `Réponse` dans `Projet_Axe1_Steve` :** le champ `answer` était branché sur `{{ nodes.script_c358aaa6.query }}` au lieu de `{{ nodes.script_c358aaa6.answer }}`, ce qui empêchait de renvoyer le JSON contenant `retrieved_chunks`. Le câblage a été corrigé et republié en v14.
2. **1 workflow dédié par configuration (12 workflows publiés) :** dans DeepFlow, un endpoint Build sert toujours la dernière version publiée de son workflow (il ne fige pas une version). Avoir 3 endpoints sur un seul workflow faisait que les 3 URLs renvoyaient la même chose. Nous avons donc créé 11 workflows dédiés supplémentaires (en réutilisant `Projet_Axe1_Steve` corrigé pour la config 1), publié chaque workflow en Build, créé 1 endpoint API par workflow et reporté les 12 URLs et 12 clés dans `test_configurations.md`. Tous les 12 endpoints ont ensuite été testés en direct (12/12 HTTP 200, 10 chunks retournés).

![Workflow publié de la meilleure configuration (steve_axe1_recursive_bgem3_hybrid)](../screenshots/04_workflow_meilleure_config.png)

![Endpoints API Build publiés et actifs dans DeepFlow](../screenshots/06_endpoints_publies.png)

## Étape 5 — Passer de `ground_truth_axe1.json` aux 4 fichiers `qrels_*.json`

C'est le pont entre la vérité terrain humaine (des phrases du PDF) et l'évaluation automatique en Python (qui compare des identifiants de chunks).

**Pourquoi `ground_truth_axe1.json` ne suffit pas seul ?**
Quand DeepFlow répond à une question, il retourne 10 chunks identifiés par un couple `(document_id, chunk_id)`. Le notebook `evaluate_retrieval()` a donc besoin d'un fichier `qrels` par index qui dit exactement quels `(document_id, chunk_id)` contiennent les extraits de `ground_truth_axe1.json`.

**Comment les 4 fichiers `qrels_*.json` ont été construits :**
1. **Vérification du schéma exact retourné par `/chat` :** nous avons vérifié que `document_id` est un `string` (UUID du PDF dans la base) et `chunk_id` est un entier `int` (position 0-indexée du chunk : `0..618` en Docling, `0..180` en Recursive).
2. **Balayage exhaustif de 100 % des chunks (au-delà du top 10) :** au lieu de n'annoter que les chunks vus dans les top 10 (ce qui fausse Recall et nDCG), nous avons scanné l'intégralité des 619 chunks Docling et des 181 chunks Recursive, puis vérifié manuellement chaque correspondance mot à mot.
3. **Attribution des notes `relevance` (0, 1, 2) :**
   - En **Docling** (`qrels_docling_minilm.json` et `qrels_docling_bge-m3.json`) : **15 annotations positives** sur Q001–Q009 (ex. pour `Q001` : `chunk_id` `167`, `177`, `168` en `rel=2` et `134` en `rel=1`).
   - En **Recursive** (`qrels_recursive_minilm.json` et `qrels_recursive_bge-m3.json`) : **13 annotations positives** sur Q001–Q009 (les chunks étant plus grands, `Q001` Ev1+Ev3 fusionnent dans `chunk_id=59` et les 3 horaires CROUS de `Q005` fusionnent dans `chunk_id=165`) + **1 distracteur explicite** `rel=0` (`Q004`, `chunk_id=95` qui contient la règle des 5 livres pour lecteurs extérieurs IDF à ne pas confondre avec les 15 livres étudiants du chunk `94`).
   - Pour **Q010 (`sans_reponse`)** : 0 chunk positif dans les 4 index -> traitée séparément (`status = no_positive_qrels`).

## Étape 6 — Lancer les 120 appels API et calculer les métriques

Pour chacune des 12 configurations et chacune des 10 questions (`12 x 10 = 120` appels) :
1. La fonction `call_deepflow()` envoie `POST {"query": ...}` avec le header `X-API-Key`, lit le flux SSE, mesure la latence totale (`latency_ms`) et sauvegarde la réponse complète dans `axe1_final_results/<config>_<horodatage>/Q001_raw.json` à `Q010_raw.json`.
2. `find_retrieval_json()` extrait le bloc JSON `retrieved_chunks` et vérifie que la méthode retournée (`sparse`, `dense`, `hybrid`) correspond bien à la configuration déclarée.
3. `evaluate_retrieval()` calcule les 5 indicateurs sur le top `k = 10` pour les 9 questions ayant des qrels positifs (`Q001` à `Q009`) :
   - **Precision@10** = nombre de chunks pertinents dans le top 10 divisé par 10.
   - **Recall@10** = proportion de tous les chunks pertinents de l'index retrouvés dans le top 10 (ex. `2/4 = 0.50` si 2 chunks sur 4 sont retrouvés).
   - **RR@10 / MRR@10** = `1 / rang_du_premier_chunk_pertinent` (ex. rang 1 -> `1.0`, rang 4 -> `0.25`, absent -> `0.0`) ; `MRR@10` est la moyenne des `RR@10`.
   - **nDCG@10** = qualité du classement en tenant compte à la fois du rang (plus c'est haut, mieux c'est) et de la note graduée (`rel = 2` pèse `2^2 - 1 = 3`, `rel = 1` pèse `2^1 - 1 = 1`), divisée par le classement idéal `IDCG@10`.
   - **HitRate@10** = `1` s'il y a au moins un chunk pertinent dans le top 10, `0` sinon (la moyenne donne le % de questions réussies).
4. Les résultats sont sauvegardés dans `benchmark.csv` et `summary.csv` par configuration, puis agrégés par la cellule finale du notebook dans `axe1_final_results/all_configurations.csv` et `axe1_final_results/comparison.csv`.

## Étape 7 — Générer les 4 graphiques et rédiger l'analyse dans `axe1_Steve.ipynb`

Toutes les fonctions de référence du notebook sont conservées intactes. Les cellules TODO complétées produisent 4 figures enregistrées dans `axe1_final_results/` et affichées directement dans le notebook :

| Figure | Fichier PNG | Ce qu'elle montre |
| --- | --- | --- |
| Figure 1 (`TODO 1`) | `fig1_q001_ranking.png` | Top 10 de `Q001` (`docling_minilm_hybrid`) : montre que les rangs 2 à 5 ont des scores de `0.86` à `0.98` tout en étant non pertinents, alors que le vrai passage `chunk_id=167` (`rel=2`) est au rang 6 avec `0.5081` (preuve que score != vérité terrain). |
| Figure 2 | `fig2_12_configs_scores_latency.png` | Comparaison des 12 configurations triées par `nDCG@10` (couverture `9/10` affichée) dans le panneau gauche, séparée de la `latency_ms` moyenne dans le panneau droit. |
| Figure 3 | `fig3_factor_effects.png` | Effets isolés à facteurs constants : Chunking (Docling vs Recursive), Embedding selon le mode (0 effet en Sparse, gain massif de BGE-M3 en Dense/Hybrid), et interaction complète des 3 facteurs. |
| Figure 4 | `fig4_q010_no_answer.png` | Analyse séparée de `Q010` (`sans_reponse`) : montre que les 12 configurations renvoient des faux positifs avec un score top-1 allant jusqu'à `1.000` en Sparse/Hybrid. |

## Ce qu'il faut retenir des résultats finaux

1. **Meilleure configuration :** `recursive_bge-m3_hybrid` arrive 1re sur tous les indicateurs de qualité (`nDCG@10 = 0.7880`, `Recall@10 = 0.9444`, `MRR@10 = 0.7568`, `HitRate@10 = 1.0000`, `couverture = 9/10`), au prix de la latence la plus élevée (`1196 ms`).
2. **Effet de l'embedding :** aucun effet en `Sparse` (BM25 pur : scores strictement identiques entre MiniLM et BGE-M3), mais gain majeur de `BAAI/bge-m3` en `Dense` et `Hybrid` sur du texte français (`recursive_minilm_dense` chute à `nDCG = 0.3013` contre `0.7410` pour `recursive_bge-m3_dense`).
3. **Effet du chunking :** une fois le JSON sérialisé nettoyé, `Recursive` (181 chunks de ~2 000 caractères) obtient un meilleur rappel que `Docling` (619 chunks) car il regroupe des informations liées dans un même chunk (notamment `Q005` sur le CROUS, où Docling échoue avec `Recall = 0` sur 5 configs sur 6). En revanche, `Docling` garde des métadonnées `page` et `headings` précises.
4. **Effet du mode de recherche :** `Sparse` est très solide sur les sigles administratifs (`CVEC`, `SUAPS`, `DAP`, `CROUS`), `Hybrid` dégrade `Sparse` si l'encodeur dense est faible (`MiniLM`), mais surpasse tout le monde quand l'encodeur dense est performant (`Recursive + BGE-M3`).
5. **Question sans réponse (`Q010`) :** le retriever seul renvoie toujours 10 chunks même quand la réponse n'existe pas, ce qui justifie l'ajout d'un contrôle d'abstention côté génération (Axe 3).

## Analyses avancées et expérience bonus (section ajoutée dans `axe1_Steve.ipynb`)

1. **Heatmap `12 configurations x 9 questions` (`fig5_heatmap_and_types.png`) :** visualise en un coup d'œil les questions faciles (`Q006`, `Q008`, `Q009`) et les questions pièges (`Q005` en Docling, `Q003`, `Q007`), ainsi que la comparaison Factuelles (7 questions) vs Multi-contextes (`Q001`, `Q007`).
2. **Robustesse des qrels et statistiques :**
   - **Corrélation de Spearman (qrels stricts vs qrels étendus)** : `rho = 1.0000` (`p = 1.33e-79`) -> le classement des 12 configurations est rigoureusement identique même en ajoutant les passages partiels secondaires (`rel = 1`).
   - **Test de Wilcoxon apparié (`BAAI/bge-m3` > `all-MiniLM-L6-v2` en Dense+Hybrid, 36 paires)** : gain moyen `+0.2328` de `nDCG@10`, `W = 351.0`, `p = 3.72e-04` (`p < 0.001`), confirmant un effet statistiquement très significatif.
   - **Distribution des latences :** médiane (`P50`), `P95`, écart-type, min et max calculés sur les 10 requêtes de chaque configuration.
3. **13e configuration bonus avec Cross-Encoder Rerank (`fig6_bonus_rerank_comparison.png`) :**
   - Workflow `steve_axe1_recursive_bgem3_hybrid_rerank` (`Vector Retrieval Hybrid top_k=20` -> `Rerank BAAI/bge-reranker-v2-m3 top_k=10`).
   - `MRR@10` passe de `0.7568` à **`0.8889`** (+0.132) et `nDCG@10` de `0.7880` à **`0.8776`** (+0.090) : 7/9 questions sont au rang 1 et 2/9 au rang 2 (notamment `Q007` du rang 9 au rang 1 et `Q003` du rang 5 au rang 2).
   - Sur `Q010` (`sans_reponse`), le score cross-encoder chute à **`0.0631`** (contre `0.60–0.999` sur 8/9 questions avec réponse), offrant un vrai signal calibré pour détecter l'absence de réponse en Axe 3.
   - En contrepartie, la latence moyenne passe de `1 196 ms` à `6 444 ms` sur CPU (compromis qualité / temps de réponse).

![Workflow bonus avec nœud Rerank BAAI/bge-reranker-v2-m3](../screenshots/05_workflow_bonus_rerank.png)
