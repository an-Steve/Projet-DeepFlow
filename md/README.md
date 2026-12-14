# Projet DeepFlow — Axe 1 : Évaluation expérimentale du Retrieval

**Étudiant :** ANTON NELCON Steve  
**Formation :** Master 2 I2A — 2026–2027  
**Corpus :** `document/guide_etudiant_2026-2027.pdf`

## Comment consulter ce rendu

- **Soutenance PDF (51 slides) :** ouvrir `document/Soutenance_ANTONNELCON_Steve.pdf` (8 parties : contexte, 8 étapes & benchmark, analyse technique, interface Streamlit, impressions personnelles, conclusion, passation Axe 3 et annexes).
- **Livrables PDF (1 à 5) :** disponibles dans `document/Livrable1_ANTONNELCON_Steve.pdf` à `document/Livrable5_ANTONNELCON_Steve.pdf`.
- **Interface Streamlit (POC) :** voir `Interface/README.md` (`python -m streamlit run Interface/app.py`).
- **Cahier des charges PDF complet :** ouvrir `document/cahier_des_charges_axe1_Steve.pdf` (dossier technique complet avec architecture, 10 graphiques, galerie des 12 configurations et preuves d'exécution).
- **Lecture directe du notebook (sans Python ni Jupyter) :** ouvrir `notebook/axe1_Steve.html` dans un navigateur (Chrome, Edge, Firefox).
- **Notebook interactif (Axe 1) :** ouvrir `notebook/axe1_Steve.ipynb` dans Jupyter ou VS Code.
- **Agent IA RAG DSIN Paris 8 (Interface interactive) :** ouvrir `notebook/agent_rag_dsin_paris8.ipynb` dans JupyterLab (`python -m jupyter lab notebook/agent_rag_dsin_paris8.ipynb`) ou VS Code et exécuter toutes les cellules.
- **Documentation technique et configurations :** ouvrir `md/explication.md` et `md/test_configurations.md` (aperçu Markdown : `Ctrl + Shift + V` dans VS Code).

## Architecture propre du dossier de rendu (sans doublons)

```text
ProjetDeepFlow/
├── Interface/                         # Application Streamlit (POC Assistant RAG DSIN)
│   ├── app.py                         # Interface web (Clair/Sombre, FR/EN, aperçus PDF, suivi)
│   ├── rag_engine.py                  # Client SSE DeepFlow, synthèse, hors-corpus & pymupdf
│   ├── lancer_interface.bat           # Lanceur Windows sans invite Email
│   ├── requirements.txt               # Dépendances Streamlit
│   └── README.md                      # Guide de lancement de l'interface
├── notebook/                          # Fichiers Jupyter et agent interactif
│   ├── axe1_Steve.ipynb               # Notebook complété et exécuté (10 graphiques intégrés)
│   ├── axe1_Steve.html                # Export HTML autonome (lisible sans Jupyter)
│   └── agent_rag_dsin_paris8.ipynb    # Agent IA RAG DSIN Paris 8 (interface ipywidgets)
├── document/                          # Documents PDF (corpus, livrables et soutenance)
│   ├── Soutenance_ANTONNELCON_Steve.pdf # Présentation de soutenance (51 slides)
│   ├── Livrable1_ANTONNELCON_Steve.pdf .. Livrable5_ANTONNELCON_Steve.pdf
│   ├── cahier_des_charges_axe1_Steve.pdf
│   └── guide_etudiant_2026-2027.pdf
├── json/                              # Questions, vérité terrain et qrels des 4 bases
│   ├── questions.json
│   ├── ground_truth_axe1.json
│   ├── qrels_docling_minilm.json
│   ├── qrels_docling_bge-m3.json
│   ├── qrels_recursive_minilm.json
│   └── qrels_recursive_bge-m3.json
├── md/                                # Documentation détaillée et référentiel API
│   ├── README.md
│   ├── explication.md
│   └── test_configurations.md
├── images/                            # 12 configs + 7 exécutions + 9 captures de l'interface
├── screenshots/                       # 6 captures globales DeepFlow (bases, ingestion, Rerank, endpoints)
└── axe1_final_results/                # 120 + 10 réponses JSON brutes, CSV comparatifs et 10 figures PNG
```

## Contenu détaillé par dossier

| Dossier / Fichier | Rôle | Détail |
| --- | --- | --- |
| `notebook/axe1_Steve.ipynb` | Livrable principal (Axe 1) | Fonctions de référence intactes, tableaux comparatifs, 10 graphiques (dont comparaison individuelle des 12 configs), tests statistiques, 13e config bonus Rerank et analyse argumentée |
| `notebook/axe1_Steve.html` | Version lecture directe | Export HTML autonome du notebook (consultation immédiate ou impression PDF via `Ctrl + P`) |
| `notebook/agent_rag_dsin_paris8.ipynb` | Agent IA RAG interactif | Interface `ipywidgets` pour interroger les 4 workflows DeepFlow avec mode clair/sombre, liens PDF, aperçus visuels, surlignage `<mark>` et questions de suivi |
| `document/cahier_des_charges_axe1_Steve.pdf` | Cahier des charges PDF | Dossier technique complet (exigences, architecture SVG, galerie des 12 configs, preuves d'exécution, 10 graphiques et matrice de conformité) |
| `document/guide_etudiant_2026-2027.pdf` | Corpus source | Document officiel Paris 8 indexé dans les 4 bases DeepFlow |
| `json/questions.json` | Jeu de test commun | 10 questions fixes (`Q001`–`Q010` : 7 factuelles, 2 multi-contextes, 1 sans réponse) |
| `json/ground_truth_axe1.json` | Vérité terrain PDF | Extraits exacts, pages, sections, réponses de référence et pertinence graduée (`0` à `2`) |
| `json/qrels_*.json` (4 fichiers) | Qrels par index | Annotations vérifiées sur **100 % des chunks** (`619` en Docling, `181` en Recursive) |
| `md/explication.md` | Méthodologie & architecture | Explication complète des étapes 1 à 7, schémas Mermaid et captures DeepFlow |
| `md/test_configurations.md` | Référentiel des endpoints | Tableaux compacts des 4 bases, des 12 configurations (+ 13e bonus Rerank), URLs et clés API |
| `Interface/` | Démonstrateur POC Streamlit | Application web complète (`app.py`, `rag_engine.py`, `lancer_interface.bat`) : modes Clair/Sombre, FR/EN, 4 workflows DeepFlow, aperçus PDF surlignés et mode secours local |
| `document/Soutenance_ANTONNELCON_Steve.pdf` | Support de soutenance | Présentation complète de **51 slides** (8 parties : interface clair/sombre/EN, impressions personnelles, conclusion, passation Axe 3 chiffrée et 5 annexes visuelles DeepFlow) |
| `document/Livrable1..5_ANTONNELCON_Steve.pdf` | Livrables du projet | Les 5 livrables officiels du projet DeepFlow |
| `images/` (28 PNG HD) | Configs, exécutions & interface | 12 captures individuelles (`config_01` à `config_12`), 7 captures d'exécutions réussies et **9 captures de l'interface Streamlit** (`01_Interface` à `04_06Interface`) |
| `screenshots/` (6 PNG HD) | Vues globales DeepFlow | 4 bases actives, pipeline Recursive nettoyé (`extract_plain_text` + `batch_size=4`), chunks sans JSON, meilleur workflow, bonus Rerank et endpoints |
| `axe1_final_results/` | Résultats & figures | 12 dossiers de runs (`120` appels bruts) + bonus Rerank (`10` appels), `comparison.csv`, `all_configurations.csv` et `fig1` à `fig10` |

## Meilleure configuration et résultats clés

| Indicateur / Vérification | Résultat |
| --- | --- |
| **Meilleure configuration (protocole 12 configs, couverture `9/10`)** | **`recursive_bge-m3_hybrid`** — 1re sur tous les indicateurs (`nDCG@10 = 0.7880`, `Recall@10 = 0.9444`, `MRR@10 = 0.7568`, `HitRate@10 = 1.0000`, `Precision@10 = 0.1333`, `1196 ms`) |
| Meilleur compromis rapidité / qualité | `recursive_bge-m3_sparse` (`nDCG@10 = 0.7628`, `Recall@10 = 0.9074`, `HitRate@10 = 1.0000`, `932 ms`) |
| Validation statistique (`BGE-M3` vs `MiniLM`, Dense+Hybrid) | Wilcoxon apparié `W = 351.0`, `p = 3.72e-04` (`p < 0.001`), gain moyen `+0.2328` de `nDCG@10` |
| Robustesse des qrels (stricts vs étendus) | Corrélation de Spearman `rho = 1.0000` (`p = 1.33e-79`) — classement strictement invariant |
| 13e config bonus (`+ Rerank BAAI/bge-reranker-v2-m3`) | `MRR@10 = 0.8889` (+0.132), `nDCG@10 = 0.8776` (+0.090), `Q010` calibrée à `0.0631` (`6444 ms` sur CPU) |

## Agent IA RAG DSIN Paris 8 (`notebook/agent_rag_dsin_paris8.ipynb`)

L'agent conversationnel réutilise les endpoints DeepFlow validés à l'Axe 1 et propose une interface interactive `ipywidgets` complète :

- **Choix du workflow DeepFlow & paramètres** : sélection parmi les 4 endpoints (`recursive_bge-m3_hybrid + Rerank`, `recursive_bge-m3_hybrid`, `recursive_bge-m3_sparse`, `docling_bge-m3_hybrid`) et réglage du nombre de sources (`top_k`).
- **Mode clair / sombre** : bascule instantanée (`☀️ Mode clair` / `🌙 Mode sombre`) appliquée aux contrôles `ipywidgets` et au rendu HTML des réponses.
- **Liens vers les sources & résolution PDF** : détection automatique de la page correspondante dans `document/guide_etudiant_2026-2027.pdf` (via `pymupdf`), liens directs `#page=<N>`, ancres `[Source N]` et conversion automatique des URLs/e-mails en liens cliquables.
- **Illustrations & aperçus visuels PDF** : extraction d'illustrations embarquées et génération d'aperçus de pages du guide étudiant avec mise en évidence des termes recherchés (désactivable via la case à cocher).
- **Surlignage des mots-clés (`<mark>`)** : mise en surbrillance des termes de la question dans la réponse et les passages sources.
- **Questions de suivi automatiques & historique** : suggestions contextuelles cliquables sous chaque réponse, historique de session et export Markdown dépliable.

### Lancement rapide dans le navigateur

```powershell
pip install jupyterlab
python -m jupyter lab notebook/agent_rag_dsin_paris8.ipynb
```
