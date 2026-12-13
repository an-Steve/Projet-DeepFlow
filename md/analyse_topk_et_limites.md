# Analyse complémentaire Top-k (`k = 1, 3, 5, 10`) et Limites méthodologiques

Ce document complète les résultats de `notebook/axe1_Steve.ipynb` à partir des réponses brutes JSON déjà archivées dans `axe1_final_results/` (aucun appel API supplémentaire requis).

## 1. Comparaison `k = 1, 3, 5, 10` (principales configurations)

| Configuration | `k` | `Precision@k` | `Recall@k` | `MRR@k` | `nDCG@k` | `HitRate@k` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `recursive_bge-m3_hybrid+rerank` | 1 | 0.7778 | 0.5926 | 0.7778 | 0.7778 | 0.7778 |
| `recursive_bge-m3_hybrid+rerank` | 3 | 0.3704 | 0.8704 | 0.8889 | 0.8494 | 1.0000 |
| `recursive_bge-m3_hybrid+rerank` | 5 | 0.2222 | 0.8704 | 0.8889 | 0.8494 | 1.0000 |
| `recursive_bge-m3_hybrid+rerank` | 10 | 0.1333 | 0.9444 | 0.8889 | 0.8776 | 1.0000 |
| `recursive_bge-m3_hybrid` | 1 | 0.6667 | 0.5370 | 0.6667 | 0.6667 | 0.6667 |
| `recursive_bge-m3_hybrid` | 3 | 0.2963 | 0.7037 | 0.7222 | 0.6875 | 0.7778 |
| `recursive_bge-m3_hybrid` | 5 | 0.2222 | 0.8519 | 0.7444 | 0.7544 | 0.8889 |
| `recursive_bge-m3_hybrid` | 10 | 0.1333 | 0.9444 | 0.7568 | 0.7880 | 1.0000 |
| `recursive_bge-m3_sparse` | 1 | 0.6667 | 0.4815 | 0.6667 | 0.6667 | 0.6667 |
| `recursive_bge-m3_sparse` | 3 | 0.2963 | 0.6481 | 0.7037 | 0.6536 | 0.7778 |
| `recursive_bge-m3_sparse` | 5 | 0.2222 | 0.7963 | 0.7259 | 0.7232 | 0.8889 |
| `recursive_bge-m3_sparse` | 10 | 0.1222 | 0.9074 | 0.7444 | 0.7628 | 1.0000 |

Le tableau complet des 13 configurations × 4 valeurs de `k` (52 lignes) est disponible dans `axe1_final_results/topk_comparison.csv`.

### Justification du choix final de `top_k`
- **Sans reranking (`recursive_bge-m3_hybrid`)** : `HitRate@k` passe de `0.6667` (`k=1`) à `0.7778` (`k=3`), `0.8889` (`k=5`) et atteint `1.0000` uniquement à `k=10` (`Recall@10 = 0.9444`). Pour un workflow sans reranking, `k=10` reste donc nécessaire pour garantir la couverture maximale.
- **Avec reranking (`recursive_bge-m3_hybrid+rerank`)** : dès **`k=3`**, `HitRate@3` atteint **`1.0000`** (`MRR@3 = 0.8889`, `Recall@3 = 0.8704`). En production dans l'assistant Streamlit (`Interface/app.py`), **`top_k = 5`** offre le meilleur compromis : il conserve 100 % de couverture avec une marge de contexte supplémentaire pour les questions multi-contextes tout en limitant le bruit pour l'utilisateur.

## 2. Limites méthodologiques documentées (conformité sections 3 & 5)
- **Stratégies de chunking (`fixed-size` / `sliding window`)** : DeepFlow ne proposant pas directement de mode `sliding window` paramétrable séparément, l'étude s'est concentrée sur deux approches structurellement contrastées disponibles nativement : **Recursive texte brut** (`2000/200`, 181 chunks) et **Docling structuré** (`512` tokens, 619 chunks).
- **Jeu de test unique (`Q001–Q010`)** : les 10 questions couvrant 7 factuelles, 2 multi-contextes et 1 sans réponse ont été fixées avant l'évaluation sans séparation formelle dev/test en raison de la taille du corpus unique (`guide_etudiant_2026-2027.pdf`). Aucun réglage d'hyperparamètres spécifique aux questions n'a été effectué sur les 12 configurations (`alpha = 0.5` fixé a priori).
