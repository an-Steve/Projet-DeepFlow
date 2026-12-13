# Configurations RAG - Axe 1 (12 configurations DeepFlow)

## Informations communes

| Paramètre | Valeur |
| --- | --- |
| Serveur | `https://sworn-vitamins-crier.ngrok-free.dev` |
| Tenant | `9fb2b041-d325-4920-9f52-2e9aa675429e` |
| Format d'URL | `{serveur}/api/tenants/{tenant}/endpoints/{endpoint_id}/chat` |
| Header d'authentification | `X-API-Key` |
| Corpus | `guide_etudiant_2026-2027.pdf` |
| Paramètres fixes | `top_k = 10`, `alpha = 0.5` (en Hybrid), `min_score = 0.0` |

## Bases d'indexation (Knowledge Bases)

| Base (KB) | KB ID | Chunking | Embedding | Dim / Métrique | Chunks | Statut |
| --- | --- | --- | --- | --- | --- | --- |
| `bsh_axe1` | `a7f3172e-3403-4f76-92d7-b11e99e0210b` | Docling (512 tok) | `all-MiniLM-L6-v2` | 384d / cosine | 619 | Indexée |
| `steve_axe1_docling_bgem3` | `2c43d281-0cac-4fdc-bbf3-72cf840f0489` | Docling (512 tok) | `BAAI/bge-m3` | 1024d / cosine | 619 | Indexée |
| `steve_axe1_recursive_minilm` | `1fcf5b51-b83f-49dc-9940-4bb127f94e17` | Recursive texte brut (2000/200) | `all-MiniLM-L6-v2` | 384d / cosine | 181 | Indexée |
| `steve_axe1_recursive_bgem3` | `ad320c1f-46c2-4990-9b9c-bfd19469f9fa` | Recursive texte brut (2000/200) | `BAAI/bge-m3` | 1024d / cosine | 181 | Indexée |

## Vue d'ensemble des 12 configurations

| # | Identifiant notebook | Chunking | Recherche | Embedding | Base (KB) | Statut |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `docling_minilm_hybrid` | Docling | Hybrid | `all-MiniLM-L6-v2` | `bsh_axe1` | Prête (testée) |
| 2 | `docling_minilm_dense` | Docling | Dense | `all-MiniLM-L6-v2` | `bsh_axe1` | Prête (testée) |
| 3 | `docling_minilm_sparse` | Docling | Sparse | `all-MiniLM-L6-v2` | `bsh_axe1` | Prête (testée) |
| 4 | `docling_bge-m3_hybrid` | Docling | Hybrid | `BAAI/bge-m3` | `steve_axe1_docling_bgem3` | Prête (testée) |
| 5 | `docling_bge-m3_dense` | Docling | Dense | `BAAI/bge-m3` | `steve_axe1_docling_bgem3` | Prête (testée) |
| 6 | `docling_bge-m3_sparse` | Docling | Sparse | `BAAI/bge-m3` | `steve_axe1_docling_bgem3` | Prête (testée) |
| 7 | `recursive_minilm_hybrid` | Recursive | Hybrid | `all-MiniLM-L6-v2` | `steve_axe1_recursive_minilm` | Prête (testée) |
| 8 | `recursive_minilm_dense` | Recursive | Dense | `all-MiniLM-L6-v2` | `steve_axe1_recursive_minilm` | Prête (testée) |
| 9 | `recursive_minilm_sparse` | Recursive | Sparse | `all-MiniLM-L6-v2` | `steve_axe1_recursive_minilm` | Prête (testée) |
| 10 | `recursive_bge-m3_hybrid` | Recursive | Hybrid | `BAAI/bge-m3` | `steve_axe1_recursive_bgem3` | Prête (testée) |
| 11 | `recursive_bge-m3_dense` | Recursive | Dense | `BAAI/bge-m3` | `steve_axe1_recursive_bgem3` | Prête (testée) |
| 12 | `recursive_bge-m3_sparse` | Recursive | Sparse | `BAAI/bge-m3` | `steve_axe1_recursive_bgem3` | Prête (testée) |

## Groupe 1 - Docling / all-MiniLM-L6-v2 (base `bsh_axe1`)

| # | Recherche | URL | Clé API |
| --- | --- | --- | --- |
| 1 | Hybrid | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/52353a10-6547-4385-8c7a-5c289cc8e57c/chat` | `JbJUWIqF0Vq8B6JtwYeZlKR-a7PrI2DT9l8BoBDpflQ` |
| 2 | Dense | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/3545749a-2bfa-462d-8b67-8cc8ac23a10d/chat` | `M7S5THAIRh65aSKe9oHZ6ak4rwDnuScwlOSiRudJOzM` |
| 3 | Sparse | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/1ea48108-9153-44a9-883a-686075fb22f0/chat` | `qfC4aoJGctyFT8N_XbIcqjp1LtkseR5ozL5PKrawi10` |

## Groupe 2 - Docling / BGE-M3 (base `steve_axe1_docling_bgem3`)

| # | Recherche | URL | Clé API |
| --- | --- | --- | --- |
| 4 | Hybrid | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/2900ba60-eb5b-4610-9e22-3cf4c8de35d1/chat` | `zh6NvX0aP8e1U8SVx0pcQp4OhOS0-peSQ9XAn_PYLAA` |
| 5 | Dense | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/70d669c7-9f28-4bb8-977e-dfd3b097b694/chat` | `uBiQOuJW6IjLlZ1GST1h9z-OOmjwGoXS8x4KChyEPc4` |
| 6 | Sparse | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/b14b15d9-bcf8-4e6c-a357-e28023766876/chat` | `ALTDynrZRSpdNHfHRTU8FRqrLj9lDsKjdcn0zwatqik` |

## Groupe 3 - Recursive / all-MiniLM-L6-v2 (base `steve_axe1_recursive_minilm`)

| # | Recherche | URL | Clé API |
| --- | --- | --- | --- |
| 7 | Hybrid | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/46e8b72a-8602-4594-bb9a-7efa37150d8c/chat` | `H515-i_Q3NL5NePQRtUHbFp2nXxbN1PDeDPzhR1YSlc` |
| 8 | Dense | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/dd009eab-f511-4e55-a7c9-6c01d28d1e97/chat` | `PUUUkajaJx3C1FetrS32UeNwBufzxYBdMmYOYgIJneg` |
| 9 | Sparse | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/2d12f42c-84da-4ce2-a068-b8e5a23d10dd/chat` | `kq3_wQ9qKTj_tAizGgwS6GeJO8GSj7tRTzmb49slU9o` |

## Groupe 4 - Recursive / BGE-M3 (base `steve_axe1_recursive_bgem3`)

| # | Recherche | URL | Clé API |
| --- | --- | --- | --- |
| 10 | Hybrid | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/b45ff104-ca35-4056-b0c7-4b9ca263efee/chat` | `zJwd2G7mY40YL1K-Mpxng_-NLEuNNuwHE_JwxQCdVlo` |
| 11 | Dense | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/d2b7e4e2-1497-4dfe-958e-770820cf32c1/chat` | `_XCnx718kGafTBcbMU4YSxKVm7yClLUDU7Ddxk6MEnU` |
| 12 | Sparse | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/2059c6d7-c745-49fb-a70e-77c6ffdf37bc/chat` | `kRI1C7c7laFHxVf714EA2jhAPHdnjn3y1I6nca15i0o` |

## Configuration bonus (13e endpoint - Rerank Cross-Encoder)

Workflow `steve_axe1_recursive_bgem3_hybrid_rerank` sur la base `steve_axe1_recursive_bgem3` : `Vector Retrieval (Hybrid, alpha=0.5, top_k=20)` suivi de `Rerank (BAAI/bge-reranker-v2-m3, top_k=10)`.

| # | Recherche | URL | Clé API |
| --- | --- | --- | --- |
| Bonus | Hybrid + Rerank | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/fd40064c-ab2d-4d50-a430-205c16978f43/chat` | `zIx0adTPhrOzCsFSz7iwOFVc3DFH1WEruY685gxkl8k` |

## Captures d'écran des 12 configurations et exécutions DeepFlow (`../images/`)

| # | Configuration / Preuve | Capture d'écran |
| --- | --- | --- |
| 1 | `docling_minilm_hybrid` | `../images/config_01_docling_minilm_hybrid.png` |
| 2 | `docling_minilm_dense` | `../images/config_02_docling_minilm_dense.png` |
| 3 | `docling_minilm_sparse` | `../images/config_03_docling_minilm_sparse.png` |
| 4 | `docling_bge-m3_hybrid` | `../images/config_04_docling_bge-m3_hybrid.png` |
| 5 | `docling_bge-m3_dense` | `../images/config_05_docling_bge-m3_dense.png` |
| 6 | `docling_bge-m3_sparse` | `../images/config_06_docling_bge-m3_sparse.png` |
| 7 | `recursive_minilm_hybrid` | `../images/config_07_recursive_minilm_hybrid.png` |
| 8 | `recursive_minilm_dense` | `../images/config_08_recursive_minilm_dense.png` |
| 9 | `recursive_minilm_sparse` | `../images/config_09_recursive_minilm_sparse.png` |
| 10 | `recursive_bge-m3_hybrid` (Meilleure) | `../images/config_10_recursive_bge-m3_hybrid.png` |
| 11 | `recursive_bge-m3_dense` | `../images/config_11_recursive_bge-m3_dense.png` |
| 12 | `recursive_bge-m3_sparse` | `../images/config_12_recursive_bge-m3_sparse.png` |
| Exec 1 | Résultat JSON attendu (`Q001` sur `recursive_bge-m3_hybrid`) | `../images/resultat_attendu_deepflow.png` |
| Exec 2 | Exécution réussie Docling avec métadonnées (`page`, `headings`) | `../images/execution_02_docling_minilm_hybrid.png` |
| Exec 3 | Exécution réussie `docling_bge-m3_dense` (`method = dense`) | `../images/execution_03_docling_bgem3_dense.png` |
| Exec 4 | Exécution réussie `recursive_bge-m3_sparse` (`method = sparse`) | `../images/execution_04_recursive_bgem3_sparse.png` |
| Exec 5 | Exécution réussie Bonus Rerank (5 nœuds `DONE` + `rerank_score`) | `../images/execution_05_bonus_rerank.png` |
| Exec 6 | Journal global des exécutions (`100 %` de succès) | `../images/execution_06_historique_executions.png` |
| Exec 7 | Exécution d'alimentation KB réussie (`181` chunks BGE-M3 `1024d`) | `../images/execution_07_alimentation_kb_succes.png` |
