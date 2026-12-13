# Récapitulatif des clés API DeepFlow (Axe 1)

Serveur : `https://sworn-vitamins-crier.ngrok-free.dev`  
Tenant : `9fb2b041-d325-4920-9f52-2e9aa675429e`  
Header d'authentification : `X-API-Key`

## 1. Les 4 endpoints utilisés par l'interface Streamlit (`Interface/rag_engine.py`)

| Workflow | Endpoint URL | Clé API (`X-API-Key`) |
| --- | --- | --- |
| `recursive_bge-m3_hybrid + Rerank` *(Recommandé)* | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/fd40064c-ab2d-4d50-a430-205c16978f43/chat` | `zIx0adTPhrOzCsFSz7iwOFVc3DFH1WEruY685gxkl8k` |
| `recursive_bge-m3_hybrid` *(Rapide, sans Rerank)* | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/b45ff104-ca35-4056-b0c7-4b9ca263efee/chat` | `zJwd2G7mY40YL1K-Mpxng_-NLEuNNuwHE_JwxQCdVlo` |
| `recursive_bge-m3_sparse` *(BM25 ultra-rapide)* | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/2059c6d7-c745-49fb-a70e-77c6ffdf37bc/chat` | `kRI1C7c7laFHxVf714EA2jhAPHdnjn3y1I6nca15i0o` |
| `docling_bge-m3_hybrid` *(Métadonnées page/section)* | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/2900ba60-eb5b-4610-9e22-3cf4c8de35d1/chat` | `zh6NvX0aP8e1U8SVx0pcQp4OhOS0-peSQ9XAn_PYLAA` |

## 2. Toutes les 13 configurations (12 + 1 bonus Rerank)

| # | Configuration | Base (KB) | Endpoint URL | Clé API (`X-API-Key`) |
| --- | --- | --- | --- | --- |
| 1 | `docling_minilm_hybrid` | `bsh_axe1` | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/52353a10-6547-4385-8c7a-5c289cc8e57c/chat` | `JbJUWIqF0Vq8B6JtwYeZlKR-a7PrI2DT9l8BoBDpflQ` |
| 2 | `docling_minilm_dense` | `bsh_axe1` | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/3545749a-2bfa-462d-8b67-8cc8ac23a10d/chat` | `M7S5THAIRh65aSKe9oHZ6ak4rwDnuScwlOSiRudJOzM` |
| 3 | `docling_minilm_sparse` | `bsh_axe1` | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/1ea48108-9153-44a9-883a-686075fb22f0/chat` | `qfC4aoJGctyFT8N_XbIcqjp1LtkseR5ozL5PKrawi10` |
| 4 | `docling_bge-m3_hybrid` | `steve_axe1_docling_bgem3` | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/2900ba60-eb5b-4610-9e22-3cf4c8de35d1/chat` | `zh6NvX0aP8e1U8SVx0pcQp4OhOS0-peSQ9XAn_PYLAA` |
| 5 | `docling_bge-m3_dense` | `steve_axe1_docling_bgem3` | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/70d669c7-9f28-4bb8-977e-dfd3b097b694/chat` | `uBiQOuJW6IjLlZ1GST1h9z-OOmjwGoXS8x4KChyEPc4` |
| 6 | `docling_bge-m3_sparse` | `steve_axe1_docling_bgem3` | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/b14b15d9-bcf8-4e6c-a357-e28023766876/chat` | `ALTDynrZRSpdNHfHRTU8FRqrLj9lDsKjdcn0zwatqik` |
| 7 | `recursive_minilm_hybrid` | `steve_axe1_recursive_minilm` | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/46e8b72a-8602-4594-bb9a-7efa37150d8c/chat` | `H515-i_Q3NL5NePQRtUHbFp2nXxbN1PDeDPzhR1YSlc` |
| 8 | `recursive_minilm_dense` | `steve_axe1_recursive_minilm` | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/dd009eab-f511-4e55-a7c9-6c01d28d1e97/chat` | `PUUUkajaJx3C1FetrS32UeNwBufzxYBdMmYOYgIJneg` |
| 9 | `recursive_minilm_sparse` | `steve_axe1_recursive_minilm` | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/2d12f42c-84da-4ce2-a068-b8e5a23d10dd/chat` | `kq3_wQ9qKTj_tAizGgwS6GeJO8GSj7tRTzmb49slU9o` |
| 10 | `recursive_bge-m3_hybrid` | `steve_axe1_recursive_bgem3` | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/b45ff104-ca35-4056-b0c7-4b9ca263efee/chat` | `zJwd2G7mY40YL1K-Mpxng_-NLEuNNuwHE_JwxQCdVlo` |
| 11 | `recursive_bge-m3_dense` | `steve_axe1_recursive_bgem3` | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/d2b7e4e2-1497-4dfe-958e-770820cf32c1/chat` | `_XCnx718kGafTBcbMU4YSxKVm7yClLUDU7Ddxk6MEnU` |
| 12 | `recursive_bge-m3_sparse` | `steve_axe1_recursive_bgem3` | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/2059c6d7-c745-49fb-a70e-77c6ffdf37bc/chat` | `kRI1C7c7laFHxVf714EA2jhAPHdnjn3y1I6nca15i0o` |
| Bonus | `recursive_bge-m3_hybrid+rerank` | `steve_axe1_recursive_bgem3` | `https://sworn-vitamins-crier.ngrok-free.dev/api/tenants/9fb2b041-d325-4920-9f52-2e9aa675429e/endpoints/fd40064c-ab2d-4d50-a430-205c16978f43/chat` | `zIx0adTPhrOzCsFSz7iwOFVc3DFH1WEruY685gxkl8k` |
