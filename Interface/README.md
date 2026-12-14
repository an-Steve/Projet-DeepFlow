# Interface Streamlit — Assistant RAG Université Paris 8 (DSIN)

Interface conversationnelle permettant de poser une question sur le corpus **Guide de l'étudiant 2026–2027** et d'obtenir une réponse sourcée via les workflows **DeepFlow** (ou en mode secours local sur le PDF si le serveur est hors ligne).

## Lancement

Depuis la racine du projet (`ProjetDeepFlow/`) :

### Option 1 — En ligne de commande (recommandée)

```powershell
pip install -r Interface/requirements.txt
python -m streamlit run Interface/app.py
```

### Option 2 — Script de lancement Windows

Double-cliquez sur `Interface/lancer_interface.bat` ou exécutez :

```powershell
.\Interface\lancer_interface.bat
```

*(Le script crée automatiquement `%USERPROFILE%\.streamlit\credentials.toml` si besoin afin d'éviter l'invite `Email:` au premier lancement.)*

### Accès dans le navigateur

Ouvrez l'URL affichée dans le terminal (par défaut **`http://localhost:8501`**, ou `8502` si le port `8501` est déjà utilisé).

## Fichiers

- `app.py` : interface utilisateur Streamlit (thème Clair/Sombre, interface bilingue FR/EN, sélection des 4 workflows DeepFlow avec infobulle d'aide, réglage `top_k` et seuil d'abstention `rerank_score`, exemples cliquables, questions de suivi suggérées, boutons Copier/Partager/Télécharger/Avis, affichage des sources et aperçus PDF avec surlignage).
- `rag_engine.py` : client SSE DeepFlow, moteur de synthèse extractive / LLM optionnel, détection hors-corpus par `rerank_score` et résolution des pages PDF via `pymupdf`.
- `lancer_interface.bat` : lanceur Windows sans invite `Email:`.
- `requirements.txt` : dépendances Python minimales.
