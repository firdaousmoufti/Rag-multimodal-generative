# RAG multimodal avec Ollama

Le notebook construit l'index CLIP/ChromaDB. La génération utilise Ollama avec `qwen2.5vl:7b`. L'application propose un RAG direct et un agent LangChain séparé du RAG par un serveur MCP local.

## Installation

Il faut Python 3.11 ou plus, Ollama lancé et le modèle `qwen2.5vl:7b` disponible. Dans un environnement virtuel fonctionnel, installez les dépendances du projet :

```powershell
pip install -e .
```

Ouvrez `rag_multimodal_agentique.ipynb` depuis le dossier du projet et exécutez dans l'ordre les cellules d'extraction et d'indexation. Le service réutilise la collection `chroma_pdf/pdf_clip_vit_b32`, calculée avec CLIP ViT-B-32 et les poids `laion2b_s34b_b79k` ; ne pas changer de modèle d'embedding pour une collection existante. Les fichiers extraits doivent rester accessibles depuis le projet.

## Lancement

Dans un premier terminal, pour le mode agent :

```powershell
python serveur_mcp.py
```

Dans un second terminal :

```powershell
streamlit run app.py
```

Le mode RAG direct accepte une question et, facultativement, une image de recherche. Le mode agent recherche par question textuelle à travers MCP. L'agent utilise l'outil MCP pour interroger le RAG ; son choix d'outil dépend du modèle. Le serveur écoute uniquement sur `127.0.0.1:8000` par défaut.

La variable `OLLAMA_MODEL` permet de choisir un autre modèle local multimodal ; `OLLAMA_URL` configure l'URL compatible OpenAI du RAG et `MCP_URL` celle du serveur. Le modèle de l'agent doit également prendre en charge les appels d'outils. Les sorties sauvegardées dans le notebook peuvent provenir d'exécutions antérieures : relancez les cellules pour les actualiser.

Le mode agent utilise par défaut `llama3.1:8b` pour les appels d'outils, séparément de `qwen2.5vl:7b`, qui analyse les sources multimodales. Télécharger le modèle agent une seule fois avec `ollama pull llama3.1:8b`. Pour choisir un autre modèle compatible avec les outils, définir `OLLAMA_AGENT_MODEL` avant le lancement de Streamlit.

Si Ollama signale que le contexte est trop petit, réduisez le nombre de résultats ou augmentez la taille de contexte dans sa configuration. Le premier chargement de CLIP peut nécessiter le téléchargement des poids.
