# Plan de développement du RAG multimodal agentique

## 1. Objet du projet

L’objectif est de concevoir une application Python capable d’extraire le texte et les images de l’article PDF *Attention is all you need*, de les représenter dans un espace vectoriel commun, puis de les rechercher au moyen de requêtes textuelles ou visuelles. Cette recherche sera exposée comme un outil utilisable par un agent IA suivant un cycle ReAct et orchestré par un graphe LangGraph.

Le plan couvre la conception, l’implémentation, les tests et la documentation. Aucun code fonctionnel ne sera développé avant validation de ce plan.

## 2. Analyse du cahier des charges

### 2.1 Objectifs

- Construire un pipeline RAG multimodal à partir d’un document PDF.
- Extraire le texte intégral et les images du document, en conservant leur page d’origine.
- Produire des embeddings compatibles entre texte et image dans un espace latent commun.
- Indexer ces représentations dans une base vectorielle avec des métadonnées exploitables.
- Permettre une recherche par texte ou par image selon la similarité cosinus.
- Rendre la recherche disponible à un agent sous la forme d’un outil documenté.
- Construire un agent capable de décider quand utiliser l’outil et de générer une réponse à partir des contextes récupérés.
- Valider le comportement sur des requêtes nécessitant une recherche multimodale ou hybride.

### 2.2 Fonctionnalités attendues

1. **Extraction**
   - Lecture du PDF source.
   - Extraction du texte par page ou par fragments.
   - Découpage en chunks avec une taille et un chevauchement configurables.
   - Extraction et sauvegarde des images avec un nom stable.
   - Conservation de la page, du document source et du chemin de chaque image.

2. **Vectorisation**
   - Chargement d’un modèle multimodal de type CLIP, par exemple ViT-B-32 via `open_clip`.
   - Encodage séparé des textes et des images.
   - Normalisation L2 des vecteurs.
   - Gestion du traitement par lots et du choix CPU/GPU.

3. **Indexation**
   - Initialisation d’un index vectoriel persistant.
   - Calcul d’un identifiant SHA-256 du PDF pour détecter une nouvelle version.
   - Réindexation idempotente d’un document inchangé ou modifié.
   - Stockage des vecteurs, identifiants, contenus et métadonnées.

4. **Retrieval**
   - Requête texte ou image.
   - Calcul ou utilisation de la similarité cosinus sur des vecteurs normalisés.
   - Retour des `k` meilleurs résultats.
   - Affichage des scores, extraits textuels, pages et aperçus des images.
   - Filtrage éventuel par type de contenu ou page.

5. **Outil agentique**
   - Encapsulation du retriever dans `retriever_tool`.
   - Description claire du rôle de l’outil, de ses entrées et de ses sorties.
   - Métadonnées permettant au LLM de choisir une recherche texte, image ou hybride.

6. **Agent**
   - Séparation conceptuelle entre le cerveau (`MIND`, LLM) et le corps (`BODY`, recherche).
   - Boucle ReAct : raisonnement, action, observation, réponse.
   - Graphe d’exécution compilé avec LangGraph.
   - Réponse finale fondée sur les contextes récupérés, avec références de page.

7. **Tests et validation**
   - Requêtes textuelles simples.
   - Requêtes image vers texte et texte vers image.
   - Requêtes complexes nécessitant plusieurs appels ou une recherche hybride.
   - Vérification de la décision d’appeler l’outil, des contextes récupérés et de la réponse finale.

### 2.3 Contraintes identifiées

- Le projet est Python et exige actuellement Python `>=3.11` dans `pyproject.toml`.
- Le dépôt est encore un squelette : `main.py` affiche uniquement un message et `README.md` est vide.
- La seule dépendance déclarée est `ipykernel`; les dépendances applicatives restent à définir.
- Le document de référence demande un pipeline multimodal, donc le traitement des images doit rester un cas de première classe et ne pas être réduit à une simple illustration.
- Les vecteurs texte et image doivent être comparables dans le même espace avant le calcul de similarité.
- L’indexation doit être reproductible et éviter les doublons lors des relances.
- Les modèles et les poids peuvent être volumineux : le fonctionnement CPU doit être prévu, tout en permettant l’accélération GPU si elle est disponible.
- Les secrets et clés d’API ne doivent pas être codés en dur.
- Les sorties de recherche doivent rester traçables jusqu’au document, à la page et au fichier image.

## 3. Architecture technique proposée

### 3.1 Vue d’ensemble

```text
PDF source
   |
   v
Extraction texte + images
   |
   v
Chunks et assets normalisés
   |
   v
Encodeur multimodal CLIP
   |
   v
Embeddings normalisés
   |
   v
Index vectoriel persistant <---- identifiant SHA-256 du document
   |
   +--> API de recherche texte/image/hybride
              |
              v
        retriever_tool
              |
              v
      Agent LangGraph / ReAct
              |
              v
       Réponse avec sources
```

### 3.2 Découpage proposé du code

Le code sera organisé en modules à responsabilité unique, par exemple :

```text
src/rag_multimodal/
├── config.py          # paramètres, chemins, variables d’environnement
├── models.py          # modèles de données et métadonnées
├── extraction.py      # lecture PDF, texte, chunks et images
├── embeddings.py      # chargement CLIP, encodage, normalisation
├── index.py           # hash, persistance et opérations d’indexation
├── retrieval.py       # requêtes, similarité et résultats
├── tools.py           # retriever_tool et schémas d’entrée/sortie
├── agent.py           # graphe LangGraph et boucle ReAct
└── cli.py             # commandes d’ingestion, recherche et démonstration
tests/
├── test_extraction.py
├── test_embeddings.py
├── test_index.py
├── test_retrieval.py
└── test_agent.py
data/
├── raw/               # PDF fourni, non versionné si nécessaire
├── extracted/         # images et artefacts d’extraction
└── index/             # persistance de l’index local
```

Les interfaces entre modules seront définies autour de modèles explicites : `DocumentChunk`, `ImageAsset`, `EmbeddingRecord` et `SearchResult`. Chaque résultat portera au minimum un identifiant, un score, un type (`text` ou `image`), une page, le contenu ou le chemin de l’image, ainsi que l’identifiant du document.

### 3.3 Flux d’ingestion

1. Vérifier l’existence et la lisibilité du PDF.
2. Calculer son SHA-256.
3. Extraire texte et images dans un répertoire associé au hash.
4. Créer des chunks texte avec les métadonnées de page.
5. Encoder les chunks et les images par lots.
6. Normaliser les vecteurs.
7. Insérer ou remplacer les enregistrements de l’index de manière idempotente.
8. Écrire un manifeste d’ingestion contenant le hash, le modèle, les paramètres et les compteurs.

### 3.4 Flux de recherche et d’agent

1. Recevoir une question texte, une image ou une demande hybride.
2. Encoder la requête avec le même modèle CLIP que celui utilisé à l’indexation.
3. Interroger l’index et récupérer les meilleurs résultats.
4. Retourner des résultats lisibles et traçables au `retriever_tool`.
5. L’agent détermine s’il doit appeler l’outil et avec quel type de requête.
6. Le graphe exécute les actions et observations jusqu’à obtenir un contexte suffisant ou atteindre une limite d’itérations.
7. Le LLM rédige la réponse finale en citant les pages et les éléments récupérés.

## 4. Technologies proposées et justification

| Besoin | Technologie proposée | Justification |
|---|---|---|
| Langage | Python 3.11+ | Cohérent avec le projet existant et l’écosystème RAG/ML. |
| Gestion du projet | `pyproject.toml` + `uv` | Déjà présent via `uv.lock`, reproductible et simple à maintenir. |
| Extraction PDF | PyMuPDF (`fitz`) | Extraction de texte par page et extraction native des images avec de bonnes performances. |
| Traitement image | Pillow | Ouverture, conversion, validation et préparation des images. |
| Embeddings multimodaux | `open_clip_torch` | Accès à des modèles CLIP texte/image dans un espace partagé, avec exécution CPU/GPU. |
| Calcul tensoriel | PyTorch | Runtime standard des modèles CLIP et gestion du device. |
| Index vectoriel | ChromaDB en première option | Persistance locale, métadonnées et recherche intégrées, adaptées à un projet pédagogique. |
| Alternative index | FAISS | Option plus bas niveau et performante si le besoin de contrôle ou de légèreté l’impose. |
| Agent | LangGraph + composants LangChain | Graphe explicite, état contrôlable et intégration naturelle des tools/ReAct. |
| Validation | pytest | Tests unitaires, tests d’intégration et fixtures reproductibles. |
| Interface initiale | CLI Python | Démonstration reproductible de l’ingestion, de la recherche et de l’agent sans coupler trop tôt une interface graphique. |
| Configuration | `.env`/variables d’environnement | Séparation des paramètres et des secrets du code source. |

ChromaDB est recommandé pour la première version car il facilite la persistance des métadonnées et la démonstration. Une couche d’abstraction `VectorStore` permettra de remplacer ChromaDB par FAISS sans modifier l’extraction, les embeddings ou l’agent.

Le modèle CLIP est adapté à la recherche de similarité texte-image, mais il ne suffit pas à lui seul pour générer une réponse rédigée. Le LLM utilisé par l’agent sera donc un composant distinct. Le choix final dépendra de l’environnement disponible : API distante avec clé, modèle local ou endpoint fourni par l’école.

## 5. Phases et tâches de développement

### Phase 0 — Clarification et préparation

- Valider le présent plan.
- Récupérer le PDF exact *Attention is all you need* et définir son emplacement attendu.
- Choisir le fournisseur et le modèle LLM.
- Décider entre fonctionnement local uniquement et utilisation d’une API.
- Confirmer si une interface CLI suffit pour le livrable ou si une interface web/notebook est exigée.
- Définir les contraintes matérielles : CPU, GPU, mémoire et durée maximale acceptable.
- Compléter `pyproject.toml` avec les dépendances validées.

**Sortie :** décision d’architecture et environnement exécutable.

### Phase 1 — Fondations du projet

- Créer le package `src/rag_multimodal`.
- Définir la configuration, les chemins et les modèles de données.
- Définir la convention de logs et les erreurs métier.
- Préparer les répertoires de données sans versionner les artefacts lourds.
- Ajouter une commande de vérification de l’environnement.

**Critère de sortie :** le projet s’importe correctement et la configuration signale clairement les éléments manquants.

### Phase 2 — Extraction PDF multimodale

- Implémenter l’extraction du texte par page.
- Implémenter le découpage configurable en chunks.
- Extraire les images et les sauvegarder avec des noms déterministes.
- Associer page, index, dimensions, format et chemin à chaque asset.
- Générer un manifeste d’extraction.
- Ajouter des tests sur un petit PDF fixture.

**Critère de sortie :** le nombre de pages, chunks et images est contrôlable et chaque élément est traçable à une page.

### Phase 3 — Embeddings et normalisation

- Charger le modèle CLIP avec sélection automatique CPU/GPU.
- Implémenter l’encodage texte et image par lots.
- Normaliser les embeddings L2.
- Gérer les erreurs d’image, les lots vides et les ressources mémoire.
- Ajouter des tests de dimensions, de norme et de compatibilité texte/image.

**Critère de sortie :** tous les records indexables disposent de vecteurs de même dimension et de norme proche de 1.

### Phase 4 — Indexation persistante

- Calculer le hash SHA-256 du PDF.
- Définir le schéma des collections et métadonnées.
- Implémenter l’insertion par lots.
- Gérer la réindexation et l’absence de doublons.
- Ajouter la persistance locale et une commande d’inspection de l’index.
- Tester le comportement après deux ingestions identiques et après modification du PDF.

**Critère de sortie :** l’index peut être reconstruit de façon reproductible et les sources restent disponibles.

### Phase 5 — Recherche multimodale

- Implémenter la recherche texte et image.
- Implémenter le classement par similarité cosinus.
- Ajouter `top_k`, filtres et seuil éventuel.
- Formater les résultats avec scores, pages, extraits et aperçus.
- Ajouter une recherche hybride avec fusion et déduplication des résultats.

**Critère de sortie :** les requêtes texte et image renvoient des résultats pertinents et inspectables.

### Phase 6 — Tool et agent ReAct

- Définir le schéma d’entrée du `retriever_tool`.
- Rédiger sa description et ses règles d’utilisation.
- Construire l’état du graphe LangGraph.
- Implémenter les nœuds de décision, d’appel d’outil, d’observation et de réponse.
- Ajouter une limite d’itérations et une gestion des erreurs.
- Exposer les sources dans la réponse finale.

**Critère de sortie :** l’agent choisit l’outil lorsqu’il en a besoin, exploite l’observation retournée et répond avec des références vérifiables.

### Phase 7 — Tests, évaluation et documentation

- Ajouter les tests unitaires des modules.
- Ajouter les tests d’intégration sur l’ensemble ingestion → retrieval.
- Ajouter les tests agentiques avec LLM réel ou stub déterministe.
- Préparer un jeu de requêtes couvrant texte, image et hybride.
- Évaluer la pertinence des résultats et documenter les limites.
- Mettre à jour `README.md` avec installation, configuration, commandes et exemples.
- Préparer une démonstration reproductible et une procédure de réinitialisation de l’index.

**Critère de sortie :** une nouvelle personne peut installer, indexer, rechercher et lancer la démonstration en suivant le README.

## 6. Livrables prévus

- Code source modulaire du pipeline RAG multimodal.
- Configuration et dépendances reproductibles dans `pyproject.toml` et `uv.lock`.
- Commandes d’ingestion, de recherche et d’exécution de l’agent.
- Index vectoriel local ou procédure de reconstruction de l’index.
- Artefacts d’extraction : manifeste, chunks et images générées.
- Tests unitaires et d’intégration.
- Jeu de requêtes et résultats de validation.
- `README.md` documentant l’installation, la configuration, l’utilisation et les limites.
- Documentation d’architecture et décisions techniques si nécessaire.

## 7. Stratégie de tests et critères d’acceptation

### Tests techniques

- Le PDF absent produit une erreur explicite et actionnable.
- Un même PDF produit le même hash et des identifiants stables.
- Une seconde ingestion ne crée pas de doublons.
- Les chunks contiennent une page et un identifiant source.
- Les images extraites sont lisibles et reliées à leur page.
- Les embeddings texte/image ont une dimension commune et sont normalisés.
- `top_k` est respecté et les scores sont ordonnés.
- Une recherche vide, une image invalide et un index absent sont gérés proprement.
- Le graphe s’arrête en cas d’échec ou de dépassement de la limite d’itérations.

### Tests fonctionnels

- Une question sur le contenu textuel récupère les pages pertinentes.
- Une requête texte peut retrouver une image conceptuellement proche.
- Une image extraite peut retrouver son contexte ou des éléments visuellement proches.
- Une requête hybride déclenche les recherches nécessaires et fusionne les résultats.
- La réponse finale distingue les faits issus du contexte et les éléments non trouvés.
- Chaque réponse cite les pages ou assets utilisés.

## 8. Informations manquantes ou ambiguës

Les points suivants doivent être confirmés avant l’implémentation :

1. **PDF source :** le fichier *Attention is all you need.pdf* n’est pas présent dans le dépôt. Où doit-il être fourni et doit-il être inclus dans le dépôt ou ignoré par Git ?
2. **LLM de génération :** quel fournisseur et quel modèle faut-il utiliser ? Une clé API, un endpoint local ou un modèle local est-il disponible ?
3. **Framework agentique :** LangGraph est recommandé dans le plan ; LangChain doit-il être utilisé directement ou uniquement comme intégration ?
4. **Base vectorielle :** ChromaDB est proposé par défaut ; FAISS est-il imposé par l’environnement ou le cours ?
5. **Interface attendue :** CLI, notebook Jupyter, application web ou plusieurs de ces interfaces ?
6. **Définition de “recherche hybride” :** faut-il fusionner explicitement des résultats texte et image, ou seulement permettre à l’agent de lancer deux recherches successives ?
7. **Paramètres d’évaluation :** quelles valeurs de `top_k`, taille de chunk, chevauchement et seuil de similarité sont attendues ?
8. **Niveau de génération :** la réponse doit-elle seulement restituer les résultats ou produire une synthèse argumentée avec citations ?
9. **Contraintes matérielles :** GPU disponible, mémoire maximale et temps d’exécution cible pour le modèle CLIP ?
10. **Livrables pédagogiques :** faut-il fournir un rapport, une présentation, des captures d’écran ou uniquement le dépôt et une démonstration ?
11. **Confidentialité et réseau :** l’utilisation de services externes est-elle autorisée, ou le projet doit-il fonctionner hors ligne après téléchargement des modèles ?
12. **Tests de référence :** existe-t-il un jeu de questions/réponses ou une grille de notation fournie par l’enseignant ?

## 9. Décisions proposées pour démarrer après validation

En l’absence de contrainte contraire, les choix de départ seront : Python 3.11, PyMuPDF, Pillow, PyTorch, `open_clip_torch` avec ViT-B-32, ChromaDB persistant localement, LangGraph pour l’orchestration et une CLI pour la première démonstration. Les paramètres seront configurables et la couche d’indexation conservera une interface permettant de remplacer ChromaDB par FAISS.

La première implémentation devra commencer par la Phase 0 et la Phase 1, puis être validée par une petite ingestion avant d’ajouter l’agent. Chaque phase fera l’objet d’une explication des choix, de tests ciblés et d’une validation avant de poursuivre.
