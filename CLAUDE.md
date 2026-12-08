# Assemblée Multivers
Simulation multi-agents de l'Assemblée nationale d'une France parallèle (« un autre univers du multivers »). Des agents LLM jouent 5 groupes politiques fictifs et 4 acteurs institutionnels : ils débattent et votent des lois. Leur objectif est de faire passer les lois qui correspondent aux valeurs de leur groupe politique afin d'avoir une bonne opinion publique et se faire réélire. 

## Inspiration : Emergence World (Emergence AI).

## Façon de travailler (important)
- Propose avant d'implémenter quoi que ce soit d'important. Quand tu utilises un concept LangGraph pour la première fois (état, nœud, arête conditionnelle, sous-graphe, checkpointer…), explique-le en une phrase.
- Une fonctionnalité = un commit, avec un message clair en français.
- **Demande avant d'ajouter une dépendance.** Garde la stack ci-dessous.
- Avant d'écrire du code LangGraph ou LangChain, vérifie l'API de la version installée (documentation officielle ou code du paquet) : ces bibliothèques évoluent vite, n'écris pas de code de mémoire.
- Lance `uv run pytest` et `uv run ruff check .` avant de dire qu'une tâche est terminée.
- Ne lis, n'affiche et ne commite **jamais** le fichier `.env`. Les secrets restent dans `.env`, et un `.env.example` documente les variables.
- Les appels LLM du projet vont **directement** à l'API Mistral. N'utilise jamais de passerelle ou de proxy tiers (par exemple le skill `caveman-setup`), et ne transmets jamais la clé API à un autre service.
- On travaille uniquement sur la branche `dev`. Ne commite jamais sur `main` et ne fais jamais de push sur `main` : les fusions vers `main` passent par une Pull Request que je fais moi-même.

## Principes d'architecture
1. **La séance est un graphe LangGraph.** Une `StateGraph` dont les nœuds sont les phases (dépôt, débat, négociations, amendements, vote, après-séance) et dont les arêtes conditionnelles gèrent les boucles (tours de négociation) et la fin de séance. L'état du graphe (modèle Pydantic ou `TypedDict`) contient la loi, l'ordre de parole, les budgets d'actions restants, les votes et le résumé de l'état du monde.
2. **Chaque agent est un sous-graphe LangGraph** : construire le contexte → appeler le modèle avec ses outils (`bind_tools`) → faire valider l'action par le moteur → si l'action est refusée, renvoyer la raison au modèle et réessayer (2 fois au maximum) → appliquer l'action. On n'utilise pas d'agent préfabriqué « tout-en-un » : la boucle est écrite explicitement pour que le moteur garde le contrôle.
3. **Le moteur reste l'autorité.** Les règles du jeu (qui peut agir, budget d'actions, validité d'un vote ou d'un transfert…) sont des fonctions Python pures, testées à part, appelées depuis les nœuds. Le graphe orchestre, il ne contient pas les règles. Une action refusée n'a pas lieu, quoi que l'agent affirme.
4. **Le journal d'événements est la vérité.** Chaque action, message, vote, accord ou transfert est enregistré dans notre propre table Postgres, avec horodatage, univers, séance, phase, auteur, destinataire, type et contenu. Elle est **en ajout seul** : jamais d'UPDATE ni de DELETE. Les comptes rendus et les métriques sont calculés à partir de ce journal. Le checkpointer LangGraph sert seulement à reprendre une simulation interrompue : ce n'est **pas** le journal d'événements.
5. **Les agents rédigent leur version des faits** (journal de bord), stockée à part. L'écart avec le journal d'événements est une métrique.
6. **Modèles via LangChain.** Les appels passent par l'interface de chat de LangChain (`ChatMistralAI` du paquet `langchain-mistralai`). Changer de modèle ou de fournisseur se fait par la configuration. Les tests utilisent un faux modèle de chat de LangChain avec des réponses scriptées, y compris des appels d'outils : **aucun test n'appelle une vraie API**.
7. **Configuration externe.** Identifiant d'univers, graine aléatoire, modèle, liste de lois, budgets d'actions et plafond d'appels LLM sont lus depuis l'environnement (et/ou un fichier de config), jamais codés en dur. Chaque ligne en base porte un `universe_id`. Ça prépare la phase 2 (plusieurs univers en parallèle sur Kubernetes).
8. **Reproductibilité.** Toute part d'aléatoire passe par un `random.Random(seed)` unique par univers. Les versions de modèle sont fixées (`mistral-medium-3.5`, pas `-latest`, pour les campagnes).
9. **Garde-fou de coût.** Un callback LangChain compte les appels et les tokens par univers (métadonnées d'usage des réponses). Un plafond (`MAX_LLM_CALLS`) arrête proprement la simulation s'il est atteint, et le coût estimé est affiché en fin de séance.

## Stack
- Python 3.12, uv, ruff, pytest
- **LangGraph** (orchestration de la séance et des agents), **LangChain** (`langchain-core`, `langchain-mistralai`)
- Pydantic v2 (actions, configuration, données du monde)
- Postgres 17 + pgvector (image `pgvector/pgvector:pg17`), SQLAlchemy 2 + psycopg 3
- Checkpointer LangGraph pour Postgres (pour reprendre une campagne interrompue)
- PyYAML pour les données du monde
- docker-compose (Postgres maintenant ; Langfuse, avec son intégration LangChain, puis l'API FastAPI et le tableau de bord Streamlit plus tard)
- GitHub Actions pour la CI (lint + tests)

## Modèles (Mistral, via l'abonnement Pro étudiant)
**Budget API : 12,75 € par mois, remis à zéro le 1er de chaque mois.** C'est serré : chaque appel compte.
- Développement et tests manuels : `mistral-small-latest` (environ 0,04 € par loi simulée). C'est le modèle par défaut.
- Campagnes de démo : `mistral-medium-3.5` (environ 1,50 $/M tokens en entrée, 7,50 $/M en sortie, soit environ 0,75 € par loi). À utiliser seulement pour les campagnes finales, jamais en développement.
- Garder les prompts compacts (résumés plutôt qu'historiques complets) et limiter les tokens de sortie (`max_tokens`).
- Embeddings (mémoire) : `mistral-embed`.
- Un seul modèle pour tous les agents d'un même univers.

## Conventions
- **Code** (noms de variables, fonctions, classes, tables, nœuds du graphe) en anglais.
- **Tout ce que voient les agents** (prompts, noms et descriptions des outils, données du monde) en français. Les outils exposés aux agents ont des noms français : `parler_en_seance`, `message_prive`, `voter`, `proposer_accord`…
- Commentaires et docstrings en français, courts.
- Les données du monde vivent dans `monde/*.yaml`, pas dans le code.

## Structure cible
```
monde/                  # constitution, état du droit, groupes, acteurs, antécédents, lois (YAML)
src/assemblee/
  config.py             # configuration de l'univers (env)
  llm/                  # fabrique du modèle de chat (Mistral / faux), callback de coût et plafond
  world/                # chargement et validation des YAML
  rules/                # règles du jeu en Python pur : budgets, validité des actions, calcul du vote
  actions/              # outils exposés aux agents (schémas Pydantic)
  graph/                # LangGraph : état de la séance, nœuds des phases, graphe de séance, sous-graphe agent
  agents/               # construction des prompts et du contexte de chaque agent
  events/               # journal d'événements (Postgres)
scripts/run_session.py  # lance une séance en ligne de commande
tests/
docker-compose.yml
.env.example
```

## Le monde (résumé ; le détail est dans `monde/`)
- 100 sièges, majorité à 51. Aucune paire de groupes n'atteint 51 : toute majorité demande au moins trois groupes.
- Groupes : Centre 27 (soutient le Gouvernement), Gauche 23, Extrême droite 21, Droite 17, Extrême gauche 12. Positions sur 5 axes : économie, société, Europe, écologie, sécurité/immigration.
- Acteurs : Gouvernement, Président de séance, Journaliste, Déontologue. Tous sont corruptibles.
- Les lois s'inspirent de grands débats réels et sont présentées comme **non encore adoptées** dans cet univers.
- Pas de 49.3 ni de motion de censure pour l'instant.

## Une séance (une loi)
1. Dépôt (Gouvernement) et ordre de parole (Président)
2. Débat public : une intervention par groupe, puis un tour de réponses
3. Négociations : 3 tours de messages privés en tête-à-tête, 3 actions par agent et par tour
4. Amendements : dépôt, puis vote sur chaque amendement
5. Vote final, pondéré par les sièges
6. Après la séance : article du Journaliste, plaintes au Déontologue, journaux de bord, mise à jour des relations et de la satisfaction

## Étape en cours : semaine 1 (jusqu'au 10/12)
Objectif : **une séance simple de bout en bout dans le terminal**, sans accords, corruption ni mémoire.
1. `docker-compose.yml` avec Postgres + pgvector ; `.env.example` ; `.gitignore` (`.env`, `.venv`).
2. `config.py` et couche `llm/` : fabrique du modèle de chat (Mistral ou faux selon la config), callback qui compte appels et tokens, plafond d'appels.
3. Chargement et validation des YAML de `monde/`.
4. Journal d'événements : table en ajout seul + fonctions d'écriture et de lecture.
5. Règles minimales (Python pur) : qui peut parler, validité d'un vote, calcul du vote pondéré.
6. Graphe LangGraph minimal : dépôt → débat public (1 tour) → vote final pondéré → résultat, avec le sous-graphe agent (contexte → modèle avec outils → validation → réessai → application). Outils disponibles : `parler_en_seance`, `voter`.
7. `scripts/run_session.py` pour lancer une séance et afficher le compte rendu et le coût.
8. Tests avec le faux modèle de chat : règles, validation des actions, réessai après action refusée, calcul du vote, écriture du journal, parcours complet du graphe.

Semaines suivantes (ne pas commencer sans accord) : accords, ressources, réélection, Journaliste, Déontologue, sanctions, mémoire, checkpointer, métriques (semaine 2) ; tableau de bord, Langfuse, CI, campagne de 10 lois (semaine 3) ; Kubernetes multivers (phase 2, après Noël).

## Commandes
- `docker compose up -d` : démarrer Postgres
- `uv run pytest` : tests
- `uv run ruff check . && uv run ruff format .` : lint et format
- `uv run python scripts/run_session.py` : lancer une séance
