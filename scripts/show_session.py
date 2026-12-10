"""Réaffiche une séance depuis le journal (lecture seule, aucun appel LLM).

uv run python scripts/show_session.py                 # liste des séances
uv run python scripts/show_session.py --seance ID     # compte rendu d'une séance
"""

import argparse
import sys

from pydantic import ValidationError
from sqlalchemy.exc import OperationalError

from assemblee.config import Settings
from assemblee.events import EventLog, make_engine
from assemblee.report import session_report, sessions_overview
from assemblee.world import load_world


def main() -> int:
    parser = argparse.ArgumentParser(description="Relit une séance dans le journal.")
    parser.add_argument("--seance", help="identifiant de la séance (session_id)")
    parser.add_argument(
        "--univers", help="identifiant d'univers (défaut : UNIVERSE_ID)"
    )
    args = parser.parse_args()

    try:
        # Aucun appel LLM ici : la clé Mistral n'est pas nécessaire.
        settings = Settings(llm_provider="fake")
    except ValidationError as error:
        messages = "; ".join(e["msg"] for e in error.errors())
        print(f"Configuration invalide : {messages}", file=sys.stderr)
        return 1
    universe_id = args.univers or settings.universe_id
    log = EventLog(make_engine(settings.database_url))

    try:
        events = log.read(universe_id, session_id=args.seance)
    except OperationalError:
        print("Postgres injoignable : lancez `docker compose up -d`.", file=sys.stderr)
        return 1

    if args.seance is None:
        print(f"Séances de l'univers {universe_id} :")
        print(sessions_overview(events))
        return 0
    if not events:
        print(f"Séance introuvable : {args.seance}", file=sys.stderr)
        return 1
    print(session_report(load_world(settings.world_dir), events))
    return 0


if __name__ == "__main__":
    sys.exit(main())
