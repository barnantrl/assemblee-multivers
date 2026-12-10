"""Lance une séance (une loi) et affiche le compte rendu et le coût.

uv run python scripts/run_session.py [--loi ID]
LLM_PROVIDER=fake uv run python scripts/run_session.py   # sans appel à Mistral
"""

import argparse
import sys

from pydantic import ValidationError
from sqlalchemy.exc import OperationalError

from assemblee.config import get_settings
from assemblee.events import EventLog, init_schema, make_engine
from assemblee.llm import LLMCallLimitReached
from assemblee.report import session_report
from assemblee.runner import run_session, start_run
from assemblee.world import WorldError, load_world, select_laws


def main() -> int:
    parser = argparse.ArgumentParser(description="Lance une séance de l'Assemblée.")
    parser.add_argument(
        "--loi", help="identifiant de la loi (défaut : première de LAWS)"
    )
    args = parser.parse_args()

    try:
        settings = get_settings()
    except ValidationError as error:
        messages = "; ".join(e["msg"] for e in error.errors())
        print(f"Configuration invalide : {messages}", file=sys.stderr)
        return 1

    try:
        world = load_world(settings.world_dir)
        law = select_laws(world, [args.loi] if args.loi else settings.laws)[0]
    except (WorldError, IndexError) as error:
        print(f"Loi impossible à charger : {error}", file=sys.stderr)
        return 1

    engine = make_engine(settings.database_url)
    try:
        init_schema(engine)
    except OperationalError:
        print("Postgres injoignable : lancez `docker compose up -d`.", file=sys.stderr)
        return 1
    log = EventLog(engine)

    print(
        f"Univers {settings.universe_id} · graine {settings.seed} · "
        f"modèle {settings.llm_model if settings.llm_provider == 'mistral' else 'fake'}"
    )
    print(f"Séance sur « {law.title} »…\n")

    run = start_run(settings, law.id)
    status = 0
    try:
        run_session(settings, world, law.id, log, run)
    except LLMCallLimitReached as error:
        print(f"Séance arrêtée : {error}\n", file=sys.stderr)
        status = 1

    events = log.read(settings.universe_id, session_id=run.session_id)
    # Le compte rendu, coût compris, est relu depuis le journal.
    print(session_report(world, events))
    print(f"\nSéance {run.session_id}")
    print(
        f"Pour la relire : uv run python scripts/show_session.py --seance {run.session_id}"
    )
    return status


if __name__ == "__main__":
    sys.exit(main())
