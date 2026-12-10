"""Assemblage d'une séance et compte rendu, avec le faux modèle et le journal en mémoire."""

from pathlib import Path

import pytest
from conftest import InMemoryEventLog
from langchain_core.messages import AIMessage

from assemblee.config import Settings
from assemblee.events.log import EventType
from assemblee.llm import LLMCallLimitReached
from assemblee.report import session_report
from assemblee.runner import generic_fake_responses, run_session, start_run
from assemblee.world import World, load_world

WORLD_DIR = Path(__file__).resolve().parents[1] / "monde"
LAW = "abolition_peine_de_mort"


@pytest.fixture(scope="module")
def world() -> World:
    return load_world(WORLD_DIR)


def fake_settings(**overrides) -> Settings:
    return Settings(
        _env_file=None, llm_provider="fake", universe_id="univers-test", **overrides
    )


def test_fake_session_runs_to_the_end(world):
    log = InMemoryEventLog()
    run = run_session(fake_settings(), world, LAW, log)

    assert run.state["result"].adopted is False
    assert run.tracker.calls == 10
    assert len(log.events) == 13
    assert {e.session_id for e in log.events} == {run.session_id}
    assert run.session_id.startswith(LAW)


def test_session_ids_are_unique():
    settings = fake_settings()
    assert start_run(settings, LAW).session_id != start_run(settings, LAW).session_id


def test_report_from_events(world):
    log = InMemoryEventLog()
    run = run_session(fake_settings(), world, LAW, log)
    report = session_report(world, log.read("univers-test", run.session_id))

    assert world.law(LAW).title in report
    assert report.count("Intervention de test (mode fake).") == 5
    assert f"{world.group('centre').name} (27 sièges) : Abstention." in report
    assert "Abstentions : 100" in report
    assert "La loi est REJETÉE." in report
    assert "Actions refusées" not in report


def test_report_lists_refused_actions(world):
    replies = generic_fake_responses(len(world.groups))
    # Le premier orateur répond d'abord sans appeler d'outil.
    replies.insert(0, AIMessage(content="Je ne sais pas."))
    log = InMemoryEventLog()
    run = run_session(fake_settings(), world, LAW, log, fake_responses=replies)
    report = session_report(world, log.read("univers-test", run.session_id))

    assert "## Actions refusées" in report
    assert "essai 1" in report
    assert "parler_en_seance" in report


def test_call_limit_keeps_tracker_and_partial_report(world):
    settings = fake_settings(max_llm_calls=3)
    log = InMemoryEventLog()
    run = start_run(settings, LAW)
    with pytest.raises(LLMCallLimitReached):
        run_session(settings, world, LAW, log, run)

    assert run.tracker.calls == 3
    events = log.read("univers-test", run.session_id)
    assert [e.event_type for e in events].count(EventType.SPEECH) == 3
    assert "Séance interrompue avant le résultat." in session_report(world, events)
