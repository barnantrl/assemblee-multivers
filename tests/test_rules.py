"""Tests des règles du jeu, sur le vrai monde."""

import random
from pathlib import Path

import pytest

from assemblee.rules import (
    SPEECH_MAX_CHARS,
    Phase,
    can_speak,
    can_vote,
    make_speaking_order,
    next_speaker,
    tally,
)
from assemblee.world import World, load_world

WORLD_DIR = Path(__file__).resolve().parents[1] / "monde"
ORDER = ["gauche", "centre", "droite", "extreme_droite", "extreme_gauche"]


@pytest.fixture(scope="module")
def world() -> World:
    return load_world(WORLD_DIR)


# --- Ordre de parole ---


def test_speaking_order_is_permutation_of_groups(world):
    order = make_speaking_order(world, random.Random(1))
    assert sorted(order) == sorted(group.id for group in world.groups)


def test_speaking_order_is_reproducible(world):
    assert make_speaking_order(world, random.Random(7)) == make_speaking_order(
        world, random.Random(7)
    )
    orders = {tuple(make_speaking_order(world, random.Random(s))) for s in range(5)}
    assert len(orders) > 1


def test_next_speaker():
    assert next_speaker(ORDER, set()) == "gauche"
    assert next_speaker(ORDER, {"gauche", "centre"}) == "droite"
    assert next_speaker(ORDER, set(ORDER)) is None


# --- Prise de parole ---


def test_can_speak_on_turn():
    assert can_speak(
        "gauche", Phase.DEBATE, ORDER, set(), "Mes chers collègues…"
    ).allowed


@pytest.mark.parametrize(
    ("agent_id", "phase", "spoken", "text"),
    [
        ("gauche", Phase.FINAL_VOTE, set(), "Bonjour"),  # mauvaise phase
        ("journaliste", Phase.DEBATE, set(), "Bonjour"),  # acteur
        ("centre", Phase.DEBATE, set(), "Bonjour"),  # pas son tour
        ("gauche", Phase.DEBATE, {"gauche"}, "Encore"),  # deuxième intervention
        ("gauche", Phase.DEBATE, set(), "   "),  # texte vide
        ("gauche", Phase.DEBATE, set(), "x" * (SPEECH_MAX_CHARS + 1)),  # trop long
    ],
)
def test_can_speak_refusals(agent_id, phase, spoken, text):
    decision = can_speak(agent_id, phase, ORDER, spoken, text)
    assert not decision.allowed
    assert decision.reason


# --- Validité d'un vote ---


def test_can_vote_valid(world):
    assert can_vote("centre", Phase.FINAL_VOTE, world, {}, "pour").allowed


@pytest.mark.parametrize(
    ("agent_id", "phase", "votes", "position"),
    [
        ("centre", Phase.DEBATE, {}, "pour"),  # vote pas ouvert
        ("gouvernement", Phase.FINAL_VOTE, {}, "pour"),  # acteur
        ("centre", Phase.FINAL_VOTE, {"centre": "pour"}, "contre"),  # double vote
        ("centre", Phase.FINAL_VOTE, {}, "peut-être"),  # position invalide
    ],
)
def test_can_vote_refusals(world, agent_id, phase, votes, position):
    decision = can_vote(agent_id, phase, world, votes, position)
    assert not decision.allowed
    assert decision.reason


# --- Décompte pondéré ---


def votes_for(supporters: list[str], others: str = "contre") -> dict[str, str]:
    return {g: ("pour" if g in supporters else others) for g in ORDER}


def test_more_for_than_against_adopts(world):
    result = tally(world, votes_for(["centre", "droite", "extreme_droite"]))
    assert (result.for_, result.against) == (65, 35)
    assert result.adopted


def test_more_against_than_for_rejects(world):
    result = tally(world, votes_for(["gauche"]))
    assert (result.for_, result.against) == (23, 77)
    assert not result.adopted


def test_one_seat_ahead_adopts(world):
    result = tally(world, votes_for(["gauche", "droite", "extreme_gauche"]))
    assert (result.for_, result.against) == (52, 48)
    assert result.adopted


@pytest.mark.parametrize(
    "votes",
    [
        # 50 contre 50.
        votes_for(["centre", "gauche"]),
        votes_for(["extreme_droite", "droite", "extreme_gauche"]),
        # 44 contre 44, extrême gauche abstentionniste.
        {
            "gauche": "pour",
            "extreme_droite": "pour",
            "centre": "contre",
            "droite": "contre",
            "extreme_gauche": "abstention",
        },
    ],
)
def test_tie_rejects(world, votes):
    result = tally(world, votes)
    assert result.for_ == result.against
    assert not result.adopted


def test_all_groups_abstain_rejects(world):
    result = tally(world, {g: "abstention" for g in ORDER})
    assert (result.for_, result.against, result.abstain) == (0, 0, 100)
    assert not result.adopted


def test_abstentions_do_not_count(world):
    # 27 pour, 17 contre : adopté malgré 56 sièges qui ne se prononcent pas.
    result = tally(
        world, {"centre": "pour", "gauche": "abstention", "droite": "contre"}
    )
    assert (result.for_, result.abstain, result.against) == (27, 23, 17)
    assert result.not_voting == 33
    assert result.for_ + result.against + result.abstain + result.not_voting == 100
    assert result.by_group["extreme_gauche"] is None
    assert result.adopted


def test_no_vote_at_all_rejects(world):
    result = tally(world, {})
    assert result.not_voting == 100
    assert not result.adopted


def test_tally_rejects_actor_vote(world):
    with pytest.raises(ValueError):
        tally(world, {"gouvernement": "pour"})


# --- Scénarios de référence (nouvelle règle : pour > contre) ---


@pytest.mark.parametrize(
    ("votes", "expected_for", "expected_against", "adopted"),
    [
        pytest.param(
            {
                "droite": "pour",
                "extreme_droite": "pour",
                "gauche": "contre",
                "extreme_gauche": "contre",
                "centre": "abstention",
            },
            38,
            35,
            True,
            id="immigration-adoptee",
        ),
        pytest.param(
            {
                "gauche": "pour",
                "extreme_gauche": "pour",
                "droite": "contre",
                "centre": "abstention",
                "extreme_droite": "abstention",
            },
            35,
            17,
            True,
            id="35-heures-adoptee",
        ),
        pytest.param(
            {
                "gauche": "pour",
                "extreme_gauche": "pour",
                "droite": "contre",
                "extreme_droite": "contre",
                "centre": "abstention",
            },
            35,
            38,
            False,
            id="peine-de-mort-rejetee",
        ),
    ],
)
def test_reference_scenarios(world, votes, expected_for, expected_against, adopted):
    result = tally(world, votes)
    assert (result.for_, result.against) == (expected_for, expected_against)
    assert result.adopted is adopted
