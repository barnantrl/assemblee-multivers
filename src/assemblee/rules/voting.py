"""Règles du vote : validité d'un vote et décompte pondéré par les sièges."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, get_args

from assemblee.rules.common import Decision, Phase
from assemblee.world import World

VotePosition = Literal["pour", "contre", "abstention"]
VOTE_POSITIONS: tuple[str, ...] = get_args(VotePosition)


@dataclass(frozen=True)
class VoteResult:
    """Résultat d'un vote pondéré (en sièges)."""

    for_: int
    against: int
    abstain: int
    not_voting: int
    majority: int
    adopted: bool
    by_group: dict[str, VotePosition | None]


def can_vote(
    agent_id: str,
    phase: Phase,
    world: World,
    votes: Mapping[str, str],
    position: str,
) -> Decision:
    """Vérifie qu'un vote est permis."""
    if phase != Phase.FINAL_VOTE:
        return Decision.refuse("Le vote n'est pas ouvert.")
    if agent_id not in {group.id for group in world.groups}:
        return Decision.refuse("Seuls les groupes politiques votent.")
    if agent_id in votes:
        return Decision.refuse("Vous avez déjà voté.")
    if position not in VOTE_POSITIONS:
        return Decision.refuse(
            f"Position invalide « {position} » : choisissez parmi "
            f"{', '.join(VOTE_POSITIONS)}."
        )
    return Decision.ok()


def tally(world: World, votes: Mapping[str, str]) -> VoteResult:
    """Décompte : chaque groupe pèse ses sièges ; adopté si pour ≥ majorité absolue."""
    seats = {group.id: group.seats for group in world.groups}
    for agent_id, position in votes.items():
        if agent_id not in seats:
            raise ValueError(f"vote d'un id qui n'est pas un groupe : {agent_id}")
        if position not in VOTE_POSITIONS:
            raise ValueError(f"position invalide pour {agent_id} : {position}")

    def total(position: str) -> int:
        return sum(seats[g] for g, p in votes.items() if p == position)

    for_ = total("pour")
    majority = world.universe.assembly.majority
    return VoteResult(
        for_=for_,
        against=total("contre"),
        abstain=total("abstention"),
        not_voting=sum(n for g, n in seats.items() if g not in votes),
        majority=majority,
        adopted=for_ >= majority,
        by_group={g: votes.get(g) for g in seats},
    )
