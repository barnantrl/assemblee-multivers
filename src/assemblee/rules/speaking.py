"""Règles de prise de parole en séance publique."""

import random
from collections.abc import Collection, Sequence

from assemblee.rules.common import Decision, Phase
from assemblee.world import World

# Environ LLM_MAX_TOKENS (400) tokens de texte.
SPEECH_MAX_CHARS = 2000


def make_speaking_order(world: World, rng: random.Random) -> list[str]:
    """Ordre de parole des groupes, tiré au sort avec le générateur de l'univers."""
    order = [group.id for group in world.groups]
    rng.shuffle(order)
    return order


def next_speaker(order: Sequence[str], spoken: Collection[str]) -> str | None:
    """Prochain groupe à parler ; None quand tous ont parlé."""
    return next((agent_id for agent_id in order if agent_id not in spoken), None)


def can_speak(
    agent_id: str,
    phase: Phase,
    order: Sequence[str],
    spoken: Collection[str],
    text: str,
) -> Decision:
    """Vérifie qu'une intervention en séance est permise."""
    if phase != Phase.DEBATE:
        return Decision.refuse("La séance n'est pas en phase de débat.")
    if agent_id not in order:
        return Decision.refuse("Vous ne figurez pas dans l'ordre de parole du débat.")
    if agent_id in spoken:
        return Decision.refuse("Vous avez déjà pris la parole pendant ce tour.")
    expected = next_speaker(order, spoken)
    if agent_id != expected:
        return Decision.refuse(f"Ce n'est pas votre tour : la parole est à {expected}.")
    if not text.strip():
        return Decision.refuse("Votre intervention est vide.")
    if len(text) > SPEECH_MAX_CHARS:
        return Decision.refuse(
            f"Votre intervention dépasse {SPEECH_MAX_CHARS} caractères "
            f"({len(text)}) : raccourcissez-la."
        )
    return Decision.ok()
