"""Compte rendu d'une séance, calculé à partir du journal d'événements."""

from collections.abc import Sequence

from assemblee.events.log import Event, EventType
from assemblee.world import World

POSITION_LABELS = {"pour": "Pour", "contre": "Contre", "abstention": "Abstention"}


def _name(world: World, agent_id: str) -> str:
    names = {g.id: g.name for g in world.groups} | {a.id: a.role for a in world.actors}
    return names.get(agent_id, agent_id)


def session_report(world: World, events: Sequence[Event]) -> str:
    """Compte rendu en français d'une séance, à partir de ses événements (dans l'ordre)."""
    lines: list[str] = []
    by_type: dict[EventType, list[Event]] = {}
    for event in events:
        by_type.setdefault(event.event_type, []).append(event)

    for event in by_type.get(EventType.LAW_TABLED, []):
        lines += [f"# {event.content['title']}", "Texte déposé par le Gouvernement."]
    for event in by_type.get(EventType.SPEAKING_ORDER, []):
        order = ", ".join(_name(world, g) for g in event.content["order"])
        lines.append(f"Ordre de parole : {order}.")

    lines += ["", "## Débat"]
    speeches = by_type.get(EventType.SPEECH, [])
    if not speeches:
        lines.append("Aucune intervention.")
    for event in speeches:
        lines += ["", f"**{_name(world, event.actor)}** : {event.content['text']}"]

    refused = by_type.get(EventType.ACTION_REFUSED, [])
    if refused:
        lines += ["", "## Actions refusées"]
        lines += [
            f"- {_name(world, e.actor)} ({e.phase}, essai {e.content['attempt']}) : "
            f"{e.content['reason']}"
            for e in refused
        ]

    votes = by_type.get(EventType.VOTE, [])
    if votes:
        lines += ["", "## Votes"]
    for event in votes:
        seats = world.group(event.actor).seats
        position = POSITION_LABELS.get(
            event.content["position"], event.content["position"]
        )
        lines.append(
            f"- {_name(world, event.actor)} ({seats} sièges) : {position}. "
            f"{event.content['explanation']}"
        )

    for event in by_type.get(EventType.VOTE_RESULT, []):
        r = event.content
        verdict = "ADOPTÉE" if r["adopted"] else "REJETÉE"
        counts = (
            f"Pour : {r['for_']} · Contre : {r['against']} · "
            f"Abstentions : {r['abstain']} · Non-votants : {r['not_voting']}"
        )
        lines += ["", "## Résultat", counts, f"La loi est {verdict}."]
    if not by_type.get(EventType.VOTE_RESULT):
        lines += ["", "Séance interrompue avant le résultat."]
    return "\n".join(lines)
