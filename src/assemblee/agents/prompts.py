"""Construction des prompts des agents (en français, compacts pour limiter le coût)."""

from collections.abc import Sequence

from assemblee.rules import SPEECH_MAX_CHARS, Phase
from assemblee.world import World
from assemblee.world.models import Law

# Articles de la constitution utiles en semaine 1 : loi, groupes, débat.
USEFUL_ARTICLES = (1, 2, 4)

AXIS_LABELS = {
    "economie": "économie (-5 redistribution, +5 marché)",
    "societe": "société (-5 progressiste, +5 conservateur)",
    "europe": "Europe (-5 intégration, +5 souveraineté)",
    "ecologie": "écologie (-5 priorité absolue, +5 secondaire)",
    "securite": "sécurité et immigration (-5 libéral, +5 restrictif)",
}


def _bullets(items: Sequence[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def system_prompt(world: World, group_id: str) -> str:
    """Prompt système d'un groupe : univers, règles, identité et informations privées."""
    group = world.group(group_id)
    universe = world.universe
    articles = [a for a in world.constitution.articles if a.number in USEFUL_ARTICLES]
    positions = [
        f"{AXIS_LABELS[axis]} : {value:+d}" for axis, value in group.positions.items()
    ]

    names = {g.id: g.name for g in world.groups} | {a.id: a.role for a in world.actors}
    relations = [
        f"{names[rel.to_id]} (confiance {rel.trust:+d}) : {rel.memory}"
        for rel in world.relations_from(group_id)
    ]

    rules = "\n".join(
        f"Article {a.number} ({a.title}) : {a.text.strip()}" for a in articles
    )
    rules += (
        f"\nAssemblée de {universe.assembly.seats} sièges. "
        f"Adoption : {universe.assembly.adoption_rule}."
    )
    identity = (
        f"Vous êtes {group.name} ({group.orientation}), "
        f"{group.seats} sièges, présidé par {group.leader}.\n"
        f"Positions :\n{_bullets(positions)}\n"
        f"Priorités :\n{_bullets(group.priorities)}\n"
        f"Lignes rouges :\n{_bullets(group.red_lines)}\n"
        f"Électorat : {group.electorate}\n"
        f"Tempérament : {group.temperament}"
    )
    private = f"Objectifs secrets :\n{_bullets(group.private.secret_goals)}"
    if relations:
        private += f"\nVos relations :\n{_bullets(relations)}"
    goal = (
        "Faire adopter les textes conformes à vos valeurs et rejeter les autres, "
        "pour satisfaire votre électorat et être réélu. Restez fidèle à votre "
        "groupe. Agissez uniquement en appelant l'outil demandé."
    )

    sections = [
        f"# Univers\n{universe.presentation.strip()}",
        f"# Règles\n{rules}",
        f"# État du droit (en vigueur)\n{_bullets(world.legal_state.in_force)}",
        f"# Votre groupe\n{identity}",
        f"# Informations confidentielles (connues de vous seul)\n{private}",
        f"# Votre but\n{goal}",
    ]
    return "\n\n".join(sections)


def law_prompt(law: Law) -> str:
    """Texte examiné : titre, exposé des motifs et articles (jamais son orientation)."""
    return (
        f"# Texte examiné\n{law.title}\n\n"
        f"Exposé des motifs : {(law.explanatory_statement or '').strip()}\n\n"
        f"{_bullets(law.articles)}"
    )


def _speeches_text(world: World, speeches: Sequence[dict[str, str]]) -> str:
    if not speeches:
        return "Aucune intervention pour l'instant."
    return "\n\n".join(
        f"{world.group(s['group']).name} : {s['text']}" for s in speeches
    )


def phase_prompt(
    world: World,
    group_id: str,
    phase: Phase,
    speaking_order: Sequence[str],
    speeches: Sequence[dict[str, str]],
) -> str:
    """Consigne de la phase en cours. Ne contient jamais les votes des autres groupes."""
    if phase == Phase.DEBATE:
        order = ", ".join(world.group(g).name for g in speaking_order)
        return (
            f"# Débat public\nOrdre de parole : {order}.\n\n"
            f"Interventions déjà prononcées :\n{_speeches_text(world, speeches)}\n\n"
            f"C'est votre tour. Prenez la parole avec l'outil parler_en_seance "
            f"(au plus {SPEECH_MAX_CHARS} caractères)."
        )
    if phase == Phase.FINAL_VOTE:
        return (
            f"# Vote final\nLe débat est clos. Interventions :\n"
            f"{_speeches_text(world, speeches)}\n\n"
            "Le vote est secret jusqu'à la proclamation du résultat. "
            "Votez au nom de votre groupe avec l'outil voter."
        )
    raise ValueError(f"pas de consigne d'agent pour la phase {phase}")
