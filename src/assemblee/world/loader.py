"""Chargement des fichiers YAML de monde/ et sélection des lois."""

from pathlib import Path
from typing import Any

import yaml
from pydantic import TypeAdapter, ValidationError

from assemblee.world.models import (
    Actor,
    Constitution,
    Group,
    Law,
    LegalState,
    Relation,
    Universe,
    World,
)


class WorldError(Exception):
    """Données du monde absentes ou invalides."""


# Champ de World -> (fichier, clé racine ou None si le fichier entier, type attendu).
FILES: dict[str, tuple[str, str | None, Any]] = {
    "universe": ("univers.yaml", None, Universe),
    "constitution": ("constitution.yaml", None, Constitution),
    "legal_state": ("etat_du_droit.yaml", None, LegalState),
    "groups": ("groupes.yaml", "groupes", list[Group]),
    "actors": ("acteurs.yaml", "acteurs", list[Actor]),
    "relations": ("antecedents.yaml", "relations", list[Relation]),
    "laws": ("lois.yaml", "lois", list[Law]),
}


def _read_yaml(path: Path) -> Any:
    try:
        with path.open(encoding="utf-8") as stream:
            return yaml.safe_load(stream)
    except FileNotFoundError as exc:
        raise WorldError(f"{path.name} : fichier introuvable ({path})") from exc
    except yaml.YAMLError as exc:
        raise WorldError(f"{path.name} : YAML invalide ({exc})") from exc


def _load_part(world_dir: Path, filename: str, root_key: str | None, kind: Any) -> Any:
    data = _read_yaml(world_dir / filename)
    if root_key is not None:
        if not isinstance(data, dict) or set(data) != {root_key}:
            raise WorldError(
                f"{filename} : une seule clé racine attendue, '{root_key}'"
            )
        data = data[root_key]
    try:
        return TypeAdapter(kind).validate_python(data)
    except ValidationError as exc:
        raise WorldError(f"{filename} : {exc}") from exc


def load_world(world_dir: Path) -> World:
    """Charge et valide les 7 fichiers du monde."""
    parts = {
        field: _load_part(world_dir, filename, root_key, kind)
        for field, (filename, root_key, kind) in FILES.items()
    }
    try:
        return World(**parts)
    except ValidationError as exc:
        # Les vérifications croisées nomment le fichier dans leur message.
        messages = "; ".join(error["msg"] for error in exc.errors())
        raise WorldError(messages) from exc


def select_laws(world: World, law_ids: list[str]) -> list[Law]:
    """Lois à examiner : celles demandées, ou toutes les lois complètes si la liste est vide."""
    if not law_ids:
        return sorted(
            (law for law in world.laws if law.is_complete), key=lambda law: law.number
        )
    known = {law.id: law for law in world.laws}
    selected = []
    for law_id in law_ids:
        law = known.get(law_id)
        if law is None:
            raise WorldError(f"lois.yaml : loi inconnue '{law_id}'")
        if not law.is_complete:
            raise WorldError(
                f"lois.yaml : la loi '{law_id}' est incomplète "
                "(exposé des motifs ou articles manquants)"
            )
        selected.append(law)
    return selected
