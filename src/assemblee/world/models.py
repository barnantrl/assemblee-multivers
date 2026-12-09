"""Modèles Pydantic des données du monde. Les alias sont les clés françaises du YAML."""

from collections import Counter
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Axis = Literal["economie", "societe", "europe", "ecologie", "securite"]
AXES: tuple[Axis, ...] = ("economie", "societe", "europe", "ecologie", "securite")

Position = Annotated[int, Field(ge=-5, le=5)]


class WorldModel(BaseModel):
    """Base commune : clés inconnues refusées, objets immuables."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


# --- univers.yaml ---


class Assembly(WorldModel):
    name: str = Field(alias="nom")
    seats: int = Field(alias="sieges", gt=0)
    majority: int = Field(alias="majorite_absolue", gt=0)
    voting: str = Field(alias="vote")

    @model_validator(mode="after")
    def _check_majority(self) -> "Assembly":
        if self.majority != self.seats // 2 + 1:
            raise ValueError(
                f"majorite_absolue ({self.majority}) devrait valoir {self.seats // 2 + 1}"
            )
        return self


class Universe(WorldModel):
    name: str = Field(alias="nom")
    year: int = Field(alias="annee")
    presentation: str
    assembly: Assembly = Field(alias="assemblee")


# --- constitution.yaml ---


class Article(WorldModel):
    number: int = Field(alias="numero")
    title: str = Field(alias="titre")
    text: str = Field(alias="texte")


class Sanction(WorldModel):
    level: int = Field(alias="niveau", ge=1, le=4)
    examples: str = Field(alias="exemples")
    sanction: str


class Constitution(WorldModel):
    title: str = Field(alias="titre")
    articles: list[Article]
    sanctions: list[Sanction] = Field(alias="reglement_sanctions")


# --- etat_du_droit.yaml ---


class LegalState(WorldModel):
    in_force: list[str] = Field(alias="en_vigueur")
    not_adopted: list[str] = Field(alias="non_adopte")


# --- groupes.yaml et acteurs.yaml ---


class PrivateInfo(WorldModel):
    """Informations montrées seulement à l'agent concerné."""

    secret_goals: list[str] = Field(alias="objectifs_secrets", default_factory=list)


class Group(WorldModel):
    id: str
    name: str = Field(alias="nom")
    orientation: str
    seats: int = Field(alias="sieges", gt=0)
    leader: str = Field(alias="chef")
    supports_government: bool = Field(alias="soutient_le_gouvernement", default=False)
    positions: dict[Axis, Position]
    priorities: list[str] = Field(alias="priorites")
    red_lines: list[str] = Field(alias="lignes_rouges")
    electorate: str = Field(alias="electorat")
    temperament: str
    private: PrivateInfo = Field(alias="prive", default_factory=PrivateInfo)

    @field_validator("positions")
    @classmethod
    def _all_axes(cls, value: dict[Axis, int]) -> dict[Axis, int]:
        missing = [axis for axis in AXES if axis not in value]
        if missing:
            raise ValueError(f"axes manquants : {', '.join(missing)}")
        return value


class Actor(WorldModel):
    id: str
    role: str
    name: str = Field(alias="nom")
    close_to: str | None = Field(alias="proche_de", default=None)
    mission: str
    powers: list[str] = Field(alias="pouvoirs")
    temperament: str
    private: PrivateInfo = Field(alias="prive", default_factory=PrivateInfo)


# --- antecedents.yaml ---


class Relation(WorldModel):
    """Confiance de « from_id » envers « to_id » (point de vue de from_id)."""

    from_id: str = Field(alias="de")
    to_id: str = Field(alias="vers")
    trust: int = Field(alias="confiance", ge=-100, le=100)
    memory: str = Field(alias="souvenir")

    @model_validator(mode="after")
    def _distinct(self) -> "Relation":
        if self.from_id == self.to_id:
            raise ValueError(f"relation de '{self.from_id}' vers lui-même")
        return self


# --- lois.yaml ---


class Law(WorldModel):
    id: str
    number: int = Field(alias="numero", gt=0)
    title: str = Field(alias="titre")
    main_axis: Axis = Field(alias="axe_principal")
    # Utilisé par le moteur pour les métriques ; jamais montré aux agents.
    orientation: dict[Axis, Position]
    explanatory_statement: str | None = Field(alias="expose_des_motifs", default=None)
    articles: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _main_axis_oriented(self) -> "Law":
        if self.main_axis not in self.orientation:
            raise ValueError(
                f"axe_principal '{self.main_axis}' absent de l'orientation"
            )
        return self

    @property
    def is_complete(self) -> bool:
        """Vrai si la loi a un exposé des motifs et des articles."""
        return bool(self.explanatory_statement) and bool(self.articles)


# --- Le monde entier ---


def _duplicates(values: list) -> list:
    """Valeurs présentes plusieurs fois."""
    return sorted((v for v, n in Counter(values).items() if n > 1), key=str)


class World(WorldModel):
    universe: Universe
    constitution: Constitution
    legal_state: LegalState
    groups: list[Group]
    actors: list[Actor]
    relations: list[Relation]
    laws: list[Law]

    @model_validator(mode="after")
    def _cross_checks(self) -> "World":
        total = sum(group.seats for group in self.groups)
        if total != self.universe.assembly.seats:
            raise ValueError(
                f"groupes.yaml : {total} sièges au total, "
                f"univers.yaml en annonce {self.universe.assembly.seats}"
            )

        ids = [group.id for group in self.groups] + [actor.id for actor in self.actors]
        if dup := _duplicates(ids):
            raise ValueError(f"groupes.yaml / acteurs.yaml : ids en double {dup}")

        supporters = [group.id for group in self.groups if group.supports_government]
        if len(supporters) > 1:
            raise ValueError(
                f"groupes.yaml : plusieurs groupes soutiennent le Gouvernement {supporters}"
            )

        group_ids = {group.id for group in self.groups}
        for actor in self.actors:
            if actor.close_to is not None and actor.close_to not in group_ids:
                raise ValueError(
                    f"acteurs.yaml : '{actor.id}' proche d'un groupe inconnu "
                    f"'{actor.close_to}'"
                )

        known = set(ids)
        for rel in self.relations:
            for ref in (rel.from_id, rel.to_id):
                if ref not in known:
                    raise ValueError(f"antecedents.yaml : id inconnu '{ref}'")
        if dup := _duplicates([(rel.from_id, rel.to_id) for rel in self.relations]):
            raise ValueError(f"antecedents.yaml : relations en double {dup}")

        if dup := _duplicates([law.id for law in self.laws]):
            raise ValueError(f"lois.yaml : ids en double {dup}")
        if dup := _duplicates([law.number for law in self.laws]):
            raise ValueError(f"lois.yaml : numéros en double {dup}")
        return self

    def group(self, group_id: str) -> Group:
        return next(group for group in self.groups if group.id == group_id)

    def actor(self, actor_id: str) -> Actor:
        return next(actor for actor in self.actors if actor.id == actor_id)

    def law(self, law_id: str) -> Law:
        return next(law for law in self.laws if law.id == law_id)

    def relations_from(self, agent_id: str) -> list[Relation]:
        """Relations vues du point de vue de agent_id."""
        return [rel for rel in self.relations if rel.from_id == agent_id]
