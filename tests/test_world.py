"""Tests du chargement et de la validation des données du monde."""

import shutil
from itertools import combinations
from pathlib import Path

import pytest
import yaml

from assemblee.world import World, WorldError, load_world, select_laws

WORLD_DIR = Path(__file__).resolve().parents[1] / "monde"


@pytest.fixture(scope="module")
def world() -> World:
    return load_world(WORLD_DIR)


@pytest.fixture
def world_copy(tmp_path: Path) -> Path:
    target = tmp_path / "monde"
    shutil.copytree(WORLD_DIR, target)
    return target


def edit_yaml(path: Path, change) -> None:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")


# --- Le vrai monde ---


def test_real_world_loads(world):
    assert len(world.groups) == 5
    assert sum(group.seats for group in world.groups) == 100
    assert "abstentions" in world.universe.assembly.adoption_rule
    assert len(world.actors) == 4
    assert len(world.laws) == 10
    assert sum(law.is_complete for law in world.laws) == 3
    assert world.group("centre").supports_government


def test_no_pair_of_groups_holds_half_the_seats(world):
    # Aucune paire n'a plus de la moitié des sièges : aucune n'atteint 51.
    half = world.universe.assembly.seats // 2
    for a, b in combinations(world.groups, 2):
        assert a.seats + b.seats <= half, (a.id, b.id)


def test_relations_from_point_of_view(world):
    relations = world.relations_from("droite")
    assert relations
    assert all(rel.from_id == "droite" for rel in relations)


# --- Sélection des lois ---


def test_select_laws_default_is_complete_laws(world):
    laws = select_laws(world, [])
    assert [law.number for law in laws] == [1, 2, 3]


def test_select_laws_keeps_requested_order(world):
    ids = ["durcissement_immigration", "abolition_peine_de_mort"]
    assert [law.id for law in select_laws(world, ids)] == ids


def test_select_unknown_law(world):
    with pytest.raises(WorldError, match="loi inconnue"):
        select_laws(world, ["loi_imaginaire"])


def test_select_incomplete_law(world):
    with pytest.raises(WorldError, match="incomplète"):
        select_laws(world, ["retraite_64_ans"])


# --- Données invalides ---


def test_missing_file(world_copy):
    (world_copy / "acteurs.yaml").unlink()
    with pytest.raises(WorldError, match="acteurs.yaml"):
        load_world(world_copy)


def test_wrong_seat_total(world_copy):
    edit_yaml(
        world_copy / "groupes.yaml",
        lambda d: d["groupes"][0].update(sieges=13),
    )
    with pytest.raises(WorldError, match="groupes.yaml.*101 sièges"):
        load_world(world_copy)


def test_position_out_of_range(world_copy):
    edit_yaml(
        world_copy / "groupes.yaml",
        lambda d: d["groupes"][0]["positions"].update(economie=-6),
    )
    with pytest.raises(WorldError, match="groupes.yaml"):
        load_world(world_copy)


def test_unknown_axis(world_copy):
    edit_yaml(
        world_copy / "lois.yaml",
        lambda d: d["lois"][0]["orientation"].update(culture=2),
    )
    with pytest.raises(WorldError, match="lois.yaml"):
        load_world(world_copy)


def test_extra_key_rejected(world_copy):
    edit_yaml(
        world_copy / "acteurs.yaml",
        lambda d: d["acteurs"][0].update(sieges=3),
    )
    with pytest.raises(WorldError, match="acteurs.yaml"):
        load_world(world_copy)


def test_relation_to_unknown_id(world_copy):
    edit_yaml(
        world_copy / "antecedents.yaml",
        lambda d: d["relations"][0].update(vers="fantome"),
    )
    with pytest.raises(WorldError, match="antecedents.yaml.*fantome"):
        load_world(world_copy)
