from __future__ import annotations

from cli.p5_train_smoke import damage, make_variant
from structure.score import score_structure


def test_damage_lowers_structure_score() -> None:
    target = make_variant(123)
    damaged = damage(target, 456)
    assert score_structure(target).score > score_structure(damaged).score
