"""Class-index <-> category-id mapping under both schemes."""
import pytest

from icm.categories import COCO80_TO_COCO91, category_id, class_index, scheme_of


def test_index1_is_plus_one():
    assert category_id(0) == 1 and class_index(1) == 0


def test_coco91_table_has_80_increasing_ids_with_the_known_gaps():
    assert len(COCO80_TO_COCO91) == 80
    assert COCO80_TO_COCO91 == sorted(COCO80_TO_COCO91)
    assert 12 not in COCO80_TO_COCO91 and 26 not in COCO80_TO_COCO91
    assert category_id(0, "coco91") == 1 and category_id(79, "coco91") == 90


def test_coco91_round_trips_every_index():
    for i in range(80):
        assert class_index(category_id(i, "coco91"), "coco91") == i


def test_unknown_scheme_fails_loudly():
    with pytest.raises(ValueError):
        category_id(0, "coco80")


def test_scheme_defaults_to_index1_for_old_files():
    assert scheme_of({}) == "index1"
    assert scheme_of({"category_scheme": "coco91"}) == "coco91"
