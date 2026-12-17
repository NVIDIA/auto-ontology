# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from auto_ontology.retrieval.interactive.kb_coverage import expand_kb_with_children


def test_expand_kb_with_children_includes_grandchildren() -> None:
    formatted_kb = "- PAR\n  Parent entry text\n"
    children_map = {
        "PAR": ["- CGPI\n  Child entry text"],
        "CGPI": ["- SPR\n  Grandchild entry text"],
    }

    expanded = expand_kb_with_children(formatted_kb, children_map)

    assert "CGPI" in expanded
    assert "SPR" in expanded


def test_expand_kb_with_children_order_independent() -> None:
    """A grandchild must surface regardless of children_map's key order.

    A single pass over children_map.items() only reaches a grandchild when the
    dict happens to list its parent key before the grandchild's own key, since
    the loop checked membership against the entries present at the start, not
    against children added earlier in the same pass. children_map comes from
    the caller in whatever order it was built in, so that can't be relied on.
    """
    formatted_kb = "- PAR\n  Parent entry text\n"
    children_map = {
        "CGPI": ["- SPR\n  Grandchild entry text"],
        "PAR": ["- CGPI\n  Child entry text"],
    }

    expanded = expand_kb_with_children(formatted_kb, children_map)

    assert "CGPI" in expanded
    assert "SPR" in expanded


def test_expand_kb_with_children_three_levels_deep() -> None:
    formatted_kb = "- PAR\n  Parent entry text\n"
    children_map = {
        "GGC": ["- GGGC\n  Great-great-grandchild entry text"],
        "GC": ["- GGC\n  Great-grandchild entry text"],
        "CH": ["- GC\n  Grandchild entry text"],
        "PAR": ["- CH\n  Child entry text"],
    }

    expanded = expand_kb_with_children(formatted_kb, children_map)

    assert "CH" in expanded
    assert "GC" in expanded
    assert "GGC" in expanded
    assert "GGGC" in expanded
