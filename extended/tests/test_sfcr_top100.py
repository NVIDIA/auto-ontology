# ABOUTME: Tests for sfcr_top100: group bindings built from the solo bindings through shared data points, and the
# ABOUTME: link coverage of extracted cells.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sfcr_top100 as tt

DICT = [
    {"code": "S.23.01.01/R0580/C0010", "template": "S.23.01.01", "dps": "SCR", "modules": ["aps"]},
    {"code": "S.22.01.22/R0090/C0010", "template": "S.22.01.22", "dps": "SCR", "modules": ["apg"]},
    {"code": "S.23.01.22/R0680/C0010", "template": "S.23.01.22", "dps": "SCR", "modules": ["apg"]},
    {"code": "S.23.01.01/R0600/C0010", "template": "S.23.01.01", "dps": "MCR", "modules": ["aps"]},
    {"code": "S.02.01.02/R0520/C0010", "template": "S.02.01.02", "dps": "TP", "modules": ["aps", "apg"]},
]


def test_group_bindings_take_the_group_cell_of_the_same_data_point_and_list_what_has_none() -> None:
    bindings = {"bindings": [{"id": "scr", "attribute": "CapitalRequirement.solvencyCR", "cells": ["S.23.01.01/R0580/C0010"]},
                             {"id": "mcr", "attribute": "CapitalRequirement.minimumCR", "cells": ["S.23.01.01/R0600/C0010"]},
                             {"id": "tp", "attribute": "TechnicalProvision.technicalProvision", "cells": ["S.02.01.02/R0520/C0010"]}]}
    kept, dropped = tt.group_bindings(bindings, DICT)
    by_id = {b["id"]: b for b in kept["bindings"]}
    assert by_id["scr"]["cells"] == ["S.23.01.22/R0680/C0010"] and by_id["scr"]["solo_cells"] == ["S.23.01.01/R0580/C0010"]
    assert by_id["tp"]["cells"] == ["S.02.01.02/R0520/C0010"]
    assert [d["id"] for d in dropped] == ["mcr"]
    assert bindings["bindings"][0]["cells"] == ["S.23.01.01/R0580/C0010"]


def test_link_coverage_counts_data_cells_with_a_kept_target_and_those_that_reach_an_attribute() -> None:
    by_code = {c["code"]: c for c in DICT}
    cells = [{"code": "S.23.01.22/R0680/C0010", "value": "10"}, {"code": "S.02.01.02/R0520/C0010", "value": "5"},
             {"code": "S.23.01.01/R0600/C0010", "value": None}, {"code": "S.99.99.99/R0001/C0001", "value": "1"}]
    targets = {"SCR": {"object_label": "CapitalRequirement.solvencyCR"}, "TP": {"object_label": "TechnicalProvision"}}
    cov = tt.link_coverage(cells, by_code, targets)
    assert cov == {"data_cells": 2, "linked": 2, "linked_to_attribute": 1, "rate": 1.0}


def test_a_rule_input_whose_binding_has_no_group_cell_becomes_empty() -> None:
    bindings = {"bindings": [{"id": "scr", "attribute": "CapitalRequirement.solvencyCR", "cells": ["S.23.01.01/R0580/C0010"]},
                             {"id": "mcr", "attribute": "CapitalRequirement.minimumCR", "cells": ["S.23.01.01/R0600/C0010"]}],
                "rules": [{"id": "dq-mcr", "rows": [{"label": "x", "inputs": {"minimum_cr": "mcr", "solvency_cr": "scr"},
                                                     "if_read": {"combined_mcr": "mcr"}, "optional": {"floor": "mcr"}}]}],
                "proposals": {"path": "x.yaml", "rules": [{"id": "p", "rows": [{"inputs": {"minimum_cr": "mcr"}}]}]}}
    kept, _ = tt.group_bindings(bindings, DICT)
    assert kept["rules"][0]["rows"][0]["inputs"] == {"minimum_cr": None, "solvency_cr": "scr"}
    assert kept["rules"][0]["rows"][0]["if_read"] == {"combined_mcr": None} and kept["rules"][0]["rows"][0]["optional"] == {"floor": None}
    assert kept["proposals"]["rules"][0]["rows"][0]["inputs"] == {"minimum_cr": None}
    assert bindings["rules"][0]["rows"][0]["inputs"]["minimum_cr"] == "mcr"


def test_a_solo_report_reads_only_solo_module_templates_and_a_group_report_reads_both() -> None:
    d = [{"code": "a", "template": "S.23.01.01", "modules": ["aps"]}, {"code": "b", "template": "S.23.01.22", "modules": ["apg"]},
         {"code": "c", "template": "S.02.01.02", "modules": ["aps", "apg"]}]
    assert [c["code"] for c in tt.scope_dictionary(d, "Solo")] == ["a", "c"]
    assert [c["code"] for c in tt.scope_dictionary(d, "Group")] == ["a", "b", "c"]
    assert tt.report_kind("Group") == "group" and tt.report_kind("Solo") == "solo"


def test_a_binding_can_name_its_group_cells_where_no_group_cell_shares_its_data_point() -> None:
    bindings = {"bindings": [{"id": "tier2", "attribute": "OwnFunds.tier2Funds", "cells": ["S.23.01.01/R0600/C0010"],
                              "group_cells": ["S.23.01.22/R0520/C0040"]}]}
    kept, dropped = tt.group_bindings(bindings, DICT)
    assert kept["bindings"][0]["cells"] == ["S.23.01.22/R0520/C0040"] and dropped == []
    assert kept["bindings"][0]["solo_cells"] == ["S.23.01.01/R0600/C0010"]
