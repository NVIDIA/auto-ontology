# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A rebuilt graph's stale vectors are really deleted.

``_forget_vectors`` swallows every exception, on purpose: the graph is already
committed and a failed cleanup must not undo it. That also meant a call the
factories rejected -- it passed ``database_name`` after they stopped taking one
-- logged and carried on, and no test noticed because nothing asserted a vector
was deleted. The fakes here are autospecced from the real factories so a call
the real ones would reject fails the same way.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import auto_ontology.vdb as vdb_module
from auto_ontology.conversations.semantic import pipeline


def test_stale_node_and_path_vectors_are_deleted_by_id() -> None:
    nodes, paths = MagicMock(), MagicMock()
    with (
        patch.object(
            vdb_module, "get_conversation_semantic_vdb", autospec=True
        ) as get_nodes,
        patch.object(vdb_module, "get_one_hop_path_vdb", autospec=True) as get_paths,
    ):
        get_nodes.return_value = nodes
        get_paths.return_value = paths

        pipeline._forget_vectors(
            database_name="db", node_ids=["n1", "n2"], path_ids=["p1"]
        )

    assert [c.args for c in nodes.delete_by_id.call_args_list] == [("n1",), ("n2",)]
    paths.delete_by_id.assert_called_once_with("p1")
