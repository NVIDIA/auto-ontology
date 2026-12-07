# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the frontend's feature-flag registry from the Python one.

``auto_ontology/infra/feature_flags.json`` is the single source of truth for
flag keys and defaults. The frontend builds from its own ``frontend/`` Docker
context and cannot import it, so this writes
``frontend/lib/featureFlags.generated.ts`` from it. CI runs ``--check`` and
fails when the committed file is stale.

Usage (from the repo root)::

    uv run python -m dev_tools.generate_frontend_feature_flags
    uv run python -m dev_tools.generate_frontend_feature_flags --check
"""

from __future__ import annotations

import json
import pathlib
import sys

from auto_ontology.infra.feature_flags import FEATURE_FLAGS

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
OUTPUT_PATH = REPO_ROOT / "frontend" / "lib" / "featureFlags.generated.ts"

_HEADER = """\
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// GENERATED FILE - DO NOT EDIT.
// Source: auto_ontology/infra/feature_flags.json
// Regenerate: uv run python -m dev_tools.generate_frontend_feature_flags

"""


def render() -> str:
    """Return the full contents of the generated TypeScript file."""
    return (
        _HEADER
        + "export const FEATURE_FLAG_DEFAULTS = {\n"
        + "\n".join(
            f"\t{f.key}: {json.dumps(f.default)}," for f in FEATURE_FLAGS.values()
        )
        + "\n};\n\n"
        + "export type FeatureFlagKey = keyof typeof FEATURE_FLAG_DEFAULTS;\n\n"
        + "export const FEATURE_FLAG_ENV_ALIASES = {\n"
        + "\n".join(
            f"\t{f.key}: {json.dumps(f.env_alias)}," for f in FEATURE_FLAGS.values()
        )
        + "\n} satisfies Record<FeatureFlagKey, string | null>;\n\n"
        + "export interface FeatureFlagDetails {\n"
        + "\tname: string;\n\tgroup: string;\n\tcategory: string;\n\tdescription: string;\n"
        + "}\n\n"
        + "export const FEATURE_FLAG_DETAILS: Record<FeatureFlagKey, FeatureFlagDetails> = {\n"
        + "".join(
            f"\t{f.key}: {{\n"
            f"\t\tname: {json.dumps(f.name)},\n"
            f"\t\tgroup: {json.dumps(f.group)},\n"
            f"\t\tcategory: {json.dumps(f.category)},\n"
            f"\t\tdescription: {json.dumps(f.description)},\n"
            "\t},\n"
            for f in FEATURE_FLAGS.values()
        )
        + "};\n"
    )


def main(argv: list[str]) -> int:
    content = render()
    if "--check" in argv:
        if not OUTPUT_PATH.exists() or OUTPUT_PATH.read_text() != content:
            print(
                f"{OUTPUT_PATH.relative_to(REPO_ROOT)} is stale; run "
                "`uv run python -m dev_tools.generate_frontend_feature_flags`",
                file=sys.stderr,
            )
            return 1
        return 0
    OUTPUT_PATH.write_text(content)
    print(f"wrote {OUTPUT_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
