# SPDX-FileCopyrightText: 2026 pasmud
# SPDX-License-Identifier: Apache-2.0

"""Create a local .env file with fresh Auto Ontology authentication values."""

from __future__ import annotations

import os
import re
import secrets
from pathlib import Path
from tempfile import NamedTemporaryFile


def main() -> None:
    template = Path(".env.example").read_text(encoding="utf-8")
    credentials = {
        "AUTH_SECRET": secrets.token_hex(32),
        "AUTO_ONTOLOGY_ADMIN_PASSWORD": secrets.token_hex(24),
    }
    for name, value in credentials.items():
        template, count = re.subn(
            rf"^{name}=.*$", f"{name}={value}", template, flags=re.MULTILINE
        )
        if count != 1:
            raise SystemExit(f".env.example must define {name} exactly once.")

    env_path = Path(".env")
    with NamedTemporaryFile(
        "w",
        encoding="utf-8",
        newline="\n",
        dir=env_path.parent,
        prefix=".env.",
        suffix=".local",
        delete_on_close=False,
    ) as staged_env:
        staged_env.write(template)
        staged_env.close()
        try:
            os.link(staged_env.name, env_path)
        except FileExistsError:
            raise SystemExit(".env already exists. Edit it directly.") from None

    print("Created .env with a generated auth secret and bootstrap admin password.")


if __name__ == "__main__":
    main()
