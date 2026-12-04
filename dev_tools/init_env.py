# SPDX-FileCopyrightText: 2026 pasmud
# SPDX-License-Identifier: Apache-2.0

"""Create a local .env file with fresh Auto Ontology authentication values."""

from __future__ import annotations

import os
import re
import secrets
from pathlib import Path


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
    try:
        fd = os.open(env_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise SystemExit(".env already exists. Edit it directly.") from None
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as env_file:
            env_file.write(template)
    except OSError:
        env_path.unlink(missing_ok=True)
        raise

    print("Created .env with a generated auth secret and bootstrap admin password.")


if __name__ == "__main__":
    main()
