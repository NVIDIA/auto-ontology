# SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deployment setting shared by file-management and ingestion assertions."""

import hmac
import os


def signing_key(purpose: bytes) -> bytes:
    secret = os.environ.get("AUTH_SECRET", "").encode()
    if len(secret) < 32:
        raise ValueError(
            "Configure a shared authentication secret of at least 32 bytes."
        )
    return hmac.digest(secret, purpose, "sha256")
