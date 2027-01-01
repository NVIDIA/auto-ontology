# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FastAPI dependency that hides a route while its feature flag is off."""

from __future__ import annotations

from typing import Callable

from fastapi import HTTPException

from auto_ontology.infra.feature_flags import get_flag, is_flag_enabled


def require_flag(key: str) -> Callable[[], None]:
    """A dependency that answers 404 unless the registered flag *key* is on.

    404 rather than 403: a disabled feature is not there for any caller, so the
    route looks the way it would if the feature did not exist. The flag is read
    per request, so a change on Settings > Management applies to the next one.
    An unregistered *key* fails when the route is declared, not on first use.
    """
    name = get_flag(key).name

    def dependency() -> None:
        if not is_flag_enabled(key):
            raise HTTPException(status_code=404, detail=f"{name} is not enabled.")

    return dependency
