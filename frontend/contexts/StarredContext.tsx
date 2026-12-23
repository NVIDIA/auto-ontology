// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { createContext, useContext, type ReactNode } from 'react';

const StarredEnabledContext = createContext(false);

/**
 * Whether the `starred_items_enabled` flag is on, read once on the server in the
 * root layout so the top bar and every card agree without each asking for it.
 */
export const StarredEnabledProvider = ({
	enabled,
	children,
}: {
	enabled: boolean;
	children: ReactNode;
}) => <StarredEnabledContext.Provider value={enabled}>{children}</StarredEnabledContext.Provider>;

export const useStarredEnabled = (): boolean => useContext(StarredEnabledContext);
