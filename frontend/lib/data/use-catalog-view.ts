// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useSyncExternalStore } from 'react';
import { ConnectorView } from '@/enums/connectorList';

const STORAGE_KEY = 'catalog-view';

const listeners = new Set<() => void>();
let current: ConnectorView | null = null;

const read = (): ConnectorView => {
	if (current != null) return current;
	let stored: string | null = null;
	try {
		stored = window.localStorage.getItem(STORAGE_KEY);
	} catch {
		// Storage can be blocked; the choice then lasts until the page is reloaded.
	}
	current = stored === ConnectorView.List ? ConnectorView.List : ConnectorView.Card;
	return current;
};

const subscribe = (listener: () => void): (() => void) => {
	listeners.add(listener);
	return () => listeners.delete(listener);
};

const set = (view: ConnectorView): void => {
	current = view;
	try {
		window.localStorage.setItem(STORAGE_KEY, view);
	} catch {
		// See read().
	}
	listeners.forEach((listener) => listener());
};

/**
 * Whether the catalog pages show cards or a list. One choice for All Data, a
 * database and a schema, so opening a card from a card page lands on a card page,
 * and a list on a list; it also survives a reload.
 */
export const useCatalogView = (): [ConnectorView, (view: ConnectorView) => void] => {
	const view = useSyncExternalStore(subscribe, read, () => ConnectorView.Card);
	return [view, set];
};
