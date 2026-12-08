// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { LOCALES, Locale, localeOrDefault } from '@/enums/locale';

/**
 * Where the chosen language is remembered.
 *
 * `localStorage` rather than a cookie: the choice belongs to the browser, not
 * to the server, and nothing else reads it. A private-mode browser that throws
 * on access still gets the default, because every access below is guarded.
 */
const STORAGE_KEY = 'auto-ontology.locale';

const readStoredLocale = (): Locale => {
	try {
		return localeOrDefault(window.localStorage.getItem(STORAGE_KEY));
	} catch {
		return Locale.En;
	}
};

const subscribers = new Set<() => void>();

/**
 * The language to render before the browser has been read.
 *
 * English, so the server-rendered markup and the first client paint agree
 * instead of one of them being a flash of another language. The stored value
 * arrives with the first client read, which is what `useSyncExternalStore`
 * subscribes to.
 */
export const getLocale = (): Locale => readStoredLocale();

export const setLocale = (locale: Locale): void => {
	try {
		window.localStorage.setItem(STORAGE_KEY, locale);
	} catch {
		// A browser that refuses to store it still gets the choice for this
		// session, since the store below is what the UI reads from.
	}
	subscribers.forEach((notify) => notify());
};

/** Lets a hook re-render when the language changes. */
export const subscribeLocale = (notify: () => void): (() => void) => {
	subscribers.add(notify);
	return () => subscribers.delete(notify);
};

/** The language to render on the server, which cannot know the choice. */
export const getServerLocale = (): Locale => Locale.En;

export const availableLocales = (): readonly Locale[] => LOCALES;
