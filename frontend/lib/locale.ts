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

/**
 * The choice made this session, kept apart from storage.
 *
 * A browser that refuses to store the choice — private mode, a full quota, a
 * policy that blocks it — would otherwise fall back to English on the very
 * next read, undoing the switch the user just made. The in-memory value is
 * what a failed write leaves behind, and it wins until the page reloads.
 */
let sessionLocale: Locale | null = null;

const readStoredLocale = (): Locale => {
	if (sessionLocale != null) return sessionLocale;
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
	sessionLocale = locale;
	try {
		window.localStorage.setItem(STORAGE_KEY, locale);
	} catch {
		// The assignment above already carried the choice for this session; the
		// write only decides whether it survives a reload.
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
