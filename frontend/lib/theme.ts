// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useCallback, useEffect, useSyncExternalStore } from 'react';
import type { AccentTheme, ThemeMode } from '@/types/theme';
import { ACCENT_THEMES, DEFAULT_ACCENT, isAccentTheme } from '@/lib/accent-themes';

export const THEME_STORAGE_KEY = 'ao-theme-mode';
export const ACCENT_STORAGE_KEY = 'ao-accent-theme';
const DARK_QUERY = '(prefers-color-scheme: dark)';

/**
 * Runs in <head> before first paint so a stored choice never flashes the
 * wrong scheme. Keep in step with `applyTheme`.
 */
export const THEME_INIT_SCRIPT = `(function(){var m=null,a=null;try{m=localStorage.getItem('${THEME_STORAGE_KEY}');a=localStorage.getItem('${ACCENT_STORAGE_KEY}');}catch(_){}var d=m==='dark'||(m!=='light'&&window.matchMedia('${DARK_QUERY}').matches);var e=document.documentElement;e.setAttribute('data-theme',d?'dark':'light');e.style.colorScheme=d?'dark':'light';if(a&&a!=='${DEFAULT_ACCENT}'&&${JSON.stringify(ACCENT_THEMES.map((t) => t.id))}.indexOf(a)>-1)e.setAttribute('data-accent',a);})();`;

const isMode = (v: string | null): v is ThemeMode =>
	v === 'light' || v === 'dark' || v === 'device';

// Kept in memory as well, so a choice still holds when storage is unavailable.
let memoryMode: ThemeMode | null = null;

export const getStoredMode = (): ThemeMode => {
	if (memoryMode) return memoryMode;
	try {
		const v = localStorage.getItem(THEME_STORAGE_KEY);
		return isMode(v) ? v : 'device';
	} catch {
		return 'device';
	}
};

export const resolveTheme = (mode: ThemeMode): 'light' | 'dark' =>
	mode === 'device' ? (window.matchMedia(DARK_QUERY).matches ? 'dark' : 'light') : mode;

const applyTheme = (mode: ThemeMode) => {
	const theme = resolveTheme(mode);
	const root = document.documentElement;
	root.setAttribute('data-theme', theme);
	root.style.colorScheme = theme;
};

const listeners = new Set<() => void>();
const notify = () => listeners.forEach((l) => l());

const subscribe = (onChange: () => void) => {
	listeners.add(onChange);
	const query = window.matchMedia(DARK_QUERY);
	// While on "Device", follow the OS live.
	const onOsChange = () => {
		if (getStoredMode() === 'device') applyTheme('device');
		onChange();
	};
	query.addEventListener('change', onOsChange);
	return () => {
		listeners.delete(onChange);
		query.removeEventListener('change', onOsChange);
	};
};

/** The saved Mode preference and a setter that applies it app-wide. */
export const useThemeMode = (): [ThemeMode, (mode: ThemeMode) => void] => {
	const mode = useSyncExternalStore(subscribe, getStoredMode, () => 'device' as ThemeMode);
	// Apply the saved mode on mount too, so Default still follows the OS when
	// the init script could not run.
	useEffect(() => {
		applyTheme(getStoredMode());
	}, []);
	const setMode = useCallback((next: ThemeMode) => {
		memoryMode = next;
		try {
			localStorage.setItem(THEME_STORAGE_KEY, next);
		} catch {
			// Storage blocked: the choice still applies for this page view.
		}
		applyTheme(next);
		notify();
	}, []);
	return [mode, setMode];
};

// Kept in memory as well, so a choice still holds when storage is unavailable.
let memoryAccent: AccentTheme | null = null;

export const getStoredAccent = (): AccentTheme => {
	if (memoryAccent) return memoryAccent;
	try {
		const v = localStorage.getItem(ACCENT_STORAGE_KEY);
		return isAccentTheme(v) ? v : DEFAULT_ACCENT;
	} catch {
		return DEFAULT_ACCENT;
	}
};

const applyAccent = (accent: AccentTheme) => {
	const root = document.documentElement;
	if (accent === DEFAULT_ACCENT) root.removeAttribute('data-accent');
	else root.setAttribute('data-accent', accent);
};

/**
 * The saved accent colour and a setter that applies it app-wide. Works in both
 * light and dark mode: the colours are picked by CSS from `data-accent` and
 * `data-theme` together.
 */
export const useAccentTheme = (): [AccentTheme, (accent: AccentTheme) => void] => {
	const accent = useSyncExternalStore(
		subscribe,
		getStoredAccent,
		() => DEFAULT_ACCENT as AccentTheme,
	);
	useEffect(() => {
		applyAccent(getStoredAccent());
	}, []);
	const setAccent = useCallback((next: AccentTheme) => {
		memoryAccent = next;
		try {
			localStorage.setItem(ACCENT_STORAGE_KEY, next);
		} catch {
			// Storage blocked: the choice still applies for this page view.
		}
		applyAccent(next);
		notify();
	}, []);
	return [accent, setAccent];
};
