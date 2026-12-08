// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useSyncExternalStore } from 'react';

import { Locale } from '@/enums/locale';
import { getLocale, getServerLocale, subscribeLocale } from '@/lib/locale';

/** The language the current screen is rendered in. */
export const useLocale = (): Locale =>
	useSyncExternalStore(subscribeLocale, getLocale, getServerLocale);

/**
 * Keeps `<html lang>` in step with the language on screen, so screen readers
 * and browser translation pick the right voice. Set here rather than in the
 * root layout, which renders on the server and cannot know the choice.
 */
export const useLocaleHtmlLang = (): void => {
	const locale = useLocale();
	useEffect(() => {
		document.documentElement.lang = locale;
	}, [locale]);
};
