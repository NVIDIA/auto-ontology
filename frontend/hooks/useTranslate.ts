// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useMemo } from 'react';
import type { Locale } from '@/enums/locale';
import { useLocale } from './useLocale';
import { createTranslator, type Translate } from '@/i18n/translate';

/**
 * The translator for the language on screen.
 *
 * Reads the locale from the store rather than taking it as a prop, so a
 * component does not have to be passed the language to be drawn in it: the
 * hook re-renders when the choice changes, which is what makes the switch
 * immediate rather than a reload.
 *
 * Memoized by locale so the returned `t` keeps a stable identity between
 * locale changes. Components that pass `t` into a `useCallback` or `useEffect`
 * dependency list — such as the chat view's conversation loader — would
 * otherwise see a new function on every render and re-run those callbacks
 * indefinitely.
 */
export const useTranslate = (): Translate => {
	const locale = useLocale();
	return useMemo(() => createTranslator(locale), [locale]);
};

/**
 * The same translator, plus the locale it was built for.
 *
 * For the rare caller that needs to react to the locale itself rather than
 * only to its translations — the breadcrumb provider re-derives its trail on
 * a switch, and comparing the trail's own text is not a reliable signal for
 * that — one render pass has to see both.
 */
export const useTranslateWithLocale = (): { locale: Locale; t: Translate } => {
	const locale = useLocale();
	const t = useMemo(() => createTranslator(locale), [locale]);
	return { locale, t };
};
