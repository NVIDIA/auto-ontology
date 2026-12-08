// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useLocale, useLocaleHtmlLang } from '@/hooks/useLocale';
import { useTranslate } from '@/hooks/useTranslate';
import { setLocale } from '@/lib/locale';
import { LOCALES, LOCALE_LABEL, Locale } from '@/enums/locale';

const segmentClass = (selected: boolean) =>
	selected
		? 'rounded-md bg-white px-2 py-0.5 text-xs font-medium text-heading shadow-sm dark:bg-zinc-700 dark:text-zinc-100'
		: 'rounded-md px-2 py-0.5 text-xs text-body transition-colors hover:text-heading dark:text-zinc-400 dark:hover:text-zinc-200';

/**
 * The language choice, as two labelled segments.
 *
 * A segmented control rather than a menu of two: both options are visible, so
 * the choice is discoverable instead of hidden behind an avatar click, and one
 * press is all it takes. The active one is the language on screen, not the one
 * hovered.
 */
export const LocaleSwitcher = () => {
	const locale = useLocale();
	const t = useTranslate();
	// Kept in step with what is on screen for screen readers and for the
	// browser's own translation, which read `<html lang>` rather than this
	// control.
	useLocaleHtmlLang();

	return (
		<div
			role="group"
			aria-label={t('chrome.languageSwitcherAriaLabel')}
			className="flex shrink-0 items-center gap-0.5 rounded-lg bg-zinc-100 p-0.5 dark:bg-zinc-800"
		>
			{LOCALES.map((option: Locale) => (
				<button
					key={option}
					type="button"
					aria-pressed={locale === option}
					lang={option}
					onClick={() => setLocale(option)}
					className={segmentClass(locale === option)}
				>
					{LOCALE_LABEL[option]}
				</button>
			))}
		</div>
	);
};
