// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * The UI languages this build ships translations for.
 *
 * English stays the default and the fallback: a locale that is missing a key
 * falls back to English rather than rendering an id or an empty string, and
 * nothing changes on screen until somebody picks another language.
 */
export enum Locale {
	En = 'en',
	ZhCn = 'zh-CN',
}

/** Every locale, in the order the language switcher offers them. */
export const LOCALES: readonly Locale[] = [Locale.En, Locale.ZhCn];

export const LOCALE_LABEL: Record<Locale, string> = {
	[Locale.En]: 'English',
	[Locale.ZhCn]: '简体中文',
};

/**
 * Narrows an untrusted string (a stored preference, a URL, a header) to a
 * locale this build knows. Anything else is the default, so a stale or
 * misspelled value cannot leave the UI without strings.
 */
export const localeOrDefault = (value: string | null | undefined): Locale =>
	LOCALES.find((locale) => locale === value) ?? Locale.En;

/** The BCP 47 tag `<html lang>` wants, which for these two is the enum value. */
export const localeToHtmlLang = (locale: Locale): string => locale;
