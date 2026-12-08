// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { Dictionary, TranslationKey, TranslationValues } from './en';
import { dictionaries } from './en';
import { zh } from './zh';
import { LOCALES, Locale, localeOrDefault } from '@/enums/locale';

/**
 * The catalogues the app can render in, plus the English fallback.
 *
 * English is both the default and the last resort: `zh` is typed `Dictionary`,
 * so it is complete at compile time, and a runtime lookup that somehow misses
 * still lands on English rather than on a key or an empty string.
 */
const catalogues: Record<Locale, Dictionary> = {
	[Locale.En]: dictionaries.en,
	[Locale.ZhCn]: zh,
};

export const getDictionary = (locale: Locale): Dictionary => catalogues[locale];

/**
 * Fills the `{name}` placeholders a catalogue entry carries.
 *
 * Only the names given are replaced: a placeholder no caller supplied is left
 * as written, which is visible in development rather than silently blank.
 */
export const interpolate = (template: string, values: TranslationValues): string =>
	template.replace(/\{(\w+)\}/g, (match, name: string) =>
		name in values ? String(values[name]) : match,
	);

/**
 * The `t` a component is handed.
 *
 * One call rather than two — `t('search.limitBanner', { limit })` — so a string
 * and its values cannot be separated by a careless edit.
 *
 * The key is a leaf of the English catalogue rather than a bare string, so a
 * typo — or a key that names a section that does not exist — is a type error at
 * the call site instead of a literal reaching the screen.
 */
export type Translate = (key: TranslationKey, values?: TranslationValues) => string;

/**
 * Reads one dotted key out of a catalogue.
 *
 * An own-property check rather than `in`, because a key is only a key when the
 * catalogue declares it: `in` also answers for `toString` and the rest of
 * `Object.prototype`, and a lookup landing on one of those would render a
 * function's source where a string belongs.
 */
const read = (catalogue: Dictionary, key: string): string | undefined => {
	let node: unknown = catalogue;
	for (const part of key.split('.')) {
		if (typeof node !== 'object' || node === null) return undefined;
		if (!Object.hasOwn(node, part)) return undefined;
		node = (node as Record<string, unknown>)[part];
	}
	return typeof node === 'string' ? node : undefined;
};

/**
 * A translator for one locale.
 *
 * Falls back per key rather than per catalogue, so one unfinished entry costs
 * one English string rather than the whole screen.
 */
export const createTranslator = (localeValue: string | null | undefined): Translate => {
	const locale = localeOrDefault(localeValue);
	const catalogue = getDictionary(locale);

	return (key, values) => {
		const template =
			read(catalogue, key) ?? read(dictionaries.en, key) ?? interpolate(key, values ?? {});
		return values == null ? template : interpolate(template, values);
	};
};

export { LOCALES };
