// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { supplementsApi } from '@/api/settings';
import { ComposerSectionKind } from '@/enums/datasources';
import { sqlAttributeOriginItems, supplementNoteItems } from '@/lib/supplements';
import type { ComposerTextCardSection } from '@/types/composer-section';
import type { SupplementNote } from '@/types/terms';

/**
 * Removes a note from the page of *pageId* — the table, column, Term or
 * ColumnAttribute it shows — then *reload*s that page; the note stays on its
 * other pages. Resolves to the error message, or null once removed.
 */
export const removeSupplementNote =
	(pageId: string, reload: () => void) =>
	async (noteId: string): Promise<string | null> => {
		try {
			await supplementsApi.removeNote(noteId, pageId);
		} catch (error) {
			return error instanceof Error && error.message.includes('403')
				? 'You may not remove notes from Supplements.'
				: 'The note could not be removed.';
		}
		reload();
		return null;
	};

/**
 * The read-only "Notes from Supplements" card, or none when there are no
 * notes. With *remove*, each note offers to be removed.
 */
export const supplementNotesSections = (
	notes: SupplementNote[] | undefined,
	remove?: (noteId: string) => Promise<string | null>,
): ComposerTextCardSection[] =>
	notes && notes.length > 0
		? [
				{
					type: ComposerSectionKind.TEXT_CARD,
					id: 'supplement_notes',
					title: 'Notes from Supplements',
					body: '',
					items: supplementNoteItems(notes, remove),
				},
			]
		: [];

/** The "Drafted from Supplement" card of a SQL attribute a Supplement's digest wrote. */
export const sqlAttributeOriginSections = (
	supplement: { id: string; name: string | null } | null | undefined,
): ComposerTextCardSection[] => {
	const items = sqlAttributeOriginItems(supplement);
	return items.length > 0
		? [
				{
					type: ComposerSectionKind.TEXT_CARD,
					id: 'supplement_origin',
					title: 'Drafted from Supplement',
					body: '',
					items,
				},
			]
		: [];
};
