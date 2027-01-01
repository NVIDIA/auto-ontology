// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { IconName } from '@/common/icons';
import type { CertificationStatus } from '@/enums/certification';
import { ComposerColumnType, ComposerSectionKind } from '@/enums/datasources';

/** Certification state attached to a certifiable field (name / description). */
export type ComposerCertification = {
	certified: boolean;
	/** Renders the full pill (icon + status text) instead of the icon-only badge. */
	showLabel?: boolean;
	/** What the page's Certification card names the certified thing, e.g. "Table", with its icon. */
	entity?: { label: string; icon: IconName };
	/** The Certification card as one cell per certifiable part (a term: name, description, attributes). */
	cells?: {
		label: string;
		icon: IconName;
		status: CertificationStatus;
		/** The certification id this cell changes in edit mode ('name', 'description'); a cell without one stays read-only. */
		id?: string;
	}[];
};

/** One labelled paragraph of a read-only text card. */
export type TextCardItem = {
	/** Keys the item's row, so a removal prompt left open stays with its item when the list reloads. */
	id?: string;
	label: string;
	text: string;
	/** Makes `text` a link to this page. */
	href?: string;
	/**
	 * Offers to remove the item. Resolves to an error message, or null once
	 * removed; the caller reloads the page, which drops the item.
	 */
	onRemove?: () => Promise<string | null>;
};

export type ComposerTextCardSection = {
	type: ComposerSectionKind.TEXT_CARD;
	id: string;
	title: string;
	body: string;
	/** Shown in place of `body` as one labelled paragraph each, on a card that is not editable. */
	items?: TextCardItem[];
	editable?: boolean;
	suggestable?: boolean;
	/** When set, renders a certification badge (view) / dropdown (edit) on the card. */
	certification?: ComposerCertification;
};

export type ComposerTagListSection = {
	type: ComposerSectionKind.TAG_LIST;
	id: string;
	title: string;
	values: string[];
	editable?: boolean;
	/**
	 * Note shown while the page is in edit mode: under the input when the section
	 * is editable, under the values when it is not — where it says why.
	 */
	hint?: string;
};

export type ComposerInfoGridSection = {
	type: ComposerSectionKind.INFO_GRID;
	id: string;
	title: string;
	items: { label: string; value: string; icon?: IconName }[];
};

type ComposerDataTableColumnBase = {
	key: string;
	label: string;
	/** Tailwind width class for the column (e.g. `w-44`). Best paired with a fixed table `layout`. */
	width?: string;
};

/**
 * Clipping is offered on text columns only. Pills clip and reveal themselves
 * chip by chip, and a badge is an icon, so a cell-wide tooltip over either
 * would be a second tooltip on top of the value's own one.
 */
export type ComposerDataTableColumn =
	| (ComposerDataTableColumnBase & {
			/** Renders the cell as plain text. The default when omitted. */
			type?: ComposerColumnType.TEXT;
			/** Clips long text to one line and shows the full value in a popover on hover, only when clipped. */
			truncate?: boolean;
			/**
			 * Tailwind max-width class applied to the cell when `truncate` is set.
			 * Defaults to `max-w-0`, which lets the line fill the whole column.
			 */
			maxWidthClass?: string;
	  })
	| (ComposerDataTableColumnBase & {
			/**
			 * Renders the cell as a list of read-only pills (`TAGS`) or an icon-only
			 * certification badge (`CERTIFICATION`, cell value is a
			 * `CertificationStatus`) or a type icon (`DATA_TYPE`, cell value is the SQL type name) instead of plain text.
			 */
			type:
				| ComposerColumnType.TAGS
				| ComposerColumnType.CERTIFICATION
				| ComposerColumnType.DATA_TYPE;
	  });

export type ComposerDataTableSection = {
	type: ComposerSectionKind.DATA_TABLE;
	id: string;
	title: string;
	/** The card's title icon; the column icon when unset. */
	icon?: IconName;
	columns: ComposerDataTableColumn[];
	rows: Record<string, string | string[]>[];
	/** When set with `onDataTableRowClick`, rows become clickable using this field as id. */
	rowIdKey?: string;
	/** Shown instead of the table (columns included) when `rows` is empty. */
	emptyMessage?: string;
	/** Column sizing strategy. Defaults to `auto`. Use `fixed` with column `width`s to align tables. */
	layout?: 'fixed' | 'auto';
	/** Limits the Sort By menu to these column keys. Every column but tags is offered when unset. */
	sortKeys?: string[];
};

export type ComposerLoadingPanelSection = {
	type: ComposerSectionKind.LOADING_PANEL;
	id: string;
	/** Shown under the spinner. */
	message: string;
};

export type ComposerZoneChip = {
	id: string;
	name: string;
	color: string | null;
	enabled: boolean;
};

export type ComposerZonesSection = {
	type: ComposerSectionKind.ZONES_CHIPS;
	id: string;
	title: string;
	zones: ComposerZoneChip[];
};

export type ComposerRelatedTermChip = {
	id: string;
	name: string;
};

export type ComposerRelatedTermsSection = {
	type: ComposerSectionKind.RELATED_TERMS_CHIPS;
	id: string;
	title: string;
	/** On a catalog page, 'right' draws the chips as a card in the right side column. */
	side?: 'right';
	terms: ComposerRelatedTermChip[];
};

export type ComposerEntity = {
	id: string;
	name: string;
	/** Catalog focus path (`dbId|schemaId|tableId` or `…|columnId`) used to navigate. */
	focusId: string;
};

export type ComposerEntitiesSection = {
	type: ComposerSectionKind.ENTITY_CHIPS;
	id: string;
	title: string;
	/** On a catalog page, 'right' draws the chips as a card in the right side column. */
	side?: 'right';
	entities: ComposerEntity[];
};

export type ComposerTagChip = {
	id: string;
	name: string;
	/** ISO 8601 creation time, for the picker's order. */
	created?: string;
};

export type ComposerEntityTagsSection = {
	type: ComposerSectionKind.ENTITY_TAGS;
	id: string;
	title: string;
	/** The tags the object carries, in the order they are rendered. */
	tags: ComposerTagChip[];
	/**
	 * Every tag that exists, which the picker offers minus the assigned ones.
	 * The section carries them so the composer stays a renderer of data rather
	 * than a fetcher: the page that knows the object already read them.
	 */
	options: ComposerTagChip[];
	/**
	 * Adds the remove buttons and the picker, in edit mode only. The edit is a
	 * pending one: Save hands `onPatchEdits` the section id mapped to the tag
	 * ids the object should end up with, and Cancel drops it.
	 */
	editable?: boolean;
};

export type ComposerOwnerOption = {
	id: string;
	name: string;
	kind: 'user' | 'group';
	color: string | null;
	image?: string | null;
};

export type ComposerOwnerSection = {
	type: ComposerSectionKind.OWNER;
	id: string;
	title: string;
	/** Null when the object is unassigned. */
	ownerId: string | null;
	/**
	 * `resource:action` the picker uses when it re-reads the live directory.
	 * The snapshot in `options` is only the first paint.
	 */
	permission: string;
	/**
	 * Who the select offers. The page filters them to the permission this
	 * object requires, and passes everyone when the card is only showing a name.
	 */
	options: ComposerOwnerOption[];
	/**
	 * In edit mode, a select whose value Save sends as this section's id.
	 * Empty string means unassigned.
	 */
	editable?: boolean;
};

export type ComposerSqlBlockSection = {
	type: ComposerSectionKind.SQL_BLOCK;
	id: string;
	title: string;
	sql: string;
	editable?: boolean;
};

export type ComposerSection =
	| ComposerTextCardSection
	| ComposerTagListSection
	| ComposerInfoGridSection
	| ComposerDataTableSection
	| ComposerLoadingPanelSection
	| ComposerZonesSection
	| ComposerRelatedTermsSection
	| ComposerEntitiesSection
	| ComposerEntityTagsSection
	| ComposerSqlBlockSection
	| ComposerOwnerSection;

const composerSectionTypes: readonly ComposerSectionKind[] = [
	ComposerSectionKind.TEXT_CARD,
	ComposerSectionKind.TAG_LIST,
	ComposerSectionKind.INFO_GRID,
	ComposerSectionKind.DATA_TABLE,
	ComposerSectionKind.LOADING_PANEL,
	ComposerSectionKind.ZONES_CHIPS,
	ComposerSectionKind.RELATED_TERMS_CHIPS,
	ComposerSectionKind.ENTITY_CHIPS,
	ComposerSectionKind.ENTITY_TAGS,
	ComposerSectionKind.SQL_BLOCK,
	ComposerSectionKind.OWNER,
];

export function isComposerSection(x: unknown): x is ComposerSection {
	return (
		x !== null &&
		typeof x === 'object' &&
		'type' in x &&
		composerSectionTypes.includes((x as ComposerSection).type as ComposerSectionKind)
	);
}
