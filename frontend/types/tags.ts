// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { TagItemType } from '@/enums/tags';

/**
 * Whoever a tag's `created_by` / `modified_by` names, as the `/api/tags` route
 * resolves it — the ids are stored in the catalog and the accounts live in the
 * `frontend` schema, so nothing but the gateway can put the two together.
 */
export type TagAuthor = {
	id: string;
	name: string;
	/** What to print for an account with no name set, as elsewhere in the app. */
	email: string;
	/** Address of the account's photo, when it has one. */
	image?: string | null;
};

export type Tag = {
	id: string;
	name: string;
	/** ISO 8601, from the database clock. */
	created: string;
	/** ISO 8601. Equal to `created` until something edits the tag. */
	modified: string;
	/**
	 * Who made the tag and who last renamed it, as opaque user ids.
	 *
	 * Each null means something of its own. `created_by` is null for a tag made
	 * by a caller that reached the backend without the gateway; `modified_by` is
	 * additionally null for a tag nobody has renamed, which is the same fact
	 * `modified === created` states. Either may also hold an id that names no
	 * account — one since deleted — and the list renders that as a null.
	 */
	created_by: string | null;
	modified_by: string | null;
	/**
	 * The accounts those ids name, added by the `/api/tags` route.
	 *
	 * Absent — rather than null — for a caller who may read the vocabulary but
	 * not manage it, since only the settings page shows authors. Null when the
	 * id names nobody: it was never recorded, it is the system sentinel, or the
	 * account has since been deleted.
	 */
	created_by_user?: TagAuthor | null;
	modified_by_user?: TagAuthor | null;
};

export type TagCreateInput = {
	name: string;
};

/** A rename — the name is the only part of a tag there is to edit. */
export type TagUpdateInput = {
	name: string;
};

/**
 * A tag as rendered beside the object it labels.
 *
 * Narrower than `Tag` on purpose: a chip needs the name to show and the id to
 * remove itself by, and the timestamps describe the tag rather than the
 * labelling.
 */
export type TagChip = {
	id: string;
	name: string;
	/** ISO 8601 creation time, which a picker orders by. Absent on a chip read off an object. */
	created?: string;
};

/** The object to label: which kind it is, and which one. */
export type TagTarget = {
	type: TagItemType;
	id: string;
};

/** The rule that applied a label, for the "Tagged By" column to name. */
export type TagItemRule = {
	id: string;
	name: string;
};

/**
 * One object carrying a tag.
 *
 * `path` says where the object sits — `database.schema` for a table,
 * `database.schema.table` for a column, and the owning term for either kind of
 * attribute. Null only for a term, which is a glossary entry rather than a
 * catalog object and sits under nothing.
 */
export type TagItem = {
	id: string;
	name: string;
	type: TagItemType;
	path: string | null;
	/** ISO 8601. When the tag was applied to this object. */
	tagged: string;
	/**
	 * Where the label came from: the account that applied it by hand, the
	 * `rule` that matched, or neither — which the column shows as "Auto
	 * Generated": an attach carrying no identity is the deployment labelling
	 * something itself, and so is a row written before either column existed.
	 * At most one of the two is set.
	 *
	 * `tagged_by` is a stored account id; `tagged_by_user` is the account the
	 * `/api/tags/{id}/targets` route resolved it to. Null when the id names an
	 * account since deleted — these ids are not foreign keys, so a label
	 * outlives its user — and the column shows "Auto Generated" for that too,
	 * having no person and no rule to name.
	 */
	tagged_by: string | null;
	tagged_by_user?: TagAuthor | null;
	rule: TagItemRule | null;
	/**
	 * The same relationships as `path`, as ids — what a link to the object's own
	 * page is built from, since those pages are keyed by id and the names in
	 * `path` are not unique enough to look one up by.
	 *
	 * Each kind carries only the ones it has: a table its database and schema, a
	 * column those plus its table, an attribute the term whose page lists it, a
	 * term none at all. An attribute always has one — the backend refuses to tag
	 * one that does not — so every row has somewhere to open.
	 */
	database_id: string | null;
	schema_id: string | null;
	table_id: string | null;
	term_id: string | null;
};
