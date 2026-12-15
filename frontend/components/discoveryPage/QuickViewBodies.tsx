// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useQuery } from '@tanstack/react-query';
import { analyses } from '@/api/analyses';
import { datasources } from '@/api/datasources';
import { explorationApi } from '@/api/exploration';
import { pqlAnalyses } from '@/api/pqlAnalyses';
import { sqlAttributesApi } from '@/api/sqlAttributes';
import { tagsApi } from '@/api/tags';
import { termsApi } from '@/api/terms';
import { IconName } from '@/common/icons';
import { SearchObjectType } from '@/enums/search';
import { TagItemType } from '@/enums/tags';
import { catalogPathFromFocusId } from '@/lib/data/data-catalog-path';
import { ownerQueries } from '@/lib/queries/owners';
import type { GlobalSearchItem } from '@/types/search';
import {
	Activity,
	ChipsCard,
	CodeCard,
	DateCard,
	DescriptionCard,
	FieldsCard,
	InfoCard,
	LoadError,
	OwnerCard,
	TagsCard,
	ValueCard,
	type FieldRow,
} from './QuickViewParts';

/** The breadcrumb hop of a hit with this label, as the search reads it. */
const crumbOf = (item: GlobalSearchItem, type: string) =>
	item.breadcrumbs.find((crumb) => crumb.type === type);

/**
 * One read of the catalog. A failed read throws, so its query reports the error and the
 * body can say so and offer a retry, rather than showing it as empty.
 */
const unwrap = <T,>(res: { error?: unknown; message?: string; data?: T }): T | null => {
	if (res.error) throw new Error(res.message || 'Request failed');
	return res.data ?? null;
};

const STALE = 60_000;
/** Largest `limit` the backend accepts on a list route. */
const PAGE_SIZE = 100;

/** Pages through a list until the row with this id turns up, or the list runs out. */
const findInPages = async <T extends { id: string }>(
	fetchPage: (page: {
		skip: number;
		limit: number;
	}) => Promise<{ error?: unknown; message?: string; data?: T[]; total?: number }>,
	id: string,
): Promise<T | null> => {
	for (let skip = 0; ; skip += PAGE_SIZE) {
		const res = await fetchPage({ skip, limit: PAGE_SIZE });
		const rows = unwrap(res) ?? [];
		const found = rows.find((row) => row.id === id);
		if (found != null) return found;
		if (rows.length < PAGE_SIZE || skip + rows.length >= (res.total ?? 0)) return null;
	}
};

/** How many of a tag's targets the Quick View lists. */
const TAG_TARGETS_SHOWN = 50;

const termHref = (id: string) => `/terms?focus=${encodeURIComponent(id)}`;

const TAG_TYPE_ICON: Record<TagItemType, IconName> = {
	[TagItemType.Term]: IconName.Terms,
	[TagItemType.Table]: IconName.Table,
	[TagItemType.Column]: IconName.Column,
	[TagItemType.ColumnAttribute]: IconName.Attributes,
	[TagItemType.SqlAttribute]: IconName.CodeBracket,
};

const TAG_TYPE_LABEL: Record<TagItemType, string> = {
	[TagItemType.Term]: 'Term',
	[TagItemType.Table]: 'Table',
	[TagItemType.Column]: 'Column',
	[TagItemType.ColumnAttribute]: 'Column Attribute',
	[TagItemType.SqlAttribute]: 'SQL Attribute',
};

/** A Term's own page of data: owner, tags, entities, related terms, who made it and who changed it. */
export const TermBody = ({ item }: { item: GlobalSearchItem }) => {
	const term = useQuery({
		queryKey: ['quick-view', 'term', item.id] as const,
		queryFn: async () => unwrap(await termsApi.get(item.id)),
		staleTime: STALE,
	});
	const owners = useQuery(ownerQueries.all());
	const detail = term.data;
	const loading = term.isLoading;
	const synonyms = detail?.synonyms ?? item.synonyms ?? [];
	return (
		<>
			<LoadError queries={[term, owners]} />
			<DescriptionCard
				text={detail ? detail.description : item.description}
				loading={loading && !item.description}
			/>
			{synonyms.length > 0 && (
				<ChipsCard
					icon={IconName.Alias}
					title="Synonyms"
					chips={synonyms.map((synonym) => ({ id: synonym, name: synonym }))}
				/>
			)}
			<OwnerCard
				title="Term Owner"
				ownerId={detail?.owner_id}
				owners={owners.data}
				loading={loading || owners.isLoading}
				unavailable={term.isError || owners.isError}
			/>
			<TagsCard tags={detail?.tags ?? []} loading={loading} unavailable={term.isError} />
			<ChipsCard
				loading={loading}
				unavailable={term.isError}
				icon={IconName.BiElements}
				title="Entities"
				chips={(detail?.tables ?? []).map((table) => ({
					id: table.id,
					name: table.name,
					href: catalogPathFromFocusId(
						[table.db_id, table.schema_id, table.id].join('|'),
					),
				}))}
			/>
			<ChipsCard
				loading={loading}
				unavailable={term.isError}
				icon={IconName.Connection}
				title="Related Terms"
				chips={(detail?.related_terms ?? []).map((related) => ({
					id: related.id,
					name: related.name,
					href: termHref(related.id),
				}))}
			/>
			<Activity
				icon={IconName.User}
				title="Created by"
				author={detail?.created_by_user}
				date={detail?.created}
				loading={loading}
			/>
			<Activity
				icon={IconName.LastUsed}
				title="Last Modified"
				author={detail?.modified_by_user}
				date={detail?.modified}
				loading={loading}
			/>
		</>
	);
};

/** A column attribute: its description, its Term's owner, the columns it is read from, its Term. */
export const AttributeBody = ({ item }: { item: GlobalSearchItem }) => {
	const owners = useQuery(ownerQueries.all());
	const parentId = item.parent_id;
	const parent = useQuery({
		queryKey: ['quick-view', 'term', parentId] as const,
		queryFn: async () => (parentId ? unwrap(await termsApi.get(parentId)) : null),
		enabled: parentId != null,
		staleTime: STALE,
	});
	const links = useQuery({
		queryKey: ['quick-view', 'attribute', item.id] as const,
		queryFn: async () =>
			unwrap(
				await explorationApi.getColumnAttributeExplorationDetails(item.id, { limit: 1 }),
			),
		staleTime: STALE,
	});
	const term = links.data?.term ?? null;
	return (
		<>
			<LoadError queries={[parent, links, owners]} />
			<DescriptionCard text={item.description} />
			<OwnerCard
				title="Term Owner"
				ownerId={parent.data?.owner_id}
				owners={owners.data}
				loading={parent.isLoading || owners.isLoading}
				unavailable={parent.isError || owners.isError}
			/>
			<InfoCard
				loading={links.isLoading}
				unavailable={links.isError}
				icon={IconName.BiElements}
				title="Entities"
				rows={[
					{
						icon: IconName.Column,
						label: 'Columns',
						value: links.data?.columns_total ?? '—',
					},
				]}
			/>
			{(links.isLoading || term != null) && (
				<ChipsCard
					loading={links.isLoading}
					icon={IconName.Terms}
					title="Related Terms"
					chips={
						term == null
							? []
							: [{ id: term.id, name: term.name ?? term.id, href: termHref(term.id) }]
					}
				/>
			)}
		</>
	);
};

/** A SQL attribute: its definition, owner, tags and history, read from the attribute itself. */
export const SqlAttributeBody = ({ item }: { item: GlobalSearchItem }) => {
	const owners = useQuery(ownerQueries.all());
	const attribute = useQuery({
		queryKey: ['quick-view', 'sql-attribute', item.id] as const,
		queryFn: async () => unwrap(await sqlAttributesApi.get(item.id)),
		staleTime: STALE,
	});
	const detail = attribute.data;
	return (
		<>
			<LoadError queries={[attribute, owners]} />
			<DescriptionCard
				text={detail ? detail.description : item.description}
				loading={attribute.isLoading && !item.description}
			/>
			<CodeCard
				title="SQL Code (Definition)"
				code={detail?.sql ?? detail?.expression}
				loading={attribute.isLoading}
			/>
			<OwnerCard
				title="Term Owner"
				ownerId={detail?.owner_id}
				owners={owners.data}
				loading={attribute.isLoading || owners.isLoading}
				unavailable={attribute.isError || owners.isError}
			/>
			<TagsCard
				tags={detail?.tags ?? []}
				loading={attribute.isLoading}
				unavailable={attribute.isError}
			/>
			{(attribute.isLoading || detail != null) && (
				<ChipsCard
					loading={attribute.isLoading}
					icon={IconName.Terms}
					title="Related Terms"
					chips={
						detail == null
							? []
							: [
									{
										id: detail.term_id,
										name: detail.term_name,
										href: termHref(detail.term_id),
									},
								]
					}
				/>
			)}
			<Activity
				icon={IconName.User}
				title="Created by"
				author={detail?.created_by_user}
				date={detail?.created}
				loading={attribute.isLoading}
			/>
			<Activity
				icon={IconName.LastUsed}
				title="Last Modified"
				author={detail?.modified_by_user}
				date={detail?.modified}
				loading={attribute.isLoading}
			/>
		</>
	);
};

/** An analysis: its description and the SQL or PQL it runs. The list has no read by id, so it is found by name. */
export const AnalysisBody = ({ item }: { item: GlobalSearchItem }) => {
	const isPql = item.type === SearchObjectType.PqlAnalysis;
	const owners = useQuery(ownerQueries.all());
	const analysis = useQuery({
		queryKey: ['quick-view', 'analysis', item.type, item.id] as const,
		queryFn: async () => {
			const query = item.name ?? undefined;
			if (isPql) {
				const row = await findInPages(
					(page) => pqlAnalyses.list({ query, ...page }),
					item.id,
				);
				return row == null
					? null
					: { code: row.pql, owner_id: row.owner_id, created: row.created };
			}
			const row = await findInPages((page) => analyses.list({ query, ...page }), item.id);
			return row == null
				? null
				: { code: row.sql, owner_id: row.owner_id, created: row.created };
		},
		staleTime: STALE,
	});
	return (
		<>
			<LoadError queries={[analysis, owners]} />
			<DescriptionCard text={item.description} />
			<CodeCard
				title={isPql ? 'PQL Code' : 'SQL Code'}
				code={analysis.data?.code}
				loading={analysis.isLoading}
			/>
			<OwnerCard
				title="Analysis Owner"
				ownerId={analysis.data?.owner_id}
				owners={owners.data}
				loading={analysis.isLoading || owners.isLoading}
				unavailable={analysis.isError || owners.isError}
			/>
			<DateCard
				icon={IconName.Date}
				title="Created At"
				date={analysis.data?.created}
				loading={analysis.isLoading}
			/>
		</>
	);
};

/** A table or view: its description, owner, tags, counts, related terms and fields. */
export const TableBody = ({ item }: { item: GlobalSearchItem }) => {
	const owners = useQuery(ownerQueries.all());
	const schemaId = crumbOf(item, 'Schema')?.id ?? null;
	const databaseName = crumbOf(item, 'Database')?.name;
	const table = useQuery({
		queryKey: ['quick-view', 'table', item.id] as const,
		queryFn: async () => {
			if (schemaId == null) return null;
			const res = await datasources.getTablesForSchema(schemaId, { databaseName });
			return unwrap(res)?.find((row) => row.id === item.id) ?? null;
		},
		enabled: schemaId != null,
		staleTime: STALE,
	});
	const columns = useQuery({
		queryKey: ['quick-view', 'table-columns', item.id] as const,
		queryFn: async () => unwrap(await datasources.getColumnsForTable(item.id, { limit: 50 })),
		staleTime: STALE,
	});
	const links = useQuery({
		queryKey: ['quick-view', 'table-links', item.id] as const,
		queryFn: async () =>
			unwrap(await explorationApi.getTableExplorationDetails(item.id, { limit: 20 })),
		staleTime: STALE,
	});
	const detail = table.data;
	const terms = links.data?.terms ?? [];
	const fields: FieldRow[] = (columns.data ?? []).map((column) => ({
		id: column.id,
		type: column.data_type ?? '—',
		name: column.column_name,
		tags: column.tags,
	}));
	const showTags = fields.some((field) => (field.tags ?? []).length > 0);
	return (
		<>
			<LoadError queries={[table, columns, links, owners]} />
			<DescriptionCard
				text={detail ? detail.description : item.description}
				loading={table.isLoading && !item.description}
			/>
			<OwnerCard
				loading={table.isLoading || owners.isLoading}
				title={
					item.table_type != null && item.table_type !== 'base table'
						? 'View Owner'
						: 'Table Owner'
				}
				ownerId={detail?.owner_id}
				owners={owners.data}
				unavailable={table.isError || owners.isError}
			/>
			<TagsCard
				tags={detail?.tags ?? []}
				loading={table.isLoading}
				unavailable={table.isError}
			/>
			<InfoCard
				loading={table.isLoading || links.isLoading}
				unavailable={table.isError || links.isError}
				icon={IconName.Info}
				title="Statistics"
				rows={[
					{
						icon: IconName.Column,
						label: 'Columns',
						value: detail?.columns_count ?? fields.length,
					},
					{
						icon: IconName.Terms,
						label: 'Terms',
						value: detail?.terms_count ?? links.data?.terms_total ?? terms.length,
					},
					{
						icon: IconName.CodeBracket,
						label: 'Queries',
						value: links.data?.queries.length ?? detail?.sql_count ?? 0,
					},
				]}
			/>
			<ChipsCard
				loading={links.isLoading}
				unavailable={links.isError}
				icon={IconName.Terms}
				title="Related Terms"
				count={links.data?.terms_total}
				chips={terms.map((term) => ({
					id: term.id,
					name: term.name,
					href: termHref(term.id),
				}))}
			/>
			<FieldsCard
				title={
					columns.isLoading
						? 'Fields'
						: `Fields (${detail?.columns_count ?? fields.length})`
				}
				loading={columns.isLoading}
				unavailable={columns.isError}
				rows={fields}
				showTags={showTags}
			/>
		</>
	);
};

/** A column: its description, type, tags, and the attribute it carries. Found among its table's columns. */
export const ColumnBody = ({ item }: { item: GlobalSearchItem }) => {
	const tableId = crumbOf(item, 'Table')?.id ?? item.parent_id ?? null;
	const column = useQuery({
		queryKey: ['quick-view', 'column', item.id] as const,
		queryFn: async () => {
			if (tableId == null) return null;
			return findInPages((page) => datasources.getColumnsForTable(tableId, page), item.id);
		},
		enabled: tableId != null,
		staleTime: STALE,
	});
	const links = useQuery({
		queryKey: ['quick-view', 'column-links', item.id] as const,
		queryFn: async () => unwrap(await explorationApi.getColumnExplorationDetails(item.id)),
		staleTime: STALE,
	});
	const detail = column.data;
	const attribute = links.data?.column_attribute ?? null;
	return (
		<>
			<LoadError queries={[column, links]} />
			<DescriptionCard text={detail ? detail.description : item.description} />
			<TagsCard
				tags={detail?.tags ?? []}
				loading={column.isLoading}
				unavailable={column.isError}
			/>
			<InfoCard
				loading={column.isLoading}
				unavailable={column.isError}
				icon={IconName.Info}
				title="Information"
				rows={[
					{
						icon: IconName.Column,
						label: 'Field Type',
						value: detail?.data_type ?? '—',
					},
					{
						icon: IconName.Table,
						label: 'Position',
						value: detail?.ordinal_position ?? '—',
					},
				]}
			/>
			{(column.isLoading || (detail?.sample_values ?? []).length > 0) && (
				<ChipsCard
					loading={column.isLoading}
					icon={IconName.SampleValues}
					title="Sample Values"
					chips={(detail?.sample_values ?? []).map((value) => ({
						id: value,
						name: value,
					}))}
				/>
			)}
			<InfoCard
				loading={links.isLoading}
				unavailable={links.isError}
				icon={IconName.CodeBracket}
				title="Popularity"
				rows={[
					{
						icon: IconName.CodeBracket,
						label: 'Queries',
						value: links.data?.sql_queries.length ?? 0,
					},
					{
						icon: IconName.Link,
						label: 'Referenced By',
						value: links.data?.referencing_columns.length ?? 0,
					},
				]}
			/>
			{(links.isLoading || attribute != null) && (
				<ChipsCard
					loading={links.isLoading}
					icon={IconName.Attributes}
					title="Related Attributes"
					chips={
						attribute == null
							? []
							: [{ id: attribute.id, name: attribute.name ?? attribute.id }]
					}
				/>
			)}
		</>
	);
};

/** A tag: when it was made and changed, and everything it labels. */
export const TagBody = ({ item }: { item: GlobalSearchItem }) => {
	const tag = useQuery({
		queryKey: ['quick-view', 'tag', item.id] as const,
		queryFn: async () => unwrap(await tagsApi.getById(item.id)),
		staleTime: STALE,
	});
	const targets = useQuery({
		queryKey: ['quick-view', 'tag-targets', item.id] as const,
		queryFn: async () => {
			const res = await tagsApi.getTargets(item.id, { limit: TAG_TARGETS_SHOWN });
			return { items: unwrap(res) ?? [], total: res.total ?? 0 };
		},
		staleTime: STALE,
	});
	const detail = tag.data;
	const total = targets.data?.total ?? 0;
	const fields: FieldRow[] = (targets.data?.items ?? []).map((target) => ({
		id: `${target.type}:${target.id}`,
		type: TAG_TYPE_LABEL[target.type] ?? target.type,
		icon: TAG_TYPE_ICON[target.type],
		name: target.path ?? target.name,
	}));
	const fieldsTitle =
		total > fields.length
			? `Fields (showing ${fields.length} of ${total})`
			: `Fields (${Math.max(total, fields.length)})`;
	return (
		<>
			<LoadError queries={[tag, targets]} />
			<Activity
				icon={IconName.User}
				title="Created by"
				author={detail?.created_by_user}
				date={detail?.created}
				loading={tag.isLoading}
			/>
			<Activity
				icon={IconName.LastUsed}
				title="Last Modified"
				author={detail?.modified_by_user}
				date={detail?.modified}
				loading={tag.isLoading}
			/>
			<FieldsCard
				title={targets.isLoading || targets.isError ? 'Fields' : fieldsTitle}
				rows={fields}
				showTags={false}
				loading={targets.isLoading}
				unavailable={targets.isError}
			/>
		</>
	);
};

/** A database: its owner and when it was added and last pulled. */
export const DatabaseBody = ({ item }: { item: GlobalSearchItem }) => {
	const owners = useQuery(ownerQueries.all());
	const database = useQuery({
		queryKey: ['quick-view', 'database', item.id] as const,
		queryFn: async () => {
			const res = await datasources.getDBs();
			return unwrap(res)?.find((row) => row.id === item.id) ?? null;
		},
		staleTime: STALE,
	});
	const detail = database.data;
	return (
		<>
			<LoadError queries={[database, owners]} />
			<OwnerCard
				title="Database Owner"
				ownerId={detail?.owner_id}
				owners={owners.data}
				loading={database.isLoading || owners.isLoading}
				unavailable={database.isError || owners.isError}
			/>
			<DateCard
				icon={IconName.Date}
				title="Created At"
				date={detail?.created}
				loading={database.isLoading}
			/>
			<DateCard
				icon={IconName.Refresh}
				title="Last Pulled"
				date={detail?.pulled}
				loading={database.isLoading}
			/>
		</>
	);
};

/** A schema: its description, owner, table count and when it was added. */
export const SchemaBody = ({ item }: { item: GlobalSearchItem }) => {
	const owners = useQuery(ownerQueries.all());
	const databaseId = crumbOf(item, 'Database')?.id ?? null;
	const schema = useQuery({
		queryKey: ['quick-view', 'schema', item.id] as const,
		queryFn: async () => {
			if (databaseId == null) return null;
			const res = await datasources.getSchemasForDatabase(databaseId);
			return unwrap(res)?.find((row) => row.id === item.id) ?? null;
		},
		enabled: databaseId != null,
		staleTime: STALE,
	});
	const detail = schema.data;
	return (
		<>
			<LoadError queries={[schema, owners]} />
			<DescriptionCard
				text={detail ? detail.description : item.description}
				loading={schema.isLoading && !item.description}
			/>
			<OwnerCard
				title="Schema Owner"
				ownerId={detail?.owner_id}
				owners={owners.data}
				loading={schema.isLoading || owners.isLoading}
				unavailable={schema.isError || owners.isError}
			/>
			{(schema.isLoading || detail != null) && (
				<ValueCard
					icon={IconName.Table}
					title="Tables"
					value={detail?.tables_count}
					loading={schema.isLoading}
				/>
			)}
			<DateCard
				icon={IconName.Date}
				title="Added"
				date={detail?.created}
				loading={schema.isLoading}
			/>
		</>
	);
};
