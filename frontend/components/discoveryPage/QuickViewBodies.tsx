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
import { isViewTableType } from '@/common/globalSearchMeta';
import { IconName } from '@/common/icons';
import { Tag } from '@/common/Tag';
import { catalogNodeInfo } from '@/components/dataPage/catalog-node-utils';
import { getTableType } from '@/components/dataPage/get-table-type';
import type { AttributeColumnRef } from '@/types/terms';
import { SearchObjectType } from '@/enums/search';
import { TagItemType } from '@/enums/tags';
import { catalogPathFromFocusId } from '@/lib/data/data-catalog-path';
import { findOwner } from '@/lib/owners';
import { ownerQueries } from '@/lib/queries/owners';
import type { GlobalSearchItem } from '@/types/search';
import {
	Activity,
	Card,
	CardSkeleton,
	ChipsCard,
	CodeCard,
	DateCard,
	DescriptionCard,
	FieldsCard,
	InfoCard,
	OwnerCard,
	TagsCard,
	ValueCard,
	type FieldRow,
} from './QuickViewParts';

/** The breadcrumb hop of a hit with this label, as the search reads it. */
const crumbOf = (item: GlobalSearchItem, type: string) =>
	item.breadcrumbs.find((crumb) => crumb.type === type);

/**
 * One read of the catalog. A failed read throws, so its query reports the failure (and the panel
 * offers Retry) instead of passing for an empty result; a read that succeeds with nothing is null.
 */
const failIfError = (res: { error?: unknown; message?: string }): void => {
	if (res.error) throw new Error(res.message ?? 'Failed to read the catalog.');
};
const unwrap = <T,>(res: { error?: unknown; message?: string; data?: T }): T | null => {
	failIfError(res);
	return res.data ?? null;
};

const STALE = 60_000;
/** Largest `limit` the backend accepts on the columns route. */
const COLUMN_PAGE_SIZE = 100;
/** Rows read per page when an analysis is looked up in the list. */
const ANALYSIS_PAGE_SIZE = 50;
/** How many of a tag's labelled objects the panel lists. */
const TAG_TARGET_PREVIEW = 50;

const termHref = (id: string) => `/terms?focus=${encodeURIComponent(id)}`;

const TAG_TYPE_ICON: Record<TagItemType, IconName> = {
	[TagItemType.Term]: IconName.Terms,
	[TagItemType.Schema]: IconName.Schema,
	[TagItemType.Table]: IconName.Table,
	[TagItemType.Column]: IconName.Column,
	[TagItemType.ColumnAttribute]: IconName.Attributes,
	[TagItemType.SqlAttribute]: IconName.CodeBracket,
};

const TAG_TYPE_LABEL: Record<TagItemType, string> = {
	[TagItemType.Term]: 'Term',
	[TagItemType.Schema]: 'Schema',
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
			<DescriptionCard
				text={detail?.description ?? item.description}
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
			/>
			<TagsCard tags={detail?.tags ?? []} loading={loading} />
			<ChipsCard
				loading={loading}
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

/** A column attribute, as its own page lays it out: description, certification, samples, owner, history, tags and the columns it reads. */
export const AttributeBody = ({ item }: { item: GlobalSearchItem }) => {
	const owners = useQuery(ownerQueries.all());
	const parentId = item.parent_id;
	const parent = useQuery({
		queryKey: ['quick-view', 'term', parentId] as const,
		queryFn: async () => (parentId ? unwrap(await termsApi.get(parentId)) : null),
		enabled: parentId != null,
		staleTime: STALE,
	});
	const attributes = useQuery({
		queryKey: ['quick-view', 'term-attributes', parentId] as const,
		queryFn: async () =>
			parentId ? unwrap(await termsApi.getColumnAttributes(parentId)) : null,
		enabled: parentId != null,
		staleTime: STALE,
	});
	const attribute = attributes.data?.find((candidate) => candidate.id === item.id);
	const loading = attributes.isLoading;
	const columnChip = (column: AttributeColumnRef) => ({
		id: column.id,
		name: `${column.table_name}.${column.column_name}`,
		href: catalogPathFromFocusId(
			[column.db_id, column.schema_id, column.table_id, column.id].join('|'),
		),
	});
	const samples = attribute?.sample_values ?? [];
	return (
		<>
			<DescriptionCard
				text={attribute?.description ?? item.description}
				loading={loading && !item.description}
			/>
			<Card icon={IconName.SampleValues} title="Sample Values">
				{loading ? (
					<CardSkeleton shape="chips" />
				) : samples.length > 0 ? (
					<div className="flex flex-wrap gap-2">
						{samples.map((sample) => (
							<Tag key={sample} label={sample} />
						))}
					</div>
				) : (
					<p className="text-secondary">None</p>
				)}
			</Card>
			<OwnerCard
				title="Term Owner"
				ownerId={parent.data?.owner_id}
				owners={owners.data}
				loading={parent.isLoading || owners.isLoading}
			/>
			<TagsCard tags={attribute?.tags ?? []} loading={loading} />
			<ChipsCard
				loading={loading}
				icon={IconName.BiElements}
				title="Primary Column"
				chips={attribute?.primary_column ? [columnChip(attribute.primary_column)] : []}
			/>
			<ChipsCard
				loading={loading}
				icon={IconName.BiElements}
				title="Referenced Columns"
				chips={(attribute?.referenced_columns ?? []).map(columnChip)}
			/>
			<Activity
				icon={IconName.User}
				title="Created by"
				author={attribute?.created_by_user}
				date={attribute?.created}
				loading={loading}
				showEmpty
			/>
			<Activity
				icon={IconName.LastUsed}
				title="Last Modified"
				author={attribute?.modified_by_user}
				date={attribute?.modified}
				loading={loading}
				showEmpty
			/>
		</>
	);
};

/** A SQL attribute: its own definition, tags and history, and its term's owner from the search hit. */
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
			<DescriptionCard
				text={detail?.description ?? item.description}
				loading={attribute.isLoading && !item.description}
			/>
			<CodeCard
				title="SQL"
				code={detail?.sql ?? detail?.expression}
				loading={attribute.isLoading}
			/>
			<OwnerCard
				title="Term Owner"
				ownerId={item.owner_id}
				owners={owners.data}
				loading={owners.isLoading}
			/>
			<TagsCard tags={detail?.tags ?? []} loading={attribute.isLoading} />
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
			// The list has no read by id and caps a page, so page until the analysis turns up.
			if (isPql) {
				for (let skip = 0; ; skip += ANALYSIS_PAGE_SIZE) {
					const res = await pqlAnalyses.list({ query, skip, limit: ANALYSIS_PAGE_SIZE });
					failIfError(res);
					const rows = res.data ?? [];
					const row = rows.find((candidate) => candidate.id === item.id);
					if (row != null) {
						return {
							code: row.pql,
							owner_id: row.owner_id,
							created_by: row.created_by,
							created: row.created,
						};
					}
					if (rows.length < ANALYSIS_PAGE_SIZE || skip + rows.length >= (res.total ?? 0))
						return null;
				}
			}
			for (let skip = 0; ; skip += ANALYSIS_PAGE_SIZE) {
				const res = await analyses.list({ query, skip, limit: ANALYSIS_PAGE_SIZE });
				failIfError(res);
				const rows = res.data ?? [];
				const row = rows.find((candidate) => candidate.id === item.id);
				if (row != null) {
					return {
						code: row.sql,
						owner_id: row.owner_id,
						created_by: row.created_by,
						created: row.created,
					};
				}
				if (rows.length < ANALYSIS_PAGE_SIZE || skip + rows.length >= (res.total ?? 0))
					return null;
			}
		},
		staleTime: STALE,
	});
	const creatorUser = findOwner(owners.data ?? [], analysis.data?.created_by);
	const creator =
		creatorUser == null
			? null
			: { id: creatorUser.id, name: creatorUser.name, email: '', image: creatorUser.image };
	return (
		<>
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
			/>
			<Activity
				icon={IconName.User}
				title="Created by"
				author={creator}
				date={analysis.data?.created}
				loading={analysis.isLoading || owners.isLoading}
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
			failIfError(res);
			return res.data?.find((row) => row.id === item.id) ?? null;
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
	const tableInfo = catalogNodeInfo[getTableType(detail?.table_type ?? item.table_type ?? null)];
	return (
		<>
			<DescriptionCard
				text={detail?.description ?? item.description}
				loading={table.isLoading && !item.description}
			/>
			<OwnerCard
				loading={table.isLoading || owners.isLoading}
				title={
					isViewTableType(detail?.table_type ?? item.table_type)
						? 'View Owner'
						: 'Table Owner'
				}
				ownerId={detail?.owner_id}
				owners={owners.data}
			/>
			<TagsCard tags={detail?.tags ?? []} loading={table.isLoading} />
			<InfoCard
				loading={table.isLoading}
				icon={IconName.Info}
				title="Information"
				rows={[
					{ icon: tableInfo.icon, label: 'Type', value: tableInfo.title },
					{
						icon: IconName.Schema,
						label: 'Schema',
						value: detail?.schema_name ?? crumbOf(item, 'Schema')?.name ?? '—',
					},
					{
						icon: IconName.Database,
						label: 'Database',
						value: detail?.database_name ?? databaseName ?? '—',
					},
					{
						icon: IconName.Column,
						label: 'Columns',
						value: detail?.columns_count ?? fields.length,
					},
				]}
			/>
			<InfoCard
				loading={table.isLoading || links.isLoading}
				icon={IconName.Info}
				title="Statistics"
				rows={[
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
				icon={IconName.Terms}
				title="Related Terms"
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
			// The columns route caps `limit` at COLUMN_PAGE_SIZE, so page until the column turns up.
			for (let skip = 0; ; skip += COLUMN_PAGE_SIZE) {
				const res = await datasources.getColumnsForTable(tableId, {
					skip,
					limit: COLUMN_PAGE_SIZE,
				});
				failIfError(res);
				const rows = res.data ?? [];
				const found = rows.find((row) => row.id === item.id);
				if (found != null) return found;
				if (rows.length < COLUMN_PAGE_SIZE || skip + rows.length >= (res.total ?? 0))
					return null;
			}
		},
		enabled: tableId != null,
		staleTime: STALE,
	});
	const links = useQuery({
		queryKey: ['quick-view', 'column-links', item.id] as const,
		queryFn: async () => unwrap(await explorationApi.getColumnExplorationDetails(item.id)),
		staleTime: STALE,
	});
	const schemaId = crumbOf(item, 'Schema')?.id ?? null;
	const databaseName = crumbOf(item, 'Database')?.name;
	const owners = useQuery(ownerQueries.all());
	const table = useQuery({
		queryKey: ['quick-view', 'column-table', tableId] as const,
		queryFn: async () => {
			if (schemaId == null) return null;
			const res = await datasources.getTablesForSchema(schemaId, { databaseName });
			failIfError(res);
			return res.data?.find((row) => row.id === tableId) ?? null;
		},
		enabled: schemaId != null,
		staleTime: STALE,
	});
	const detail = column.data;
	const attribute = links.data?.column_attribute ?? null;
	return (
		<>
			<DescriptionCard text={detail?.description ?? item.description} />
			<ChipsCard
				loading={column.isLoading}
				icon={IconName.SampleValues}
				title="Sample Values"
				chips={(detail?.sample_values ?? []).map((value) => ({
					id: value,
					name: value,
				}))}
			/>
			<OwnerCard
				title="Table Owner"
				ownerId={table.data?.owner_id}
				owners={owners.data}
				loading={table.isLoading || owners.isLoading}
			/>
			<TagsCard tags={detail?.tags ?? []} loading={column.isLoading} />
			<InfoCard
				loading={column.isLoading}
				icon={IconName.Info}
				title="Information"
				rows={[
					{
						icon: IconName.Column,
						label: 'Column',
						value: detail?.column_name ?? item.name ?? '—',
					},
					{
						icon: IconName.Info,
						label: 'Data Type',
						value: detail?.data_type?.trim() ? detail.data_type : '—',
					},
					{
						icon: IconName.Table,
						label: 'Table',
						value: detail?.table_name ?? crumbOf(item, 'Table')?.name ?? '—',
					},
					{
						icon: IconName.Description,
						label: 'Position',
						value: detail?.ordinal_position ?? '—',
					},
				]}
			/>
			<InfoCard
				loading={links.isLoading}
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
			const res = await tagsApi.getTargets(item.id, { limit: TAG_TARGET_PREVIEW });
			failIfError(res);
			const rows = res.data ?? [];
			return { rows, total: Math.max(res.total ?? 0, rows.length) };
		},
		staleTime: STALE,
	});
	const detail = tag.data;
	const targetTotal = targets.data?.total ?? 0;
	const fields: FieldRow[] = (targets.data?.rows ?? []).map((target) => ({
		id: `${target.type}:${target.id}`,
		type: TAG_TYPE_LABEL[target.type] ?? target.type,
		icon: TAG_TYPE_ICON[target.type],
		name: target.path ?? target.name,
	}));
	return (
		<>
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
				date={detail?.modified === detail?.created ? undefined : detail?.modified}
				loading={tag.isLoading}
			/>
			<FieldsCard
				title={
					targets.isLoading
						? 'Fields'
						: targetTotal > fields.length
							? `Fields (${fields.length} of ${targetTotal})`
							: `Fields (${fields.length})`
				}
				rows={fields}
				showTags={false}
				loading={targets.isLoading}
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
			failIfError(res);
			return res.data?.find((row) => row.id === item.id) ?? null;
		},
		staleTime: STALE,
	});
	const detail = database.data;
	return (
		<>
			<DescriptionCard
				text={detail?.description ?? item.description}
				loading={database.isLoading && !item.description}
			/>
			<OwnerCard
				title="Database Owner"
				ownerId={detail?.owner_id}
				owners={owners.data}
				loading={database.isLoading || owners.isLoading}
			/>
			<ValueCard
				icon={IconName.Schema}
				title="Schemas"
				value={detail?.num_of_schemas}
				loading={database.isLoading}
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

/** A schema: its description, owner, tags, table count and when it was added. */
export const SchemaBody = ({ item }: { item: GlobalSearchItem }) => {
	const owners = useQuery(ownerQueries.all());
	const databaseId = crumbOf(item, 'Database')?.id ?? null;
	const schema = useQuery({
		queryKey: ['quick-view', 'schema', item.id] as const,
		queryFn: async () => {
			if (databaseId == null) return null;
			const res = await datasources.getSchemasForDatabase(databaseId);
			failIfError(res);
			return res.data?.find((row) => row.id === item.id) ?? null;
		},
		enabled: databaseId != null,
		staleTime: STALE,
	});
	const detail = schema.data;
	return (
		<>
			<DescriptionCard
				text={detail?.description ?? item.description}
				loading={schema.isLoading && !item.description}
			/>
			<OwnerCard
				title="Schema Owner"
				ownerId={detail?.owner_id}
				owners={owners.data}
				loading={schema.isLoading || owners.isLoading}
			/>
			<TagsCard tags={detail?.tags ?? []} loading={schema.isLoading} />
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
