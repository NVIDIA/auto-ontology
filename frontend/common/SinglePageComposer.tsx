// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { TextInput, Textarea } from '@/common/Input';
import {
	forwardRef,
	useEffect,
	useRef,
	useState,
	useCallback,
	useMemo,
	type ReactNode,
} from 'react';
import { useQuery } from '@tanstack/react-query';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { TOOLBAR_BUTTON } from '@/common/SortMenu';
import { Spinner } from '@/common/Spinner';
import type { Breadcrumb } from '@/types/breadcrumbs';
import { ComposerColumnType, ComposerSectionKind } from '@/enums/datasources';
import {
	isComposerSection,
	type ComposerSection,
	type ComposerEntityTagsSection,
	type ComposerOwnerOption,
	type ComposerOwnerSection,
	type ComposerTagChip,
	type ComposerZonesSection,
	type ComposerEntitiesSection,
	type ComposerRelatedTermsSection,
	type ComposerDataTableSection,
	type ComposerCertification,
	type TextCardItem,
} from '@/types/composer-section';
import { CertificationStatus } from '@/enums/certification';
import { fieldStatus } from '@/lib/certification';
import { CertificationBadge } from '@/common/CertificationBadge';
import { CertificationSelect } from '@/common/CertificationSelect';
import { EmptyState } from '@/common/EmptyState';
import { Icon, IconName } from '@/common/icons';
import { TagInput } from '@/common/TagInput';
import { TagOverflow } from '@/common/TagOverflow';
import { Table } from '@/common/Table';
import { Text, TOOLTIP_CLASS } from '@/common/Text';
import { Tooltip } from '@nvidia/foundations-react-core';
import { SqlCodeCard } from '@/common/SqlCodeCard';
import { catalogPathFromFocusId } from '@/lib/data/data-catalog-path';
import { columnTypeIcon } from '@/lib/data/column-type-icon';
import { datasources } from '@/api/datasources';
import type { NodePatch } from '@/api/types';
import type { TermZone } from '@/types/terms';
import { OwnerLabel } from '@/common/OwnerLabel';
import { OwnersSelect } from '@/common/OwnersSelect';
import { ownerChoices } from '@/lib/owners';
import { ownerQueries } from '@/lib/queries/owners';
import type { Owner } from '@/types/owners';
import {
	CatalogPanelContext,
	CatalogTagCreationContext,
	SidePanel,
	type SidePanelBulk,
} from '@/common/SidePanel';
import { Toast } from '@/common/Toast';
import { SortMenu } from '@/common/SortMenu';
import { CertifyAllMenu } from '@/common/CertifyAllMenu';
import type { SortDirection } from '@/types/sortMenu';
import { Tag } from '@/common/Tag';
import { PopoverMenu } from '@/common/PopoverMenu';
import { Button } from '@/common/Button';
import { Size, ButtonTheme } from '@/enums/button';
import { TextVariant } from '@/enums/text';
import { ToastVariant } from '@/enums/toast';
import { Hint } from '@/common/Hint';

export type ComposerEditValue = string | string[];

export const LabelList = ({ values }: { values: string[] }) => {
	const nonEmptyValues = values.filter((v) => v.trim() !== '');
	if (nonEmptyValues.length === 0) return <span className="text-disabled">None</span>;
	return (
		<ul className="flex flex-wrap gap-1">
			{nonEmptyValues.map((v, i) => (
				<li key={`${v}-${i}`}>
					<Tag label={v} />
				</li>
			))}
		</ul>
	);
};

export const ZonesRow = ({ zones }: { zones: TermZone[] }) => (
	<div className="mt-2 flex flex-wrap items-center gap-1.5">
		<span className="text-xs text-secondary">Zones:</span>
		{zones.length > 0 ? (
			zones.map((zone) => (
				<Tag key={zone.id} label={zone.name} color={zone.color} muted={!zone.enabled} />
			))
		) : (
			<span className="text-xs text-secondary">-</span>
		)}
	</div>
);

export type ComposerPageHeader = {
	/** Rendered as the page title. Every composed page names the entity it shows. */
	title: string;
	icon?: IconName;
	/** Catalog node the default save path patches. Without it the Edit button stays hidden. */
	entityId?: string;
	titleEditable?: boolean;
	certification?: ComposerCertification;
	/**
	 * Rolled-up status for the whole entity, shown as a read-only pill beside
	 * the title. Unlike `certification`, which edits one field's flag, this is
	 * the aggregate the server computes over the entity and its children.
	 */
	status?: CertificationStatus;
	pdfProps?: {
		pageName?: string;
		handleIsPDF?: (isPDF: boolean) => void;
	};
};

export type SinglePageComposerProps = {
	sections: unknown[];
	header: {
		header: ComposerPageHeader;
		errorBanner?: unknown;
	};
	leftPanel?: { bulks: SidePanelBulk[]; width: string; slot?: ReactNode };
	rightPanel?: { bulks: SidePanelBulk[]; width: string; slot?: ReactNode };
	pdfProps?: {
		isPDFView: boolean;
		headerProps: Record<string, unknown>;
	};
	entityUpdatingProperties?: Record<string, string | string[]>;
	isEditingMode?: boolean;
	/** Saves pending field edits. Overrides the default `datasources.updateNode` path used for catalog nodes. */
	onPatchEdits?: (
		edits: Record<string, ComposerEditValue>,
	) => Promise<{ error?: boolean; message?: string }>;
	/** Called after Save succeeds, or when Save has nothing to persist. */
	onSave?: (edits: Record<string, ComposerEditValue>) => void;
	onCancel?: () => void;
	onDataTableRowClick?: (sectionId: string, rowId: string) => void;
	onEditSql?: (sectionId: string, sql: string) => void;
	/**
	 * Called when a certification dropdown changes. `id` is `'name'` for the
	 * title/header field or the section id (e.g. `'description'`) for a text card.
	 * When provided (and in edit mode), certification fields render an editable
	 * dropdown instead of a read-only badge. A returned promise drives the
	 * dropdown's saving spinner.
	 */
	onCertificationChange?: (
		id: string,
		certified: boolean,
	) => void | boolean | Promise<void | boolean>;
	/**
	 * Called when a certification dropdown inside a DATA_TABLE row changes.
	 * `rowId` is the row's `rowIdKey` value. A returned promise drives the
	 * dropdown's saving spinner.
	 *
	 * Without `canCertifyDataTableRow`, the dropdown is shown in edit mode.
	 * With it, the row's own owner decides, including while the page is not
	 * being edited, except on a catalog page (`catalogStyle`), where the
	 * dropdown is an edit-mode control as in the design: the callback then
	 * decides per row, but only once the page is being edited.
	 */
	onDataTableCertificationChange?: (
		sectionId: string,
		rowId: string,
		certified: boolean,
	) => void | boolean | Promise<void | boolean>;
	/**
	 * Whether this row's certification dropdown is offered. `ownerId` is the
	 * row's `owner_id`, or null when that cell is empty.
	 */
	canCertifyDataTableRow?: (sectionId: string, rowId: string, ownerId: string | null) => boolean;
	/** Returns an AI-suggested body for a `suggestable` text-card section, or null when none is available. */
	onSuggestDescription?: (sectionId: string) => Promise<string | null>;
	inlineSaveSectionId?: string;
	hideEditToolbar?: boolean;
	headerActions?: ReactNode;
	/**
	 * Draws the page the way the design's catalog (Data tab) pages are drawn: a
	 * grey canvas with compact cards, each with a ruled title row.
	 */
	catalogStyle?: boolean;
	/** Adds the bordered back button ahead of the title, as on a tag's page. */
	back?: { href: string; label: string };
};

/** The design's catalog card: a 32px title row over a 1px rule, then the body. */
const CatalogCard = ({
	id,
	title,
	icon,
	info,
	trailing,
	children,
}: {
	id?: string;
	title: string;
	icon?: IconName;
	/** Explains the card: an Info icon beside the title shows this in a tooltip on hover or focus. */
	info?: string;
	trailing?: ReactNode;
	children: ReactNode;
}) => (
	<section
		id={id}
		// No overflow clipping: tooltips inside the card (a certification badge near the edge) must
		// be able to extend past it.
		className="rounded-lg border border-divider bg-surface-default  "
	>
		<div className="flex h-8 items-center gap-1 border-b border-divider px-2 py-1 ">
			{icon ? <Icon name={icon} className="h-6 w-6 shrink-0 text-body" /> : null}
			<h2 className="min-w-0 truncate text-sm font-semibold text-body">{title}</h2>
			{info ? (
				<Tooltip slotContent={info} side="bottom" align="start" className={TOOLTIP_CLASS}>
					<button
						type="button"
						aria-label={`About ${title}`}
						className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded text-body transition-colors hover:bg-action-light-hover hover:text-action-text"
					>
						<Icon name={IconName.Info} className="h-6 w-6" />
					</button>
				</Tooltip>
			) : null}
			<span className="flex-1" />
			{trailing}
		</div>
		{children}
	</section>
);

/**
 * "AO-IL Status Ribbon": the entity's certification beside its title, one
 * variant per state, each with its own label and its light and dark colours.
 */
const RIBBON: Record<CertificationStatus, { label: string; tone: string }> = {
	[CertificationStatus.Certified]: {
		label: 'Certified',
		tone: 'bg-success-bg text-success',
	},
	[CertificationStatus.Partial]: {
		label: 'Partially Certified',
		tone: 'bg-warning-bg text-warning',
	},
	[CertificationStatus.Pending]: {
		label: 'Pending Certification',
		tone: 'bg-link-hover-bg text-link-hover',
	},
};

const StatusRibbon = ({ status }: { status: CertificationStatus }) => (
	<span
		className={`inline-flex h-9 shrink-0 items-center gap-1 rounded-lg pr-2 pl-1 text-sm font-semibold ${RIBBON[status].tone}`}
	>
		<CertificationBadge status={status} iconOnly decorative />
		{RIBBON[status].label}
	</span>
);

/**
 * A catalog data table with the design's sort control in its title row. Every
 * column but the tag pills can be sorted on; it starts on the name, ascending.
 */
const SortableCatalogTable = ({
	section,
	build,
	onCertifyAll,
}: {
	section: ComposerDataTableSection;
	build: (rows: ComposerDataTableSection['rows']) => ReactNode;
	/** When set, the title row offers Certify All / Pending Approval All beside Sort. */
	onCertifyAll?: (certified: boolean) => void | Promise<void>;
}) => {
	const options = section.columns
		.filter(
			(col) =>
				col.type !== ComposerColumnType.TAGS &&
				(section.sortKeys == null || section.sortKeys.includes(col.key)),
		)
		.map((col) => ({ key: col.key, label: col.label }));
	// The name is the natural first order; a table without one starts on its first column.
	const [sortBy, setSortBy] = useState(
		(options.find((option) => option.key === 'name') ?? options[0])?.key ?? '',
	);
	const [direction, setDirection] = useState<SortDirection>('asc');
	// A type column is read as its icon: rows with the same icon sit together, and
	// within one the SQL names (`bigint`, `integer`) keep their own order.
	const typeColumn =
		section.columns.find((col) => col.key === sortBy)?.type === ComposerColumnType.DATA_TYPE;
	const sortValue = (value: string | string[] | undefined): string => {
		const text = String(value ?? '');
		return typeColumn ? `${columnTypeIcon(text)}|${text}` : text;
	};
	const rows =
		sortBy === ''
			? section.rows
			: [...section.rows].sort((a, b) => {
					const order = sortValue(a[sortBy]).localeCompare(
						sortValue(b[sortBy]),
						undefined,
						{
							numeric: true,
							sensitivity: 'base',
						},
					);
					return direction === 'asc' ? order : -order;
				});
	return (
		<CatalogCard
			title={section.title}
			icon={section.icon ?? IconName.Column}
			// Nothing to sort or certify in an empty table.
			trailing={
				section.rows.length === 0 ? undefined : (
					<div className="flex items-center gap-1">
						{onCertifyAll != null ? <CertifyAllMenu onApply={onCertifyAll} /> : null}
						<SortMenu
							options={options}
							sortBy={sortBy}
							direction={direction}
							onChange={(nextSortBy, nextDirection) => {
								setSortBy(nextSortBy);
								setDirection(nextDirection);
							}}
						/>
					</div>
				)
			}
		>
			{build(rows)}
		</CatalogCard>
	);
};

/**
 * The catalog page's Certification card with one cell per certifiable part. Each cell is an
 * icon-only badge; in edit mode a cell that names an id is the Certified / Pending Approval dropdown, unless it
 * is partly certified: that is a state no choice sets, so it stays a badge outside the dropdown.
 */
const CertificationCellsCard = ({
	cells,
	editing,
	onChange,
}: {
	cells: NonNullable<ComposerCertification['cells']>;
	editing: boolean;
	onChange?: (id: string, certified: boolean) => void | boolean | Promise<void | boolean>;
}) => (
	<CatalogCard title="Certification" icon={IconName.CertificationMark}>
		<ul className="grid auto-cols-fr grid-flow-col divide-x divide-divider">
			{cells.map((cell) => (
				<li
					key={cell.label}
					className="flex min-w-0 items-center justify-between gap-2 p-3 text-sm text-body"
				>
					<span className="flex min-w-0 items-center gap-1">
						<Icon name={cell.icon} className="h-6 w-6 shrink-0" />
						<span className="truncate">{cell.label}</span>
					</span>
					{editing &&
					onChange != null &&
					cell.id != null &&
					cell.status !== CertificationStatus.Partial ? (
						<CertificationSelect
							certified={cell.status === CertificationStatus.Certified}
							onChange={(next) => onChange(cell.id as string, next)}
						/>
					) : (
						<CertificationBadge status={cell.status} iconOnly />
					)}
				</li>
			))}
		</ul>
	</CatalogCard>
);

/**
 * "Entities (n)" / "Related Terms (n)" in the catalog side column: a titled card of green chips
 * that open the entity or term.
 */
const SideChipsCard = ({
	section,
	onTermClick,
	onEntityClick,
}: {
	section: ComposerEntitiesSection | ComposerRelatedTermsSection;
	onTermClick: (termId: string) => void;
	onEntityClick: (focusId: string) => void;
}) => {
	const chips =
		section.type === ComposerSectionKind.ENTITY_CHIPS
			? section.entities.map((entity) => ({
					id: entity.id,
					name: entity.name,
					onClick: () => onEntityClick(entity.focusId),
				}))
			: section.terms.map((term) => ({
					id: term.id,
					name: term.name,
					onClick: () => onTermClick(term.id),
				}));
	return (
		<CatalogCard
			title={`${section.title} (${chips.length})`}
			icon={
				section.type === ComposerSectionKind.ENTITY_CHIPS
					? IconName.BiElements
					: IconName.Connection
			}
		>
			<ul className="flex flex-wrap gap-2 p-3">
				{chips.length === 0 ? (
					<li className="flex h-6 items-center text-sm text-disabled">None</li>
				) : (
					chips.map((chip) => (
						<li key={chip.id} className="max-w-full">
							<Tag label={chip.name} tagId={chip.id} onClick={chip.onClick} />
						</li>
					))
				)}
			</ul>
		</CatalogCard>
	);
};

const isSideChips = (
	section: unknown,
): section is ComposerEntitiesSection | ComposerRelatedTermsSection =>
	isComposerSection(section) &&
	(section.type === ComposerSectionKind.ENTITY_CHIPS ||
		section.type === ComposerSectionKind.RELATED_TERMS_CHIPS) &&
	section.side === 'right';

function composerSectionHeading(section: ComposerSection): string {
	switch (section.type) {
		case ComposerSectionKind.LOADING_PANEL:
			return section.message;
		case ComposerSectionKind.ZONES_CHIPS:
			return `${section.title} (${section.zones.length})`;
		case ComposerSectionKind.RELATED_TERMS_CHIPS:
			return `${section.title} (${section.terms.length})`;
		case ComposerSectionKind.ENTITY_TAGS:
			return `${section.title} (${section.tags.length})`;
		case ComposerSectionKind.OWNER:
			return section.title;
		default:
			return section.title;
	}
}

const DescriptionSuggestion = ({
	onSuggest,
	onApply,
	catalog = false,
}: {
	onSuggest: () => Promise<string | null>;
	onApply: (suggestion: string) => void;
	/** Draws the design's "AO-IL AI / Description" block: full width, under the field. */
	catalog?: boolean;
}) => {
	const [suggestion, setSuggestion] = useState<string | null>(null);
	const [loading, setLoading] = useState(true);
	const [error, setError] = useState<string | null>(null);
	const onSuggestRef = useRef(onSuggest);

	useEffect(() => {
		onSuggestRef.current = onSuggest;
	}, [onSuggest]);

	// Fetch exactly once per mount — this component only exists while the
	// description card is in edit mode, so mounting *is* "entering edit mode".
	// `loading`/`error` already start at their correct values above, so no
	// setState is needed before the async call resolves.
	useEffect(() => {
		let cancelled = false;
		onSuggestRef
			.current()
			.then((result) => {
				if (cancelled) return;
				if (result == null || result.trim() === '') {
					setError('No suggestion available');
					return;
				}
				setSuggestion(result);
			})
			.catch(() => {
				if (!cancelled) setError('Failed to generate a suggestion');
			})
			.finally(() => {
				if (!cancelled) setLoading(false);
			});
		return () => {
			cancelled = true;
		};
	}, []);

	if (!loading && suggestion == null && error == null) return null;

	if (catalog) {
		return (
			<div className="border-t border-divider ">
				<div className="flex items-center justify-between gap-2 border-b border-divider px-2 py-[5px] ">
					<div className="flex items-center gap-1">
						{/* Plain <img>: a static, fixed-size design icon that needs no optimization. */}
						{/* eslint-disable-next-line @next/next/no-img-element */}
						<img
							src="/header/nvidia-eye.svg"
							alt=""
							aria-hidden
							width={24}
							height={16}
						/>
						<h3 className="text-sm font-semibold text-body">Description Suggestion</h3>
					</div>
					<div className="flex items-center gap-1">
						{suggestion != null ? (
							<>
								<button
									type="button"
									aria-label="Copy suggestion"
									onClick={() => void navigator.clipboard?.writeText(suggestion)}
									className="inline-flex h-6 w-6 items-center justify-center rounded text-body transition-colors hover:bg-action-light-hover hover:text-action-text"
								>
									<Icon name={IconName.Copy} className="h-6 w-6" />
								</button>
								<Button
									theme={ButtonTheme.Outline}
									size={Size.SMALL}
									onClick={() => onApply(suggestion)}
								>
									Apply as Description
								</Button>
							</>
						) : null}
					</div>
				</div>
				<div className="px-3 py-2 text-sm text-body">
					{loading ? (
						<span className="flex items-center gap-2 text-secondary">
							<Spinner aria-label="Generating suggestion" className="h-3.5 w-3.5" />
							Generating suggestion…
						</span>
					) : suggestion != null ? (
						suggestion
					) : (
						<span className="text-secondary">{error}</span>
					)}
				</div>
			</div>
		);
	}

	return (
		<div className="mt-3 rounded-lg border border-action/40 bg-action/[0.06] p-4 dark:border-action/30 dark:bg-action-light-hover">
			<div className="flex items-center justify-between gap-3">
				<h3 className="text-xs font-semibold uppercase text-action-fill dark:text-action-text">
					Description Suggestion
				</h3>
				{suggestion != null && (
					<Button
						theme={ButtonTheme.Soft}
						size={Size.SMALL}
						type="button"
						onClick={() => onApply(suggestion)}
					>
						Apply as Description
					</Button>
				)}
			</div>
			<div className="mt-2 text-sm text-body">
				{loading ? (
					<span className="flex items-center gap-2 italic text-action-fill/70 dark:text-action-text/70">
						<Spinner aria-label="Generating suggestion" className="h-3.5 w-3.5" />
						Generating suggestion…
					</span>
				) : suggestion != null ? (
					suggestion
				) : (
					<span className="italic text-action-fill/70 dark:text-action-text/70">
						{error}
					</span>
				)}
			</div>
		</div>
	);
};

const EditableTextCard = ({
	section,
	onChange,
	onSave,
	saving = false,
	autoFocus = false,
	onSuggest,
	certificationSlot,
	catalog = false,
}: {
	catalog?: boolean;
	section: { id: string; title: string; body: string; suggestable?: boolean };
	onChange: (sectionId: string, value: string) => void;
	onSave?: () => void;
	saving?: boolean;
	autoFocus?: boolean;
	onSuggest?: () => Promise<string | null>;
	certificationSlot?: ReactNode;
}) => {
	const textareaRef = useRef<HTMLTextAreaElement>(null);
	const [value, setValue] = useState(section.body);

	useEffect(() => {
		if (autoFocus) textareaRef.current?.focus();
	}, [autoFocus]);

	const handleChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
		setValue(e.target.value);
		onChange(section.id, e.target.value);
	};

	const handleApplySuggestion = (suggestion: string) => {
		setValue(suggestion);
		onChange(section.id, suggestion);
	};

	if (catalog) {
		return (
			<CatalogCard
				id={section.id === 'description' ? 'description-section' : undefined}
				title={section.title}
				icon={IconName.Description}
			>
				{/* "Background/Text Edit" with a dashed "Text/Text Edit" border, full width as in the design; the field inside draws no box of its own. */}
				<div className="rounded-b-[7px] border border-dashed border-[var(--color-text-edit)] bg-[var(--color-surface-text-edit)] p-3 focus-within:ring-1 focus-within:ring-link">
					<Textarea
						ref={textareaRef}
						fieldClassName="block resize-none overflow-hidden border-transparent! bg-transparent! px-0! py-px! leading-5 focus:border-transparent! focus:ring-0!"
						autoGrow
						value={value}
						onChange={handleChange}
						rows={Math.max(1, value.split('\n').length)}
						placeholder="Enter Description Text"
						aria-label={section.title}
					/>
				</div>
				{section.suggestable === true && onSuggest != null && (
					<DescriptionSuggestion
						onSuggest={onSuggest}
						onApply={handleApplySuggestion}
						catalog
					/>
				)}
			</CatalogCard>
		);
	}

	return (
		<div className="rounded-lg border border-action/60 bg-surface-default/90 p-5 ring-1 ring-action/10">
			<div className="flex items-start justify-between gap-3">
				<h2 className="text-sm font-semibold text-heading">{section.title}</h2>
				{certificationSlot}
			</div>
			<Textarea ref={textareaRef} value={value} onChange={handleChange} rows={4} />
			{section.suggestable === true && onSuggest != null && (
				<DescriptionSuggestion onSuggest={onSuggest} onApply={handleApplySuggestion} />
			)}
			{onSave != null && (
				<div className="mt-3 flex justify-end">
					<Button
						theme={ButtonTheme.Primary}
						size={Size.SMALL}
						type="button"
						disabled={saving}
						onClick={onSave}
						iconPosition="left"
					>
						{saving ? (
							<>
								<Spinner aria-label="Saving" className="h-3.5 w-3.5" />
								Saving…
							</>
						) : (
							<>
								<Icon name={IconName.Save} className="h-6 w-6" aria-hidden />
								Save
							</>
						)}
					</Button>
				</div>
			)}
		</div>
	);
};

const EditableTagListCard = ({
	section,
	onChange,
	autoFocus = false,
	catalog = false,
}: {
	catalog?: boolean;
	section: { id: string; title: string; values: string[]; hint?: string };
	onChange: (sectionId: string, value: string[]) => void;
	autoFocus?: boolean;
}) => {
	const [tags, setTags] = useState<string[]>(section.values);

	const handleChange = (next: string[]) => {
		setTags(next);
		onChange(section.id, next);
	};

	if (catalog) {
		return (
			<CatalogCard
				id={section.id === 'sample_values' ? 'sample-values-section' : undefined}
				title={section.title}
				icon={
					section.id === 'sample_values'
						? IconName.SampleValues
						: section.id === 'synonyms'
							? IconName.Alias
							: IconName.Tag
				}
			>
				<div className="rounded-b-[7px] border border-dashed border-[var(--color-text-edit)] bg-[var(--color-surface-text-edit)] p-3 focus-within:ring-1 focus-within:ring-link">
					<TagInput
						catalog
						value={tags}
						onChange={handleChange}
						autoFocus={autoFocus}
						placeholder="Type a Value And Press Enter"
						ariaLabel={section.title}
					/>
				</div>
			</CatalogCard>
		);
	}

	return (
		<div className="rounded-lg border border-action/60 bg-surface-default/90 p-5 ring-1 ring-action/10">
			<h2 className="text-sm font-semibold text-heading">{section.title}</h2>
			<div className="mt-3">
				<TagInput
					value={tags}
					onChange={handleChange}
					autoFocus={autoFocus}
					placeholder="Type a Value And Press Enter"
					ariaLabel={section.title}
				/>
			</div>
			<p className="mt-2 text-xs text-secondary">
				{section.hint ??
					'Press Enter or comma to add. Backspace to remove the last tag. Paste comma-separated values to add many at once.'}
			</p>
		</div>
	);
};

const ReadOnlyTagList = ({
	title,
	values,
	sectionId,
	hint,
}: {
	title: string;
	values: string[];
	sectionId: string;
	/** Shown under the values; used to say why they stayed read-only in edit mode. */
	hint?: string;
}) => {
	const nonEmptyValues = values.filter((v) => v.trim() !== '');
	return (
		<div
			id={sectionId === 'sample_values' ? 'sample-values-section' : undefined}
			className="rounded-lg border border-divider bg-surface-default/90 p-5"
		>
			<h2 className="text-sm font-semibold text-heading">{title}</h2>
			{nonEmptyValues.length === 0 ? (
				<p className="mt-3 flex h-6 items-center text-sm italic text-disabled">None</p>
			) : (
				<ul className="mt-3 flex flex-wrap gap-1.5">
					{nonEmptyValues.map((v, i) => (
						<li key={`${v}-${i}`}>
							<Tag label={v} />
						</li>
					))}
				</ul>
			)}
			{hint ? <p className="mt-3 text-xs text-secondary">{hint}</p> : null}
		</div>
	);
};

const byName = (a: ComposerTagChip, b: ComposerTagChip) =>
	a.name.toLowerCase().localeCompare(b.name.toLowerCase()) || a.id.localeCompare(b.id);

/**
 * The tags an object carries, while editing them.
 *
 * A pending edit like every other: adding and removing chips move a local list
 * and record the object's whole intended set of tag ids, which the Save button
 * flushes with the rest. That is what makes Cancel undo them — nothing has been
 * written yet — and it is why this card is mounted only in edit mode, so
 * leaving edit mode discards the list with the component.
 *
 * Sorted by name, which is the order the server returns them in, so the chips
 * do not rearrange themselves the moment a save is read back.
 */
const EditableEntityTagsCard = ({
	section,
	onChange,
}: {
	section: ComposerEntityTagsSection;
	onChange: (sectionId: string, value: string[]) => void;
}) => {
	const [tags, setTags] = useState<ComposerTagChip[]>(() => [...section.tags].sort(byName));

	const apply = (next: ComposerTagChip[]) => {
		setTags(next);
		onChange(
			section.id,
			next.map((tag) => tag.id),
		);
	};

	const assigned = new Set(tags.map((tag) => tag.id));
	const unassigned = section.options.filter((tag) => !assigned.has(tag.id));

	return (
		<div className="rounded-lg border border-action/60 bg-surface-default/90 p-5 ring-1 ring-action/10">
			<div className="flex items-center justify-between gap-3">
				<h2 className="text-sm font-semibold text-heading">
					{section.title} ({tags.length})
				</h2>
				<PopoverMenu
					items={unassigned.map((tag) => ({
						label: tag.name,
						onClick: () => apply([...tags, tag].sort(byName)),
					}))}
					header={
						unassigned.length === 0 ? (
							<p className="px-3 py-1.5 text-xs text-secondary">
								{section.options.length === 0
									? 'No tags exist yet'
									: 'Every tag is already applied'}
							</p>
						) : undefined
					}
					trigger={({ toggle }) => (
						<Button
							theme={ButtonTheme.Soft}
							size={Size.SMALL}
							type="button"
							onClick={toggle}
							iconPosition="left"
						>
							<Icon name={IconName.Plus} className="h-6 w-6" />
							Add Tag
						</Button>
					)}
				/>
			</div>
			{tags.length === 0 ? (
				<p className="mt-3 text-sm italic text-secondary">—</p>
			) : (
				<ul className="mt-3 flex flex-wrap gap-2">
					{tags.map((tag) => (
						<li key={tag.id}>
							<Tag
								label={tag.name}
								tagId={tag.id}
								onRemove={() => apply(tags.filter((t) => t.id !== tag.id))}
							/>
						</li>
					))}
				</ul>
			)}
		</div>
	);
};

const ownerOption = (owner: Owner): ComposerOwnerOption => ({
	id: owner.id,
	name: owner.name,
	kind: owner.kind,
	color: owner.color,
	image: owner.image,
});

/**
 * The directory the card was built with, replaced by a live read once it
 * arrives. Creating a group invalidates that read, so an open page picks the
 * group up without being rebuilt.
 */
const useLiveOwnerOptions = (section: ComposerOwnerSection): ComposerOwnerOption[] => {
	const { data } = useQuery(ownerQueries.all());
	if (data == null) return section.options;
	const source =
		section.editable === false ? data : ownerChoices(data, section.permission, section.ownerId);
	return source.map(ownerOption);
};

const OwnerSection = ({ section }: { section: ComposerOwnerSection }) => {
	const options = useLiveOwnerOptions(section);
	const owner = options.find((option) => option.id === section.ownerId);
	return (
		<div className="rounded-lg border border-divider bg-surface-default/90 p-5">
			<h2 className="text-sm font-semibold text-heading">{section.title}</h2>
			<div className="mt-3">
				<OwnerLabel owner={owner} />
			</div>
		</div>
	);
};

const EditableOwnerCard = ({
	section,
	onChange,
}: {
	section: ComposerOwnerSection;
	onChange: (sectionId: string, value: string) => void;
}) => {
	const options = useLiveOwnerOptions(section);
	const [ownerId, setOwnerId] = useState(section.ownerId ?? '');
	return (
		<div className="rounded-lg border border-action/60 bg-surface-default/90 p-5 ring-1 ring-action/10">
			<h2 className="text-sm font-semibold text-heading">{section.title}</h2>
			<div className="mt-3">
				<OwnersSelect
					owners={options}
					value={ownerId}
					onChange={(next) => {
						setOwnerId(next);
						onChange(section.id, next);
					}}
				/>
			</div>
		</div>
	);
};

const EntityTagsSection = ({ section }: { section: ComposerEntityTagsSection }) => (
	<div className="rounded-lg border border-divider bg-surface-default/90 p-5">
		<h2 className="text-sm font-semibold text-heading">
			{section.title} ({section.tags.length})
		</h2>
		{section.tags.length === 0 ? (
			<p className="mt-3 text-sm italic text-secondary">—</p>
		) : (
			<ul className="mt-3 flex flex-wrap gap-2">
				{section.tags.map((tag) => (
					<li key={tag.id}>
						<Tag label={tag.name} tagId={tag.id} />
					</li>
				))}
			</ul>
		)}
	</div>
);

const ZonesSection = ({ section }: { section: ComposerZonesSection }) => {
	const displayedZones = section.zones;

	return (
		<div className="rounded-lg border border-divider bg-surface-default/90 p-5">
			<h2 className="text-sm font-semibold text-heading">
				{section.title} ({displayedZones.length})
			</h2>
			{displayedZones.length === 0 ? (
				<p className="mt-3 text-sm italic text-secondary">—</p>
			) : (
				<ul className="mt-3 flex flex-wrap gap-2">
					{displayedZones.map((zone) => (
						<li key={zone.id}>
							<Tag label={zone.name} color={zone.color} muted={!zone.enabled} />
						</li>
					))}
				</ul>
			)}
		</div>
	);
};

const TextCardItemRow = ({ item }: { item: TextCardItem }) => {
	const [confirming, setConfirming] = useState(false);
	const [removing, setRemoving] = useState(false);
	const [error, setError] = useState<string | null>(null);
	const { onRemove } = item;

	const remove = async () => {
		if (onRemove == null) return;
		setRemoving(true);
		const message = await onRemove();
		setRemoving(false);
		setConfirming(false);
		setError(message);
	};

	return (
		<li className="group flex flex-col gap-0.5">
			<div className="flex items-center justify-between gap-2">
				<span className="text-xs font-semibold text-secondary">{item.label}</span>
				{onRemove != null && !confirming ? (
					<button
						type="button"
						aria-label={`Remove note from ${item.label}`}
						title="Remove note from this page"
						onClick={() => setConfirming(true)}
						className="inline-flex h-6 w-6 items-center justify-center rounded text-secondary opacity-0 transition-opacity hover:bg-action-light-hover hover:text-error-text focus:opacity-100 group-hover:opacity-100"
					>
						<Icon name={IconName.Trash} className="h-4 w-4" />
					</button>
				) : null}
			</div>
			{item.href != null ? (
				<Link href={item.href} className="text-action-text hover:underline">
					{item.text}
				</Link>
			) : (
				<p className="whitespace-pre-line text-body">{item.text}</p>
			)}
			{confirming ? (
				<div className="mt-1 flex items-center gap-2">
					<span className="text-xs text-secondary">Remove this note from this page?</span>
					<Button
						theme={ButtonTheme.DangerSubtle}
						size={Size.SMALL}
						type="button"
						disabled={removing}
						onClick={() => void remove()}
					>
						{removing ? 'Removing…' : 'Remove'}
					</Button>
					<Button
						theme={ButtonTheme.SecondaryClear}
						size={Size.SMALL}
						type="button"
						disabled={removing}
						onClick={() => setConfirming(false)}
					>
						Cancel
					</Button>
				</div>
			) : null}
			{error != null ? <p className="text-xs text-error-text">{error}</p> : null}
		</li>
	);
};

const TextCardItems = ({ items, className }: { items: TextCardItem[]; className?: string }) => (
	<ul className={`flex flex-col gap-3 text-sm ${className ?? ''}`}>
		{items.map((item, index) => (
			<TextCardItemRow key={item.id ?? index} item={item} />
		))}
	</ul>
);

function renderComposerSection(
	section: ComposerSection,
	onTermClick?: (termId: string) => void,
	onDataTableRowClick?: (sectionId: string, rowId: string) => void,
	isEditingActive = false,
	onEditSql?: (sectionId: string, sql: string) => void,
	onEntityClick?: (focusId: string) => void,
	onDataTableCertificationChange?: (
		sectionId: string,
		rowId: string,
		certified: boolean,
	) => void | boolean | Promise<void | boolean>,
	canCertifyDataTableRow?: (sectionId: string, rowId: string, ownerId: string | null) => boolean,
	catalog = false,
): ReactNode {
	switch (section.type) {
		case ComposerSectionKind.TEXT_CARD:
			if (catalog) {
				return (
					<div className="flex flex-col gap-6">
						<CatalogCard
							id={section.id === 'description' ? 'description-section' : undefined}
							title={section.title}
							icon={IconName.Description}
						>
							{section.items ? (
								<TextCardItems items={section.items} className="p-3" />
							) : section.body.trim() === '' ? (
								// "AO-IL Placeholder / Empty State": the description's own illustration over a line of text.
								<div className="flex flex-col items-center gap-0.5 px-3 py-4 text-sm text-secondary">
									{/* Plain <img>s: static, fixed-size design illustrations. */}
									{/* eslint-disable-next-line @next/next/no-img-element */}
									<img
										src="/empty-state/description-light.svg"
										alt=""
										aria-hidden
										width={40}
										height={32}
										className="dark:hidden"
									/>
									{/* eslint-disable-next-line @next/next/no-img-element */}
									<img
										src="/empty-state/description-dark.svg"
										alt=""
										aria-hidden
										width={40}
										height={32}
										className="hidden dark:block"
									/>
									<p>Enter Description Text</p>
								</div>
							) : (
								<p className="p-3 text-sm text-body">{section.body}</p>
							)}
						</CatalogCard>
						{section.certification?.cells ? (
							<CertificationCellsCard
								cells={section.certification.cells}
								editing={false}
							/>
						) : null}
						{section.certification?.entity ? (
							<CatalogCard title="Certification" icon={IconName.CertificationMark}>
								<div className="flex items-center justify-between gap-4 p-3 text-sm text-body">
									<span className="flex items-center gap-1">
										<Icon
											name={section.certification.entity.icon}
											className="h-6 w-6 shrink-0"
										/>
										{section.certification.entity.label}
									</span>
									<CertificationBadge
										status={fieldStatus(section.certification.certified)}
										iconOnly
									/>
								</div>
							</CatalogCard>
						) : null}
					</div>
				);
			}
			return (
				<div
					id={section.id === 'description' ? 'description-section' : undefined}
					className="space-y-3 rounded-lg border border-divider bg-surface-default/90 p-5"
				>
					<div className="flex items-start justify-between gap-3">
						<h2 className="text-sm font-semibold text-heading">{section.title}</h2>
						{section.certification ? (
							<CertificationBadge
								status={fieldStatus(section.certification.certified)}
								iconOnly
							/>
						) : null}
					</div>
					{section.items ? (
						<TextCardItems items={section.items} />
					) : (
						<Text as="p" text={section.body} lines={3} variant={TextVariant.Body} />
					)}
				</div>
			);
		case ComposerSectionKind.TAG_LIST:
			if (catalog) {
				const values = section.values.filter((v) => v.trim() !== '');
				return (
					<CatalogCard
						id={section.id === 'sample_values' ? 'sample-values-section' : undefined}
						title={section.title}
						icon={
							section.id === 'sample_values'
								? IconName.SampleValues
								: section.id === 'synonyms'
									? IconName.Alias
									: IconName.Tag
						}
						info={section.editable !== true ? section.hint : undefined}
					>
						<div className="px-2 py-1.5 text-sm text-body">
							{values.length === 0 ? (
								<span className="flex h-6 items-center text-disabled">None</span>
							) : (
								<ul className="flex flex-wrap gap-1">
									{values.map((v, i) => (
										<li
											key={`${v}-${i}`}
											className="max-w-full min-w-0 rounded-lg bg-action-light-hover px-2 py-0.5 text-action-text"
										>
											<Text text={v} />
										</li>
									))}
								</ul>
							)}
						</div>
					</CatalogCard>
				);
			}
			return (
				<ReadOnlyTagList
					title={section.title}
					values={section.values}
					sectionId={section.id}
					// A section that stays read-only through an edit owes the user a
					// reason; an editable one shows its hint on the input instead.
					hint={isEditingActive && section.editable !== true ? section.hint : undefined}
				/>
			);
		case ComposerSectionKind.INFO_GRID:
			if (catalog) {
				return (
					<CatalogCard title={section.title} icon={IconName.Info}>
						<dl className="grid grid-cols-1 sm:grid-cols-2">
							{section.items.map((item) => (
								<div
									key={item.label}
									className="flex min-h-12 items-center justify-between gap-4 border-b border-divider p-3 text-sm text-body sm:odd:border-r sm:[&:nth-last-child(-n+2)]:border-b-0 [&:last-child]:border-b-0 "
								>
									<dt className="flex shrink-0 items-center gap-1">
										{item.icon ? (
											<Icon name={item.icon} className="h-6 w-6 shrink-0" />
										) : null}
										{item.label}
									</dt>
									<dd className="min-w-0 truncate text-right">{item.value}</dd>
								</div>
							))}
						</dl>
					</CatalogCard>
				);
			}
			return (
				<div className="rounded-lg border border-divider bg-surface-default/90 p-5">
					<h2 className="text-sm font-semibold text-heading">{section.title}</h2>
					<dl className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
						{section.items.map((item) => (
							<div
								key={item.label}
								className="rounded-lg border border-divider bg-surface-header p-3.5"
							>
								<dt className="text-xs font-semibold uppercase text-secondary">
									{item.label}
								</dt>
								<dd className="mt-1.5 text-sm text-heading">{item.value}</dd>
							</div>
						))}
					</dl>
				</div>
			);
		case ComposerSectionKind.DATA_TABLE: {
			const isClickable =
				section.rowIdKey != null && onDataTableRowClick != null && section.rowIdKey !== '';
			const buildTable = (rows: ComposerDataTableSection['rows']) => (
				<Table
					className={catalog ? undefined : 'mt-4'}
					embedded={catalog}
					layout={section.layout ?? 'auto'}
					columns={section.columns.map((col) => {
						const textColumn =
							col.type == null || col.type === ComposerColumnType.TEXT
								? col
								: undefined;
						// On a catalog page every column but Name hugs its content, and Name
						// takes the rest.
						// A table with tags gives the rest to them, so the tags are the ones that
						// give way; one with a truncating text column (a description) gives it to
						// that column, and Name keeps its own width. Any other table gives it to Name.
						const tagsTakeRest = section.columns.some(
							(c) => c.type === ComposerColumnType.TAGS,
						);
						const textTakesRest =
							!tagsTakeRest &&
							section.columns.some(
								(c) =>
									(c.type == null || c.type === ComposerColumnType.TEXT) &&
									c.truncate === true,
							);
						const takesRest = tagsTakeRest
							? col.type === ComposerColumnType.TAGS
							: textTakesRest
								? textColumn?.truncate === true
								: col.key === 'name';
						const keepsWidth = textTakesRest && col.key === 'name';
						const hugs = catalog && !takesRest && !keepsWidth;
						return {
							key: col.key,
							header: col.label,
							// Name takes the width the others leave and is always shown in full.
							width: hugs ? 'w-px' : catalog && takesRest ? 'w-full' : col.width,
							nowrap: catalog ? true : undefined,
							className:
								catalog && takesRest && (tagsTakeRest || textTakesRest)
									? 'max-w-0'
									: undefined,
							truncate: textColumn?.truncate,
							maxWidthClass: textColumn?.maxWidthClass,
							cell: (row: Record<string, string | string[]>) => {
								const value = row[col.key];
								if (col.type === ComposerColumnType.TAGS) {
									const tagValues = Array.isArray(value)
										? value.filter((v) => v.trim() !== '')
										: [];
									if (catalog && tagValues.length === 0) {
										// The design's disabled text colour: there is nothing to show.
										return <span className="text-disabled">None</span>;
									}
									if (catalog) {
										// One line: the tags that fit, then "…" with the rest in a tooltip.
										return <TagOverflow tags={tagValues} />;
									}
									return <LabelList values={tagValues} />;
								}
								if (col.type === ComposerColumnType.DATA_TYPE) {
									const typeName = typeof value === 'string' ? value : '';
									return (
										// The type stays as text beside its icon, so keyboard users can read it too.
										<Hint text={typeName}>
											<span className="flex min-w-0 items-center gap-1">
												<Icon
													name={columnTypeIcon(typeName)}
													className="h-6 w-6 shrink-0"
												/>
												<span className="truncate">
													{typeName || 'Unknown type'}
												</span>
											</span>
										</Hint>
									);
								}
								if (col.type === ComposerColumnType.CERTIFICATION) {
									const status =
										typeof value === 'string'
											? (value as CertificationStatus)
											: CertificationStatus.Pending;
									const rowId = section.rowIdKey
										? row[section.rowIdKey]
										: undefined;
									const storedOwnerId =
										typeof row.owner_id === 'string' && row.owner_id !== ''
											? row.owner_id
											: null;
									const rowIdText = typeof rowId === 'string' ? rowId : '';
									// On a catalog page the dropdown is an edit-mode control.
									const mayCertify =
										(!catalog || isEditingActive) &&
										(canCertifyDataTableRow != null
											? canCertifyDataTableRow(
													section.id,
													rowIdText,
													storedOwnerId,
												)
											: isEditingActive);
									const control =
										mayCertify &&
										onDataTableCertificationChange != null &&
										rowIdText !== '' ? (
											// Stop propagation so toggling certification
											// never triggers the row's navigation click.
											<span
												role="presentation"
												// A flex box, not an inline span: its line box would make the cell taller than its row.
												className="inline-flex items-center"
												onClick={(e) => e.stopPropagation()}
											>
												<CertificationSelect
													certified={
														status === CertificationStatus.Certified
													}
													onChange={(next) =>
														onDataTableCertificationChange(
															section.id,
															rowIdText,
															next,
														)
													}
												/>
											</span>
										) : (
											// A clickable row is one tab stop, and
											// the badge's name folds into it, so the
											// badge does not take focus of its own.
											<CertificationBadge
												status={status}
												iconOnly
												focusable={!isClickable}
											/>
										);
									return control;
								}
								const text = typeof value === 'string' ? value : '';
								return text || '—';
							},
						};
					})}
					rows={rows}
					rowKey={(row, index) => {
						const rowId = section.rowIdKey ? row[section.rowIdKey] : undefined;
						return isClickable && typeof rowId === 'string' ? rowId : String(index);
					}}
					onRowClick={
						isClickable && section.rowIdKey
							? (row) => {
									const rowId = row[section.rowIdKey as string];
									if (rowId) {
										onDataTableRowClick(section.id, rowId as string);
									}
								}
							: undefined
					}
					emptyMessage={section.emptyMessage}
				/>
			);
			if (catalog) {
				// Bulk certification covers the rows whose own dropdown is offered, and
				// skips those already in the chosen state.
				const certificationColumn = section.columns.find(
					(col) => col.type === ComposerColumnType.CERTIFICATION,
				);
				const certifyAll =
					certificationColumn != null &&
					onDataTableCertificationChange != null &&
					section.rowIdKey != null &&
					(!catalog || isEditingActive)
						? async (certified: boolean) => {
								const target = certified
									? CertificationStatus.Certified
									: CertificationStatus.Pending;
								let attempted = 0;
								let failed = 0;
								for (const row of section.rows) {
									const rowId = row[section.rowIdKey as string];
									if (typeof rowId !== 'string' || rowId === '') continue;
									const storedOwnerId =
										typeof row.owner_id === 'string' && row.owner_id !== ''
											? row.owner_id
											: null;
									const allowed =
										canCertifyDataTableRow != null
											? canCertifyDataTableRow(
													section.id,
													rowId,
													storedOwnerId,
												)
											: isEditingActive;
									if (!allowed) continue;
									const status = row[
										certificationColumn.key
									] as CertificationStatus;
									if (status === target) continue;
									attempted += 1;
									const saved = await onDataTableCertificationChange(
										section.id,
										rowId,
										certified,
									);
									if (saved === false) failed += 1;
								}
								if (failed > 0) {
									throw new Error(
										`Could not update the certification of ${failed} of ${attempted} rows.`,
									);
								}
							}
						: undefined;
				return (
					<SortableCatalogTable
						section={section}
						build={buildTable}
						onCertifyAll={certifyAll}
					/>
				);
			}
			return (
				<div className="rounded-lg border border-divider bg-surface-default/90 p-5">
					<h2 className="text-sm font-semibold text-heading">{section.title}</h2>
					{buildTable(section.rows)}
				</div>
			);
		}
		case ComposerSectionKind.LOADING_PANEL:
			return (
				<div
					className="flex min-h-[min(50dvh,420px)] flex-col items-center justify-center gap-4 rounded-lg border border-divider bg-surface-default/70 px-8 py-12"
					role="status"
				>
					<Spinner aria-label="Loading" />
					<p className="text-sm font-semibold text-secondary">{section.message}</p>
				</div>
			);
		case ComposerSectionKind.ZONES_CHIPS:
			return <ZonesSection section={section} />;
		case ComposerSectionKind.ENTITY_TAGS:
			return <EntityTagsSection section={section} />;
		case ComposerSectionKind.OWNER:
			return <OwnerSection section={section} />;
		case ComposerSectionKind.RELATED_TERMS_CHIPS:
			return (
				<div className="rounded-lg border border-divider bg-surface-default/90 p-5">
					<h2 className="text-sm font-semibold text-heading">
						{section.title} ({section.terms.length})
					</h2>
					{section.terms.length === 0 ? (
						<p className="mt-3 text-sm italic text-secondary">—</p>
					) : (
						<ul className="mt-3 flex flex-wrap gap-2">
							{section.terms.map((term) => (
								<li key={term.id}>
									<Tag
										label={term.name}
										onClick={
											onTermClick ? () => onTermClick(term.id) : undefined
										}
									/>
								</li>
							))}
						</ul>
					)}
				</div>
			);
		case ComposerSectionKind.ENTITY_CHIPS:
			return (
				<div className="rounded-lg border border-divider bg-surface-default/90 p-5">
					<h2 className="text-sm font-semibold text-heading">
						{section.title} ({section.entities.length})
					</h2>
					{section.entities.length === 0 ? (
						<p className="mt-3 text-sm italic text-secondary">—</p>
					) : (
						<ul className="mt-3 flex flex-wrap gap-2">
							{section.entities.map((entity) => (
								<li key={entity.id}>
									<Tag
										label={entity.name}
										onClick={
											onEntityClick
												? () => onEntityClick(entity.focusId)
												: undefined
										}
									/>
								</li>
							))}
						</ul>
					)}
				</div>
			);
		case ComposerSectionKind.SQL_BLOCK:
			return (
				<div>
					{isEditingActive && section.editable === true && (
						<div className="mb-2 flex justify-end">
							<div className="flex shrink-0 items-center gap-1">
								<Button
									theme={ButtonTheme.Icon}
									size={Size.SMALL}
									iconOnly
									type="button"
									onClick={() => {
										if (onEditSql) {
											onEditSql(section.id, section.sql);
											return;
										}
										console.log('edit sql section', section.id);
									}}
									aria-label={`Edit ${section.title}`}
									title="Edit"
								>
									<Icon name={IconName.Pencil} className="h-6 w-6" />
								</Button>
							</div>
						</div>
					)}
					{section.sql.trim() !== '' ? (
						// The same "SQL Code" card as the Analyses: a header with the copy and expand buttons.
						<SqlCodeCard code={section.sql} />
					) : (
						<p className="rounded-lg border border-divider bg-surface-default/90 p-5 text-sm italic text-secondary">
							—
						</p>
					)}
				</div>
			);
		default:
			return null;
	}
}

function breadcrumbsFromPdf(headerProps: Record<string, unknown> | undefined): Breadcrumb[] {
	const raw = headerProps?.breadcrumbs;
	if (!Array.isArray(raw)) return [];
	return raw.filter(
		(b): b is Breadcrumb =>
			b !== null && typeof b === 'object' && typeof (b as Breadcrumb).name === 'string',
	);
}

export const SinglePageComposer = forwardRef<HTMLDivElement, SinglePageComposerProps>(
	function SinglePageComposer(props, ref) {
		const {
			sections,
			header,
			leftPanel,
			rightPanel,
			pdfProps,
			entityUpdatingProperties,
			isEditingMode: controlledEditingMode = false,
			onPatchEdits,
			onSave,
			onCancel,
			onDataTableRowClick,
			onEditSql,
			onSuggestDescription,
			onCertificationChange,
			onDataTableCertificationChange,
			canCertifyDataTableRow,
			inlineSaveSectionId,
			hideEditToolbar = false,
			headerActions,
			catalogStyle = false,
			back,
		} = props;
		const router = useRouter();

		const handleTermClick = useCallback(
			(termId: string) => {
				router.push(`/terms?focus=${encodeURIComponent(termId)}`);
			},
			[router],
		);

		const handleEntityClick = useCallback(
			(focusId: string) => {
				router.push(catalogPathFromFocusId(focusId));
			},
			[router],
		);

		const {
			title,
			icon: headerIcon,
			entityId = '',
			certification: headerCertification,
			status: headerStatus,
		} = header.header;
		const titleEditable = header.header.titleEditable === true;
		const shouldAutofocusTitle = titleEditable;
		const pdfPageName = header.header.pdfProps?.pageName;
		const handleIsPDF = header.header.pdfProps?.handleIsPDF;

		// Autofocus goes to a text field, so only the two kinds that have one are
		// candidates for it.
		const firstEditableId =
			sections.find(
				(s): s is ComposerSection =>
					isComposerSection(s) &&
					(s.type === ComposerSectionKind.TEXT_CARD ||
						s.type === ComposerSectionKind.TAG_LIST) &&
					s.editable === true,
			)?.id ?? null;
		// Whether the toolbar offers Edit at all, which a tags section earns too
		// even though there is nothing in it to focus.
		const hasEditableSections =
			firstEditableId !== null ||
			sections.some(
				(s) =>
					isComposerSection(s) &&
					((s.type === ComposerSectionKind.ENTITY_TAGS && s.editable === true) ||
						(s.type === ComposerSectionKind.OWNER && s.editable === true)),
			);
		const [localEditingMode, setLocalEditingMode] = useState(false);
		const [saving, setSaving] = useState(false);
		const [saveError, setSaveError] = useState<string | null>(null);
		const isEditingActive = controlledEditingMode || localEditingMode;

		const renderCertControl = (id: string, cert: ComposerCertification): ReactNode =>
			onCertificationChange && isEditingActive ? (
				<CertificationSelect
					certified={cert.certified}
					showLabel={cert.showLabel}
					onChange={(next) => onCertificationChange(id, next)}
				/>
			) : (
				<CertificationBadge
					status={fieldStatus(cert.certified)}
					iconOnly={cert.showLabel !== true}
				/>
			);

		const titleInputRef = useRef<HTMLInputElement>(null);
		const pendingEditsRef = useRef<Record<string, ComposerEditValue>>({});

		// Tags being made from the side panel, by the edit session that started them. Save waits for
		// the open session's, so a tag cannot finish after the save has read the staged selection.
		// A request left over from a discarded session still updates the tag list.
		const [editSessionState, setEditSessionState] = useState({
			active: isEditingActive,
			id: 0,
		});
		if (editSessionState.active !== isEditingActive) {
			setEditSessionState({ active: isEditingActive, id: editSessionState.id + 1 });
		}
		const editSessionRef = useRef(editSessionState.id);
		useEffect(() => {
			editSessionRef.current = editSessionState.id;
		}, [editSessionState.id]);
		const [creatingBySession, setCreatingBySession] = useState<Record<number, number>>({});
		const holdSave = (creatingBySession[editSessionState.id] ?? 0) > 0;
		const tagCreation = useMemo(
			() => ({
				track: (delta: number, started: number) =>
					setCreatingBySession((held) => ({
						...held,
						[started]: Math.max(0, (held[started] ?? 0) + delta),
					})),
				session: () => editSessionRef.current,
				saving,
			}),
			[saving],
		);

		// Reset the save error when an *externally* controlled `isEditingMode` prop
		// flips to true (e.g. a parent toggling edit mode) — mirrors what the
		// internal "Edit" button already does for `localEditingMode`. Adjusted
		// during render (not in an effect) per
		// https://react.dev/learn/you-might-not-need-an-effect#adjusting-some-state-when-a-prop-changes.
		const [prevIsEditingActive, setPrevIsEditingActive] = useState(isEditingActive);
		if (isEditingActive !== prevIsEditingActive) {
			setPrevIsEditingActive(isEditingActive);
			if (isEditingActive) {
				setSaveError(null);
			}
		}

		// Refs can't be mutated during render, so the pending-edits reset for
		// that same transition lives in its own effect (no setState here, so
		// it doesn't trip the "no setState in effects" rule above).
		useEffect(() => {
			if (isEditingActive) {
				pendingEditsRef.current = {};
			}
		}, [isEditingActive]);

		useEffect(() => {
			if (isEditingActive && shouldAutofocusTitle) {
				titleInputRef.current?.focus();
			}
		}, [isEditingActive, shouldAutofocusTitle]);

		const handleSave = async () => {
			const edits = pendingEditsRef.current;
			if (saving || holdSave) return;

			const hasPendingEdits = Object.keys(edits).length > 0;
			const usesDefaultCatalogSave = onPatchEdits == null;
			const hasNothingToSave = !entityId || !hasPendingEdits;

			if (usesDefaultCatalogSave && hasNothingToSave) {
				setLocalEditingMode(false);
				setSaveError(null);
				onSave?.(edits);
				return;
			}

			setSaving(true);
			setSaveError(null);
			const res = onPatchEdits
				? await onPatchEdits(edits)
				: await datasources.updateNode(entityId, edits as NodePatch);
			setSaving(false);

			if (res.error) {
				setSaveError(res.message ?? 'Failed to save changes');
				return;
			}

			setLocalEditingMode(false);
			onSave?.(edits);
		};

		const pdfHeader = pdfProps?.headerProps;
		const breadcrumbs = breadcrumbsFromPdf(pdfHeader);
		const isPDFView = pdfProps?.isPDFView ?? false;

		// The design's catalog side column: 220px of cards between 40px gutters.
		const rightWidth = catalogStyle ? '300px' : rightPanel?.width;
		const gridTemplate =
			leftPanel && rightPanel
				? `[full-start] ${leftPanel.width} [main-start] 1fr [main-end] ${rightWidth} [full-end]`
				: leftPanel
					? `[full-start] ${leftPanel.width} [main-start] 1fr [main-end full-end]`
					: rightPanel
						? `[full-start main-start] 1fr [main-end] ${rightWidth} [full-end]`
						: `[full-start main-start] 1fr [main-end full-end]`;

		if (isPDFView) {
			return (
				<div
					ref={ref}
					className="flex min-h-[50vh] w-full flex-col gap-6 rounded-lg border border-divider bg-surface-default p-8 text-heading shadow-sm"
				>
					<div className="border-b border-divider pb-4">
						<p className="text-xs font-semibold uppercase text-secondary">
							PDF preview
							{pdfPageName ? (
								<span className="ml-2 font-normal normal-case text-body dark:text-secondary">
									{pdfPageName}
								</span>
							) : null}
						</p>
						<div className="mt-2 flex flex-wrap gap-1 text-sm text-body dark:text-secondary">
							{breadcrumbs.map((b, i) => (
								<span key={b.id ?? `${b.path}-${i}`}>
									{i > 0 ? <span className="mx-1 text-secondary">/</span> : null}
									{b.name}
								</span>
							))}
						</div>
						<h1 className="mt-3 text-xl font-semibold">{title}</h1>
					</div>
					<ol className="list-decimal space-y-4 pl-5 text-sm">
						{sections.map((s, i) => (
							<li key={i} className="text-body">
								<span className="font-semibold">
									{isComposerSection(s) ? composerSectionHeading(s) : 'Section'}
								</span>
							</li>
						))}
					</ol>
					{handleIsPDF ? (
						<div className="self-start">
							<Button
								theme={ButtonTheme.Secondary}
								size={Size.REGULAR}
								type="button"
								onClick={() => handleIsPDF(false)}
							>
								Close PDF Preview
							</Button>
						</div>
					) : null}
				</div>
			);
		}

		const editControls =
			!hideEditToolbar &&
			((hasEditableSections && entityId && !isEditingActive) || isEditingActive) ? (
				<>
					{catalogStyle && hasEditableSections && entityId && !isEditingActive && (
						<Button
							theme={ButtonTheme.Primary}
							iconPosition="left"
							onClick={() => {
								pendingEditsRef.current = {};
								setSaveError(null);
								setLocalEditingMode(true);
							}}
						>
							<Icon name={IconName.Edit} className="h-6 w-6" />
							Edit
						</Button>
					)}
					{!catalogStyle && hasEditableSections && entityId && !isEditingActive && (
						<Button
							theme={ButtonTheme.Primary}
							size={Size.REGULAR}
							type="button"
							onClick={() => {
								pendingEditsRef.current = {};
								setSaveError(null);
								setLocalEditingMode(true);
							}}
							iconPosition="left"
						>
							<Icon name={IconName.Pencil} className="h-6 w-6" />
							Edit
						</Button>
					)}
					{catalogStyle && isEditingActive && (
						<div className="flex items-center gap-2">
							{/* "Discard" and "Save" from the design's edit mode. */}
							<Button
								theme={ButtonTheme.DangerOutline}
								disabled={saving}
								onClick={() => {
									if (saving) return;
									setLocalEditingMode(false);
									setSaveError(null);
									onCancel?.();
								}}
							>
								Discard
							</Button>
							{inlineSaveSectionId == null && (
								<Button
									theme={ButtonTheme.Primary}
									iconPosition="left"
									disabled={saving || holdSave}
									onClick={() => {
										void handleSave();
									}}
								>
									{saving ? (
										<Spinner aria-label="Saving" className="h-6 w-6" />
									) : null}
									{saving ? (
										'Saving…'
									) : (
										<>
											<Icon
												name={IconName.Save}
												className="h-6 w-6"
												aria-hidden
											/>
											Save
										</>
									)}
								</Button>
							)}
						</div>
					)}
					{!catalogStyle && isEditingActive && (
						<div className="flex items-center gap-2">
							<Button
								theme={ButtonTheme.Secondary}
								size={Size.REGULAR}
								type="button"
								disabled={saving}
								onClick={() => {
									if (saving) return;
									setLocalEditingMode(false);
									setSaveError(null);
									onCancel?.();
								}}
							>
								Cancel
							</Button>
							{inlineSaveSectionId == null && (
								<Button
									theme={ButtonTheme.Primary}
									size={Size.REGULAR}
									type="button"
									disabled={saving || holdSave}
									onClick={() => {
										void handleSave();
									}}
									iconPosition="left"
								>
									{saving ? (
										<>
											<Spinner aria-label="Saving" className="h-3.5 w-3.5" />
											Saving…
										</>
									) : (
										<>
											<Icon
												name={IconName.Save}
												className="h-6 w-6"
												aria-hidden
											/>
											Save
										</>
									)}
								</Button>
							)}
						</div>
					)}
				</>
			) : null;

		// A page whose Certification card has a cell per part carries the name's control there.
		const certInCard =
			catalogStyle &&
			sections.some(
				(s) =>
					isComposerSection(s) &&
					s.type === ComposerSectionKind.TEXT_CARD &&
					s.certification?.cells != null,
			);
		// In the catalog the name's certification is the AO status ribbon, in the header's right.
		const certControl =
			headerCertification && !certInCard ? (
				catalogStyle && !(onCertificationChange && isEditingActive) ? (
					<StatusRibbon status={fieldStatus(headerCertification.certified)} />
				) : (
					renderCertControl('name', headerCertification)
				)
			) : null;

		const statusBadge =
			headerStatus == null ? null : catalogStyle ? (
				<StatusRibbon status={headerStatus} />
			) : (
				<CertificationBadge status={headerStatus} />
			);

		// The name's own certification sits beside the name it certifies, so the
		// title shrinks to its text to keep the two together.
		const titleBlock = (
			<div className="flex min-w-0 flex-1 items-center gap-2">
				{back != null && !isEditingActive && !saving ? (
					<Hint text={`Go back to ${back.label}`}>
						<Link
							href={back.href}
							aria-label={`Go back to ${back.label}`}
							className={`inline-flex shrink-0 items-center justify-center transition-colors ${TOOLBAR_BUTTON}`}
						>
							<Icon name={IconName.ChevronDoubleLeft} className="h-6 w-6" />
						</Link>
					</Hint>
				) : null}
				{headerIcon ? (
					<Icon name={headerIcon} className="h-6 w-6 shrink-0 text-body" />
				) : null}
				{isEditingActive && titleEditable && catalogStyle ? (
					// "Background/Text Edit" with a dashed "Text/Text Edit" border; the field inside
					// draws no box of its own and keeps the title's type.
					<div className="flex min-h-9 max-w-full min-w-0 items-center rounded-lg border border-dashed border-[var(--color-text-edit)] bg-[var(--color-surface-text-edit)] px-4">
						<TextInput
							ref={titleInputRef}
							key={title}
							type="text"
							autoFocus
							defaultValue={title}
							onChange={(e) => {
								pendingEditsRef.current.name = e.target.value;
							}}
							aria-label="Name"
							className="min-w-0"
							// The box hugs the name: the field is as wide as its text.
							fieldClassName="h-auto! field-sizing-content min-w-24 border-transparent! bg-transparent! px-0! py-0.5! text-sm! font-normal text-body focus:border-transparent! focus:ring-0!"
						/>
					</div>
				) : isEditingActive && titleEditable ? (
					<TextInput
						ref={titleInputRef}
						key={title}
						type="text"
						autoFocus
						defaultValue={title}
						onChange={(e) => {
							pendingEditsRef.current.name = e.target.value;
						}}
						aria-label="Name"
					/>
				) : (
					<div className="min-w-0">
						{catalogStyle ? (
							<h1 className="truncate py-1 text-xl leading-7 font-semibold text-heading">
								{title}
							</h1>
						) : (
							<Text as="h1" text={title} variant={TextVariant.PageTitle} />
						)}
					</div>
				)}
				{!catalogStyle && certControl ? (
					<div className="shrink-0">{certControl}</div>
				) : null}
			</div>
		);

		return (
			<div
				ref={ref}
				className={`box-border flex h-full min-h-0 w-full min-w-0 flex-1 flex-col gap-0 overflow-hidden ${
					catalogStyle ? 'bg-surface-system' : 'bg-surface-default dark:bg-surface-system'
				}`}
			>
				{header.errorBanner ? (
					<div className="border-b border-warning-bg bg-warning-bg px-7 py-4 text-sm text-body sm:px-10 dark:border-warning-bg dark:bg-warning-bg dark:text-warning">
						{String(header.errorBanner)}
					</div>
				) : null}

				<header
					className={`flex shrink-0 items-center gap-2 border-b px-7 py-4 sm:px-10 ${
						catalogStyle ? 'border-divider bg-surface-default  ' : 'border-divider'
					}`}
				>
					{titleBlock}
					{catalogStyle ? null : statusBadge ? (
						<div className="shrink-0">{statusBadge}</div>
					) : null}
					{editControls != null ||
					headerActions != null ||
					(catalogStyle && (statusBadge || certControl)) ? (
						<div className="ml-auto flex shrink-0 items-center gap-2">
							{catalogStyle ? statusBadge : null}
							{catalogStyle ? certControl : null}
							{headerActions}
							{editControls}
						</div>
					) : null}
				</header>

				<div
					className="grid min-h-0 w-full min-w-0 flex-1 gap-0 overflow-hidden"
					style={{ gridTemplateColumns: gridTemplate }}
				>
					{leftPanel ? (
						<CatalogTagCreationContext.Provider value={tagCreation}>
							<CatalogPanelContext.Provider value={catalogStyle}>
								<aside
									className={`flex min-h-0 min-w-0 flex-col overflow-y-auto border-r border-divider ${
										catalogStyle
											? 'bg-surface-default'
											: 'bg-gradient-to-b from-surface-header to-surface-default'
									}`}
								>
									{leftPanel.slot ? (
										<div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden p-0">
											{leftPanel.slot}
										</div>
									) : (
										<SidePanel
											bulks={leftPanel.bulks}
											isEditing={isEditingActive}
											onChange={(id, value) => {
												pendingEditsRef.current[id] = value;
											}}
										/>
									)}
								</aside>
							</CatalogPanelContext.Provider>
						</CatalogTagCreationContext.Provider>
					) : null}

					<main
						className={`min-h-0 min-w-0 overflow-y-auto overflow-x-clip px-7 py-6 sm:px-10 sm:py-7 ${
							catalogStyle ? 'bg-surface-system' : 'bg-surface-default'
						}`}
					>
						<div className={catalogStyle ? 'space-y-6' : 'space-y-5'}>
							{sections.length === 0 ? (
								<EmptyState
									illustration={
										<div
											className="flex h-12 w-12 items-center justify-center rounded-lg bg-action-light-hover text-xl"
											aria-hidden
										>
											◇
										</div>
									}
									title="Nothing Selected Yet"
									description="Pick a database, schema, table, column, or field in the explorer to load metadata, descriptions, and related entities."
								/>
							) : (
								sections.map((section, i) => {
									if (catalogStyle && isSideChips(section)) return null;
									if (!isComposerSection(section)) {
										return (
											<section
												key={i}
												className="rounded-lg border border-divider bg-surface-default/90 p-5"
											>
												<h2 className="text-sm font-semibold text-heading">
													{typeof section === 'object' &&
													section !== null &&
													'title' in section &&
													typeof (section as { title: unknown }).title ===
														'string'
														? (section as { title: string }).title
														: 'Section'}
												</h2>
												<pre className="mt-2 max-h-40 overflow-auto rounded bg-surface-header p-2 text-xs text-body">
													{JSON.stringify(section, null, 2)}
												</pre>
											</section>
										);
									}

									const isEditableTextCard =
										isEditingActive &&
										section.type === ComposerSectionKind.TEXT_CARD &&
										section.editable === true;
									const isEditableTagList =
										isEditingActive &&
										section.type === ComposerSectionKind.TAG_LIST &&
										section.editable === true;
									const isEditableEntityTags =
										isEditingActive &&
										section.type === ComposerSectionKind.ENTITY_TAGS &&
										section.editable === true;
									const isEditableOwner =
										isEditingActive &&
										section.type === ComposerSectionKind.OWNER &&
										section.editable === true;
									return (
										<div key={section.id}>
											{isEditableTextCard ? (
												<div
													className={
														catalogStyle
															? 'flex flex-col gap-6'
															: undefined
													}
												>
													<EditableTextCard
														catalog={catalogStyle}
														section={section}
														autoFocus={
															!shouldAutofocusTitle &&
															section.id === firstEditableId
														}
														onChange={(id, val) => {
															pendingEditsRef.current[id] = val;
														}}
														onSave={
															section.id === inlineSaveSectionId
																? () => {
																		void handleSave();
																	}
																: undefined
														}
														saving={saving}
														onSuggest={
															section.suggestable === true &&
															onSuggestDescription != null
																? () =>
																		onSuggestDescription(
																			section.id,
																		)
																: undefined
														}
														certificationSlot={
															section.certification && !catalogStyle
																? renderCertControl(
																		section.id,
																		section.certification,
																	)
																: undefined
														}
													/>
													{catalogStyle &&
													section.certification?.cells ? (
														<CertificationCellsCard
															cells={section.certification.cells}
															editing
															onChange={onCertificationChange}
														/>
													) : null}
													{catalogStyle &&
													section.certification?.entity ? (
														<CatalogCard
															title="Certification"
															icon={IconName.CertificationMark}
														>
															<div className="flex items-center justify-between gap-4 p-3 text-sm text-body">
																<span className="flex items-center gap-1">
																	<Icon
																		name={
																			section.certification
																				.entity.icon
																		}
																		className="h-6 w-6 shrink-0"
																	/>
																	{
																		section.certification.entity
																			.label
																	}
																</span>
																{renderCertControl(
																	section.id,
																	section.certification,
																)}
															</div>
														</CatalogCard>
													) : null}
												</div>
											) : isEditableTagList ? (
												<EditableTagListCard
													catalog={catalogStyle}
													section={section}
													autoFocus={
														!shouldAutofocusTitle &&
														section.id === firstEditableId
													}
													onChange={(id, val) => {
														pendingEditsRef.current[id] = val;
													}}
												/>
											) : isEditableEntityTags ? (
												<EditableEntityTagsCard
													section={section}
													onChange={(id, val) => {
														pendingEditsRef.current[id] = val;
													}}
												/>
											) : isEditableOwner ? (
												<EditableOwnerCard
													section={section}
													onChange={(id, val) => {
														pendingEditsRef.current[id] = val;
													}}
												/>
											) : (
												renderComposerSection(
													section,
													handleTermClick,
													onDataTableRowClick,
													isEditingActive,
													onEditSql,
													handleEntityClick,
													onDataTableCertificationChange,
													canCertifyDataTableRow,
													catalogStyle,
												)
											)}
										</div>
									);
								})
							)}
						</div>

						{entityUpdatingProperties &&
						Object.keys(entityUpdatingProperties).length > 0 ? (
							<div className="mt-6 rounded-lg border border-dashed border-divider p-3">
								<p className="mb-2 text-xs font-semibold uppercase text-secondary">
									Entity updates (preview)
								</p>
								<ul className="space-y-1 text-xs text-body dark:text-secondary">
									{Object.entries(entityUpdatingProperties).map(([k, v]) => (
										<li key={k}>
											<span className="text-heading">{k}</span>:{' '}
											{Array.isArray(v) ? v.join(', ') : v}
										</li>
									))}
								</ul>
							</div>
						) : null}
					</main>

					{rightPanel ? (
						<CatalogTagCreationContext.Provider value={tagCreation}>
							<CatalogPanelContext.Provider value={catalogStyle}>
								<aside
									className={`flex min-h-0 min-w-0 flex-col overflow-y-auto border-l ${
										catalogStyle
											? 'border-divider bg-surface-default  '
											: 'border-divider bg-gradient-to-b from-surface-header to-surface-default'
									}`}
								>
									{rightPanel.slot ? (
										<div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden px-4 py-4 sm:px-5">
											{rightPanel.slot}
										</div>
									) : (
										<SidePanel
											bulks={rightPanel.bulks}
											isEditing={isEditingActive}
											onChange={(id, value) => {
												pendingEditsRef.current[id] = value;
											}}
										>
											{catalogStyle
												? sections
														.filter(isSideChips)
														.map((section) => (
															<SideChipsCard
																key={section.id}
																section={section}
																onTermClick={handleTermClick}
																onEntityClick={handleEntityClick}
															/>
														))
												: null}
										</SidePanel>
									)}
								</aside>
							</CatalogPanelContext.Provider>
						</CatalogTagCreationContext.Provider>
					) : null}
				</div>

				<Toast
					open={saveError != null}
					message={saveError ?? ''}
					variant={ToastVariant.Error}
					onClose={() => setSaveError(null)}
				/>
			</div>
		);
	},
);
