// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import {
	useCallback,
	useEffect,
	useLayoutEffect,
	useMemo,
	useRef,
	useState,
	type CSSProperties,
} from 'react';
import { useRouter, useSearchParams } from 'next/navigation';
import dynamic from 'next/dynamic';

import { datasources } from '@/api/datasources';
import { explorationApi } from '@/api/exploration';
import { termsApi } from '@/api/terms';
import { Toast } from '@/common/Toast';
import { ExplorationAlertHeader } from './ExplorationAlertHeader';
import type { ColumnAttribute, SqlAttribute } from '@/types/terms';
import { ToastVariant } from '@/enums/toast';
import type { CertificationStatus } from '@/enums/certification';
import { catalogNodeInfo } from '@/components/dataPage/catalog-node-utils';
import { useDelayedLoader } from '@/hooks/useDelayedLoader';
import { EmptyState } from '@/common/EmptyState';
import { EmptyStateVariant } from '@/enums/emptyState';
import { Icon, IconName } from '@/common/icons';
import { catalogPathFromFocusId } from '@/lib/data/data-catalog-path';
import { HighlightedMatch } from '@/common/HighlightedMatch';
import { InputsSearch } from '@/common/InputsSearch';
import {
	ColumnAttributesModal,
	DataDetailsModal,
	RelationshipsModal,
	SqlAttributesModal,
	type DataDetailsType,
} from '@/common/modal';
import { TableType } from '@/enums/datasources';
import { ExplorationLayer } from '@/enums/exploration';
import type {
	ExpansionEdgeInput,
	ExpansionEntity,
	ExpansionNodeInput,
	ExplorationDataNode,
	ExplorationGraph,
	ExplorationLinkPathHopDto,
	GraphExpansionInput,
	PendingReveal,
	RevealKind,
	SavedExploration,
	TermAttributeKind,
} from '@/types/exploration';
import type { GraphController, HighlightedPath, HoveredNode } from './graph/GraphCanvas';
import {
	dataNodeKind,
	isSquareKind,
	NODE_TYPE_ACCENT_COLOR,
	NODE_TYPE_ACCENT_COLOR_DARK,
	NODE_TYPE_TAG_TEXT_COLOR,
	NODE_TYPE_TAG_TEXT_COLOR_DARK,
} from './graph/nodeTypeColors';
import type { NodeType } from './graph/nodeTypeColors';
import {
	canAutoRevealAttributes,
	isBulkRevealAvailable,
	isTermAttributeKind,
} from './graph/attributeReveal';
import { createFrameBatch } from './graph/frameBatch';
import { isTermExcluded } from './graph/termVisibility';
import { ViewToggle } from './graph/ViewToggle';
import { UndoRedoControls } from './graph/UndoRedoControls';
import { ZoomControls } from './graph/ZoomControls';
import { NO_TERM_IDS, NOTHING_SELECTED } from './termFilter';
import { ExplorationSettings, type SettingsSchema } from './ExplorationSettings';
import { ActiveExpansionCard } from './ActiveExpansionCard';
import { RelationshipModal } from './RelationshipModal';
import { ConnectionQueryModal } from './ConnectionQueryModal';
import { HoverNodeCard } from './HoverNodeCard';
import { ActiveDataCard, buildDataGraph } from './ExplorationData';
import { ExplorationLoader } from './ExplorationLoader';
import { ActiveTermCard, buildSemanticGraph } from './ExplorationSemantic';
import { Hint } from '@/common/Hint';

/** The line under a column while Details is on: its table and data type. */
const columnDetail = (tableName: string, dataType: string | null | undefined): string =>
	dataType ? `${tableName} • ${dataType}` : tableName;

const EMPTY_GRAPH: ExplorationGraph = { nodes: [], links: [] };

/**
 * Loader timing. A reload faster than the delay never shows the loader (no flash). Once
 * shown it stays at least the minimum: its text wipes in left to right (1.4s, in the SVG)
 * and then stays readable. A long load shows it throughout.
 */
const LOADER_DELAY_MS = 250;
const LOADER_MIN_MS = 2000;

/** The "View …" buttons open the full page in a new tab, so the graph keeps its place. */
const openInNewTab = (href: string) => window.open(href, '_blank', 'noopener,noreferrer');

// Bulk reveals show a bounded number of columns per table and attributes per term.
const COLUMN_EXPAND_LIMIT = 40;
const TERM_COLUMN_ATTRIBUTE_EXPAND_LIMIT = 40;
const TERM_SQL_ATTRIBUTE_EXPAND_LIMIT = 40;

/**
 * One entry in the bottom-right "Viewing: ..." legend — a dot/icon pair
 * tinted with `kind`'s own `NODE_TYPE_ACCENT_COLOR` (the exact same accent
 * `GraphCanvas.tsx` draws that kind's node border/icon with, so the legend
 * never drifts out of sync with what's actually on the canvas), plus its
 * label and, for the handful of kinds counted from the base graph payload
 * (`term`/`table`), a live count. The Semantic layer's own `columnAttribute`/
 * `sqlAttribute` and the Data layer's own `column`/`sql` are expansion-only
 * kinds (`GraphController.addExpansion`) with no fixed total to show, so
 * they're rendered as a plain color key instead (`count` left `undefined`).
 * Colors are inline `style`, not Tailwind's `text-[...]`/`bg-[...]`
 * arbitrary-value classes, since `NODE_TYPE_ACCENT_COLOR`'s values aren't
 * static string literals Tailwind's build-time scanner can pick up.
 */
const LegendItem = ({
	kind,
	icon,
	label,
	count,
	hidden = false,
	onToggle,
}: {
	kind: NodeType;
	icon: IconName;
	label: string;
	count?: number;
	/** Switched off by the legend filter: drawn grey, and its nodes are hidden. */
	hidden?: boolean;
	onToggle?: () => void;
}) => {
	// AO "System Tags": the type colour at 20% as the fill, the tag text colour for the
	// icon and count (light and dark values), no border. Set as variables because the
	// colours are not static class names.
	const tagVars = {
		'--tag-line': NODE_TYPE_ACCENT_COLOR[kind],
		'--tag-line-dark': NODE_TYPE_ACCENT_COLOR_DARK[kind],
		'--tag-fill': `${NODE_TYPE_ACCENT_COLOR[kind]}33`,
		'--tag-fill-dark': `${NODE_TYPE_ACCENT_COLOR_DARK[kind]}33`,
		'--tag-text': NODE_TYPE_TAG_TEXT_COLOR[kind],
		'--tag-text-dark': NODE_TYPE_TAG_TEXT_COLOR_DARK[kind],
	} as CSSProperties;
	return (
		<Hint text={`${hidden ? 'Show' : 'Hide'} ${label}`}>
			<button
				type="button"
				onClick={onToggle}
				aria-pressed={!hidden}
				className={`flex h-6 cursor-pointer items-center gap-1 rounded-lg border px-1.5 text-xs font-semibold transition-opacity ${
					hidden
						? 'border-divider bg-surface-header text-disabled hover:opacity-80 dark:bg-surface-system'
						: 'border-[var(--tag-line)] bg-[var(--tag-fill)] text-[var(--tag-text)] hover:opacity-80 dark:border-[var(--tag-line-dark)] dark:bg-[var(--tag-fill-dark)] dark:text-[var(--tag-text-dark)]'
				}`}
				style={tagVars}
			>
				<Icon name={icon} className="h-4 w-4 shrink-0" />
				{count != null ? count : label}
			</button>
		</Hint>
	);
};

// Grafts one of a Term's ColumnAttributes onto the pending expansion: the node, its edge
// from the Term, and the entity the cards read.
const addColumnAttribute = (
	termId: string,
	attribute: ColumnAttribute,
	expansionNodes: ExpansionNodeInput[],
	expansionEdges: ExpansionEdgeInput[],
	newEntities: Map<string, ExpansionEntity>,
) => {
	const attributeNodeId = `attribute:${attribute.id}`;
	expansionNodes.push({
		id: attributeNodeId,
		kind: 'columnAttribute',
		label: attribute.name,
		schemaId: attribute.primary_column?.schema_id,
		ownerTermId: termId,
	});
	// The real direction is `(ColumnAttribute)-[:PROPERTY_OF]->(Term)`
	// (see `fetch_column_attributes` in `auto_ontology/dal/terms.py`) — drawn
	// from the term regardless, same as every other structural edge
	// `addExpansion` grafts on.
	expansionEdges.push({ source: termId, target: attributeNodeId });
	newEntities.set(attributeNodeId, {
		id: attributeNodeId,
		kind: 'columnAttribute',
		name: attribute.name,
		description: attribute.description,
		termId,
		attributeRecord: attribute,
		// The attribute on its Term's page, where the Terms page opens it.
		viewHref: `/terms?focus=${encodeURIComponent(termId)}&colAttr=${encodeURIComponent(attribute.id)}`,
		databaseId: attribute.primary_column?.db_id,
		schemaId: attribute.primary_column?.schema_id,
		tableId: attribute.primary_column?.table_id,
		tableName: attribute.primary_column?.table_name,
		columnId: attribute.primary_column?.id,
		columnName: attribute.primary_column?.column_name,
	});
};

// The SqlAttribute counterpart of `addColumnAttribute`.
const addSqlAttribute = (
	termId: string,
	attribute: SqlAttribute,
	expansionNodes: ExpansionNodeInput[],
	expansionEdges: ExpansionEdgeInput[],
	newEntities: Map<string, ExpansionEntity>,
) => {
	const attributeNodeId = `attribute:${attribute.id}`;
	expansionNodes.push({
		id: attributeNodeId,
		kind: 'sqlAttribute',
		label: attribute.name,
		ownerTermId: termId,
	});
	expansionEdges.push({ source: termId, target: attributeNodeId });
	newEntities.set(attributeNodeId, {
		id: attributeNodeId,
		kind: 'sqlAttribute',
		name: attribute.name,
		description: attribute.description,
		termId,
		attributeRecord: attribute,
		// No catalog Column backs a SqlAttribute (it's computed, not stored), so it is
		// viewed on its Term's page.
		viewHref: `/terms?focus=${encodeURIComponent(termId)}&sqlAttr=${encodeURIComponent(attribute.id)}`,
	});
};

// Attribute nodes (Semantic) and column nodes (Data) are hidden by default.
const SEMANTIC_DEFAULT_HIDDEN_KINDS: ReadonlySet<NodeType> = new Set<NodeType>([
	'columnAttribute',
	'sqlAttribute',
]);
const NO_AUTO_REVEAL_ATTRIBUTES: ReadonlySet<TermAttributeKind> = new Set();
const DATA_DEFAULT_HIDDEN_KINDS: ReadonlySet<NodeType> = new Set<NodeType>(['column']);
const defaultHiddenKinds = (layer: ExplorationLayer): ReadonlySet<NodeType> =>
	layer === ExplorationLayer.Data ? DATA_DEFAULT_HIDDEN_KINDS : SEMANTIC_DEFAULT_HIDDEN_KINDS;

const legendKinds: { kind: NodeType; icon: IconName; label: string }[] = [
	{ kind: 'term', icon: IconName.Terms, label: 'Terms' },
	{ kind: 'columnAttribute', icon: IconName.Attributes, label: 'Column Attribute' },
	{ kind: 'sqlAttribute', icon: IconName.SystemMetric, label: 'SQL Attribute' },
	{ kind: 'table', icon: IconName.Table, label: 'Table' },
	{ kind: 'view', icon: IconName.View, label: 'View' },
	{ kind: 'schema', icon: IconName.Schema, label: 'Schema' },
	{ kind: 'column', icon: IconName.Column, label: 'Column' },
	{ kind: 'sql', icon: IconName.CodeBracket, label: 'SQL' },
	{ kind: 'customAnalysis', icon: IconName.Analyses, label: 'Custom Analysis' },
];

// Sigma.js touches WebGL globals at module scope, so it can only be
// evaluated in the browser; loading it via `next/dynamic` with `ssr: false`
// keeps Next.js from crashing while server-rendering this client component.
const GraphCanvas = dynamic(
	() => import('./graph/GraphCanvas').then((graphCanvasModule) => graphCanvasModule.GraphCanvas),
	{ ssr: false },
);

// Whether the reload-clears-selection rule has run for this document (see its effect).
let reloadHandled = false;

// The view as it was left (see `SavedExploration`); read when the page mounts without a node.
let savedExploration: SavedExploration | null = null;

export const ExplorationView = () => {
	const router = useRouter();
	const searchParams = useSearchParams();
	const semanticId = searchParams.get('semanticId');
	const dataId = searchParams.get('dataId');
	const layer: ExplorationLayer =
		dataId != null || searchParams.get('view') === 'data'
			? ExplorationLayer.Data
			: ExplorationLayer.Semantic;
	const activeNodeIdFromUrl = layer === ExplorationLayer.Semantic ? semanticId : dataId;
	// Coming back to the page finds its settings as they were, unless a link names a node to show.
	const [restored] = useState<SavedExploration | null>(() =>
		semanticId == null && dataId == null ? savedExploration : null,
	);
	const [semanticGraph, setSemanticGraph] = useState<ExplorationGraph>(EMPTY_GRAPH);
	const [dataGraph, setDataGraph] = useState<ExplorationGraph>(EMPTY_GRAPH);
	const [semanticLoading, setSemanticLoading] = useState(true);
	// The Data layer starts loading on mount, so it must not render one frame as "empty".
	const [dataLoading, setDataLoading] = useState(layer === ExplorationLayer.Data);
	const [semanticError, setSemanticError] = useState<string | null>(null);
	const [dataError, setDataError] = useState<string | null>(null);
	// Legend filter: node kinds switched off by clicking their chip in the bottom legend.
	const [hiddenKinds, setHiddenKinds] = useState<ReadonlySet<NodeType>>(
		restored?.layer === layer
			? (restored.hiddenKinds as ReadonlySet<NodeType>)
			: defaultHiddenKinds(layer),
	);
	// The legend only changes visibility. Auto-loading for every term is a separate Settings choice.
	const [autoRevealAttributeKinds, setAutoRevealAttributeKinds] = useState(
		restored?.layer === ExplorationLayer.Semantic
			? (restored.autoRevealAttributeKinds ?? NO_AUTO_REVEAL_ATTRIBUTES)
			: NO_AUTO_REVEAL_ATTRIBUTES,
	);
	// A saved Data view opened through a plain /exploration link first renders as Semantic, then
	// switches to Data: its saved kinds wait here for that switch instead of being replaced by the
	// defaults.
	const [pendingRestoredKinds, setPendingRestoredKinds] = useState<ReadonlySet<NodeType> | null>(
		restored != null && restored.layer !== layer
			? (restored.hiddenKinds as ReadonlySet<NodeType>)
			: null,
	);
	// Each layer starts with its own hidden kinds. Reset when the layer itself changes (not when the
	// switch is clicked), so the old layer never briefly shows the other layer's defaults.
	const [hiddenKindsLayer, setHiddenKindsLayer] = useState(layer);
	if (hiddenKindsLayer !== layer) {
		setHiddenKindsLayer(layer);
		if (pendingRestoredKinds != null && restored?.layer === layer) {
			setHiddenKinds(pendingRestoredKinds);
		} else {
			setHiddenKinds(defaultHiddenKinds(layer));
		}
		setAutoRevealAttributeKinds(NO_AUTO_REVEAL_ATTRIBUTES);
		setPendingRestoredKinds(null);
	}
	// Settings (data layer): schemas switched off, the details line, grid dots and lines.
	const [hiddenSchemaIds, setHiddenSchemaIds] = useState<ReadonlySet<string>>(
		restored?.hiddenSchemaIds ?? new Set(),
	);
	const [selectedCertifications, setSelectedCertifications] = useState<string[]>(
		restored?.selectedCertifications ?? [],
	);
	const [selectedTagIds, setSelectedTagIds] = useState<string[]>(restored?.selectedTagIds ?? []);
	// The Terms matching the Certification / Tags settings, fetched the way the Terms page
	// filters. Null (every Term shows) while neither is set or until the first answer arrives.
	const [fetchedTerms, setFetchedTerms] = useState<{
		key: string;
		ids: ReadonlySet<string>;
	} | null>(null);
	const hasTermFilters =
		layer === ExplorationLayer.Semantic &&
		(selectedCertifications.length > 0 || selectedTagIds.length > 0);
	// "Nothing ticked" in either filter matches no Term, whatever the other holds, so no request is made.
	const nothingTicked =
		selectedCertifications.includes(NOTHING_SELECTED) ||
		selectedTagIds.includes(NOTHING_SELECTED);
	// What the answer in `fetchedTerms` was asked for, so it is never applied to another filter.
	const termFilterKey = JSON.stringify([selectedCertifications, selectedTagIds]);
	// Any change of filter drops the earlier answer, so choosing a filter again (or after
	// clearing it) always waits for a fresh one instead of reusing a stale set.
	const [answeredKey, setAnsweredKey] = useState(termFilterKey);
	if (answeredKey !== termFilterKey) {
		setAnsweredKey(termFilterKey);
		setFetchedTerms(null);
	}
	// The last selection whose request succeeded, restored when the next one fails.
	const appliedTermFilterRef = useRef<{ certifications: string[]; tagIds: string[] }>({
		certifications: [],
		tagIds: [],
	});
	const [termFilterError, setTermFilterError] = useState<string | null>(null);
	useEffect(() => {
		if (!hasTermFilters) {
			appliedTermFilterRef.current = { certifications: [], tagIds: [] };
			return undefined;
		}
		if (nothingTicked) {
			// The empty selection is the applied one, so a later failure rolls back to it.
			appliedTermFilterRef.current = {
				certifications: selectedCertifications,
				tagIds: selectedTagIds,
			};
			return undefined;
		}
		let cancelled = false;
		void termsApi
			.list({
				filterCertifications: selectedCertifications as CertificationStatus[],
				filterTagIds: selectedTagIds,
			})
			.then((response) => {
				if (cancelled) return;
				if (response.error) {
					setTermFilterError(response.message ?? 'Failed to filter the terms.');
					setSelectedCertifications(appliedTermFilterRef.current.certifications);
					setSelectedTagIds(appliedTermFilterRef.current.tagIds);
					return;
				}
				appliedTermFilterRef.current = {
					certifications: selectedCertifications,
					tagIds: selectedTagIds,
				};
				setFetchedTerms({
					key: termFilterKey,
					ids: new Set((response.terms ?? []).map((term) => term.id)),
				});
			});
		return () => {
			cancelled = true;
		};
	}, [hasTermFilters, nothingTicked, selectedCertifications, selectedTagIds, termFilterKey]);
	// The Terms the current filter answers, or undefined while its request is still out.
	const answeredTermIds = !hasTermFilters
		? null
		: nothingTicked
			? NO_TERM_IDS
			: fetchedTerms?.key === termFilterKey
				? fetchedTerms.ids
				: undefined;
	// Until then the graph keeps the last answered scope: showing every Term meanwhile would bring
	// back Terms a "nothing" selection hid, even when the request then fails and restores it.
	const [shownTermIds, setShownTermIds] = useState<ReadonlySet<string> | null>(
		answeredTermIds ?? null,
	);
	if (answeredTermIds !== undefined && answeredTermIds !== shownTermIds) {
		setShownTermIds(answeredTermIds);
	}
	const matchingTermIds = answeredTermIds === undefined ? shownTermIds : answeredTermIds;
	const [showDetails, setShowDetails] = useState(restored?.showDetails ?? false);
	const [showGrid, setShowGrid] = useState(restored?.showGrid ?? true);
	const [showEdges, setShowEdges] = useState(restored?.showEdges ?? true);
	const handleResetSettings = useCallback(() => {
		setHiddenSchemaIds(new Set());
		setHiddenKinds(defaultHiddenKinds(layer));
		setAutoRevealAttributeKinds(NO_AUTO_REVEAL_ATTRIBUTES);
		setSelectedCertifications([]);
		setSelectedTagIds([]);
		setShowDetails(false);
		setShowGrid(true);
		setShowEdges(true);
	}, [layer]);
	const [search, setSearch] = useState('');
	// The node picked from the search dropdown: its name stays in the field (and the
	// dropdown stays closed) until the user edits the text or clears it with the X.
	const [pickedSearchNodeId, setPickedSearchNodeId] = useState<string | null>(null);
	/** One database id, or null for the unfiltered (500-node) graphs. */
	const [selectedDatabaseId, setSelectedDatabaseId] = useState<string | null>(
		restored?.selectedDatabaseId ?? null,
	);
	// Remember the view for when the page is left, and bring the Data layer back if that is where
	// the user was (the layer lives in the URL, which a plain link to Exploration does not carry).
	useEffect(() => {
		savedExploration = {
			layer,
			hiddenKinds,
			autoRevealAttributeKinds,
			hiddenSchemaIds,
			selectedCertifications,
			selectedTagIds,
			selectedDatabaseId,
			showDetails,
			showGrid,
			showEdges,
		};
	}, [
		layer,
		hiddenKinds,
		autoRevealAttributeKinds,
		hiddenSchemaIds,
		selectedCertifications,
		selectedTagIds,
		selectedDatabaseId,
		showDetails,
		showGrid,
		showEdges,
	]);
	const restoredLayer = restored?.layer;
	useEffect(() => {
		if (restoredLayer === ExplorationLayer.Data) {
			router.replace('/exploration?view=data', { scroll: false });
		}
		// Once, when the page opens.
		// eslint-disable-next-line react-hooks/exhaustive-deps
	}, []);
	const [activeNodeId, setActiveNodeId] = useState<string | null>(activeNodeIdFromUrl);

	const activeNodeIdRef = useRef<string | null>(activeNodeId);
	useEffect(() => {
		activeNodeIdRef.current = activeNodeId;
	}, [activeNodeId]);
	const [hoveredNodePosition, setHoveredNodePosition] = useState<HoveredNode | null>(null);
	const [selectedSemanticEdgeId, setSelectedSemanticEdgeId] = useState<string | null>(null);
	// The real hop chain behind each clicked Term↔Term line (see
	// `loadSemanticLinkPath`), keyed by edge id — fetched from
	// `explorationApi.getSemanticLinkPath`. A missing key means that edge's
	// request is still in flight (`RelationshipModal` treats `undefined` the
	// same as `null`, distinct from `[]`, an edge whose two terms genuinely
	// share no path),
	// read via `activeSemanticConnectionEntity`'s `connectionHops` below.
	const [connectionHopsByEdgeId, setConnectionHopsByEdgeId] = useState<
		Map<string, ExplorationLinkPathHopDto[]>
	>(new Map());
	// Edges whose hop lookup failed: told apart from a successful lookup with no hops.
	const hopLookupTicketsRef = useRef(new Map<string, number>());
	const [failedHopEdgeIds, setFailedHopEdgeIds] = useState<Set<string>>(new Set());
	// Mirrors `selectedSemanticEdgeId` for the same reason every other ref
	// in this file mirrors its state — `loadSemanticLinkPath`'s fetch can
	// resolve after the user has already clicked a different edge (or
	// deselected entirely), and this lets it recognize that and bail
	// instead of clobbering a newer selection's own path/highlight with a
	// stale response.
	const selectedSemanticEdgeIdRef = useRef<string | null>(null);
	useEffect(() => {
		selectedSemanticEdgeIdRef.current = selectedSemanticEdgeId;
	}, [selectedSemanticEdgeId]);
	// Which nodes/edges to highlight (dimming everything else) — set by
	// `handleSelectEdge` when a `relationship` edge on either layer is
	// clicked; see `HighlightedPath` in `GraphCanvas.tsx`.
	const [highlightedPath, setHighlightedPath] = useState<HighlightedPath | null>(null);
	const [relationshipsNodeId, setRelationshipsNodeId] = useState<string | null>(null);
	const [dataDetailsType, setDataDetailsType] = useState<DataDetailsType | null>(null);
	const [columnAttributesNodeId, setColumnAttributesNodeId] = useState<string | null>(null);
	const [sqlAttributesNodeId, setSqlAttributesNodeId] = useState<string | null>(null);
	const [controller, setController] = useState<GraphController | null>(null);
	// Read the live controller from asynchronous column and attribute requests.
	const controllerRef = useRef<GraphController | null>(null);
	// Terms whose attributes the Settings toggles have already revealed (`kind:termId`).
	const revealedAttributeKeysRef = useRef<Set<string>>(new Set());
	// The request currently owning each Term-attribute reveal key. A Term that leaves and returns
	// starts a new request; the older one, still in flight, sees it no longer owns the key and
	// drops its result instead of grafting a second time.
	const revealRequestsRef = useRef<Map<string, object>>(new Map());
	// Whether the attribute limit notice was dismissed; any reset of the canvas brings it back.
	const [limitNoticeDismissed, setLimitNoticeDismissed] = useState(false);
	const [graphLimitNoticeDismissed, setGraphLimitNoticeDismissed] = useState(false);
	// Details for nodes revealed by Settings, kept apart from the base graph.
	const [expandedNodesById, setExpandedNodesById] = useState<Map<string, ExpansionEntity>>(
		new Map(),
	);
	const canCommitRevealRef = useRef<(kind: RevealKind, parentId: string) => boolean>(() => false);

	const loadedSemanticDatabaseIdRef = useRef<string | null | undefined>(undefined);

	useEffect(() => {
		if (loadedSemanticDatabaseIdRef.current === selectedDatabaseId) {
			// A cancelled in-flight load leaves semanticLoading true without
			// updating the ref. If this database is already loaded, skip the
			// fetch and drop the overlay so the page cannot get stuck.
			setSemanticLoading(false);
			return undefined;
		}
		let cancelled = false;

		const loadGraph = async () => {
			setSemanticLoading(true);
			setSemanticError(null);
			if (selectedDatabaseId === NOTHING_SELECTED) {
				// No database ticked: an empty graph, with nothing to ask the server for.
				setSemanticGraph(buildSemanticGraph({ nodes: [], links: [] }));
				loadedSemanticDatabaseIdRef.current = selectedDatabaseId;
				setSemanticLoading(false);
				return;
			}
			const response = await explorationApi.getSemanticExplorationGraph(
				selectedDatabaseId ?? undefined,
			);
			if (cancelled) return;

			if (response.error) {
				setSemanticError(response.message ?? 'Failed to load terms');
				setSemanticLoading(false);
				return;
			}

			const nextGraph = buildSemanticGraph(response.data ?? { nodes: [], links: [] });
			if (cancelled) return;
			setSemanticGraph(nextGraph);
			loadedSemanticDatabaseIdRef.current = selectedDatabaseId;
			setSemanticLoading(false);
		};

		void loadGraph();
		return () => {
			cancelled = true;
		};
	}, [selectedDatabaseId]);

	const loadedDatabaseIdRef = useRef<string | null | undefined>(undefined);

	useEffect(() => {
		if (layer !== ExplorationLayer.Data) return undefined;
		if (loadedDatabaseIdRef.current === selectedDatabaseId) {
			// Same race as the semantic effect: returning early without
			// clearing dataLoading leaves ExplorationLoader covering the page.
			setDataLoading(false);
			return undefined;
		}
		let cancelled = false;

		const loadGraph = async () => {
			setDataLoading(true);
			setDataError(null);
			if (selectedDatabaseId === NOTHING_SELECTED) {
				setDataGraph(buildDataGraph({ nodes: [], links: [] }));
				loadedDatabaseIdRef.current = selectedDatabaseId;
				setDataLoading(false);
				return;
			}
			try {
				const response = await explorationApi.getDataExplorationGraph(
					selectedDatabaseId ?? undefined,
				);
				if (cancelled) return;
				if (response.error) {
					throw new Error(response.message ?? 'Failed to load data objects');
				}
				const nextGraph = buildDataGraph(response.data ?? { nodes: [], links: [] });
				if (cancelled) return;
				setDataGraph(nextGraph);
				loadedDatabaseIdRef.current = selectedDatabaseId;
			} catch (loadError) {
				if (cancelled) return;
				setDataError(
					loadError instanceof Error ? loadError.message : 'Failed to load data objects',
				);
			} finally {
				if (!cancelled) {
					setDataLoading(false);
				}
			}
		};

		void loadGraph();
		return () => {
			cancelled = true;
		};
	}, [layer, selectedDatabaseId]);

	// The URL names the active node (deep links, back/forward, the layer
	// switch). When it changes, state follows it. That is adjusted while
	// rendering rather than in an effect, so there is no committed frame that
	// still holds the previous node's id.
	const [syncedUrlNodeId, setSyncedUrlNodeId] = useState(activeNodeIdFromUrl);
	if (syncedUrlNodeId !== activeNodeIdFromUrl) {
		setSyncedUrlNodeId(activeNodeIdFromUrl);
		setActiveNodeId(activeNodeIdFromUrl);
	}

	// A reload always starts with nothing selected: the URL's node id is dropped once, on
	// the first render after the page was reloaded. Links from other pages (and back/forward)
	// still arrive with their node selected.
	useEffect(() => {
		// Once per document, not per mount: returning to this page by a client-side
		// link remounts the view, and must not strip the node that link supplied.
		if (reloadHandled) return;
		reloadHandled = true;
		const [navigation] = performance.getEntriesByType(
			'navigation',
		) as PerformanceNavigationTiming[];
		if (navigation?.type !== 'reload') return;
		// The entry is the document's own load: a client-side navigation to Exploration from a
		// page that was reloaded must keep the node it arrived with.
		if (new URL(navigation.name).pathname !== window.location.pathname) return;
		if (semanticId == null && dataId == null) return;
		router.replace(
			layer === ExplorationLayer.Data ? '/exploration?view=data' : '/exploration',
			{
				scroll: false,
			},
		);
	}, [dataId, layer, router, semanticId]);

	const flushReveals = useCallback((batch: PendingReveal[]) => {
		const currentController = controllerRef.current;
		if (currentController == null) return;
		const expansions: GraphExpansionInput[] = [];
		const mergedEntities = new Map<string, ExpansionEntity>();
		for (const { controller, key, request, parentId, kind, nodes, edges, entities } of batch) {
			if (
				controller !== currentController ||
				revealRequestsRef.current.get(key) !== request
			) {
				continue;
			}
			// A filter or toggle may change after a result is queued, before this frame.
			if (!canCommitRevealRef.current(kind, parentId)) {
				revealRequestsRef.current.delete(key);
				revealedAttributeKeysRef.current.delete(key);
				continue;
			}
			expansions.push({ originNodeId: `reveal:${key}`, parentId, nodes, edges, fit: false });
			entities.forEach((entity, id) => mergedEntities.set(id, entity));
		}
		if (expansions.length === 0) return;
		currentController.addExpansions(expansions);
		setExpandedNodesById((previous) => {
			const next = new Map(previous);
			mergedEntities.forEach((entity, id) => next.set(id, entity));
			return next;
		});
	}, []);
	const revealBatchRef = useRef<ReturnType<typeof createFrameBatch<PendingReveal>> | null>(null);
	useEffect(() => {
		const batch = createFrameBatch(flushReveals);
		revealBatchRef.current = batch;
		return () => {
			batch.clear();
			revealBatchRef.current = null;
		};
	}, [flushReveals]);

	// Grafts one kind of attribute onto a term for the Settings toggles.
	const revealTermAttributes = useCallback(async (termId: string, kind: TermAttributeKind) => {
		const activeController = controllerRef.current;
		const key = `${kind}:${termId}`;
		if (activeController == null || revealedAttributeKeysRef.current.has(key)) return;
		revealedAttributeKeysRef.current.add(key);
		const request = {};
		revealRequestsRef.current.set(key, request);
		const release = () => {
			if (revealRequestsRef.current.get(key) !== request) return;
			revealRequestsRef.current.delete(key);
			revealedAttributeKeysRef.current.delete(key);
		};

		const nodes: ExpansionNodeInput[] = [];
		const edges: ExpansionEdgeInput[] = [];
		const entities = new Map<string, ExpansionEntity>();
		if (kind === 'columnAttribute') {
			const response = await termsApi.getColumnAttributes(termId, {
				skip: 0,
				limit: TERM_COLUMN_ATTRIBUTE_EXPAND_LIMIT,
			});
			if (response.error) {
				release();
				return;
			}
			if (response.data) {
				response.data.forEach((attribute) =>
					addColumnAttribute(termId, attribute, nodes, edges, entities),
				);
			}
		} else {
			const response = await termsApi.getSqlAttributes(termId, {
				skip: 0,
				limit: TERM_SQL_ATTRIBUTE_EXPAND_LIMIT,
			});
			if (response.error) {
				release();
				return;
			}
			if (response.data) {
				response.data.forEach((attribute) =>
					addSqlAttribute(termId, attribute, nodes, edges, entities),
				);
			}
		}
		if (controllerRef.current !== activeController) return;
		if (revealRequestsRef.current.get(key) !== request) return;
		if (nodes.length === 0) return;

		revealBatchRef.current?.enqueue({
			controller: activeController,
			key,
			request,
			parentId: termId,
			kind,
			nodes,
			edges,
			entities,
		});
	}, []);

	// Grafts a table's own columns onto the Data layer for the Columns toggle: the first
	// `COLUMN_EXPAND_LIMIT` per table.
	const revealTableColumns = useCallback(async (table: ExplorationDataNode) => {
		const activeController = controllerRef.current;
		const key = `column:${table.id}`;
		if (activeController == null || revealedAttributeKeysRef.current.has(key)) return;
		revealedAttributeKeysRef.current.add(key);
		// Same ownership as a Term's reveal: only the request that still owns the key grafts or
		// releases it.
		const request = {};
		revealRequestsRef.current.set(key, request);

		const response = await datasources.getColumnsForTable(table.id, {
			skip: 0,
			limit: COLUMN_EXPAND_LIMIT,
		});
		if (revealRequestsRef.current.get(key) !== request) return;
		if (response.error) {
			revealRequestsRef.current.delete(key);
			revealedAttributeKeysRef.current.delete(key);
			return;
		}
		if (controllerRef.current !== activeController) return;
		const nodes: ExpansionNodeInput[] = [];
		const edges: ExpansionEdgeInput[] = [];
		const entities = new Map<string, ExpansionEntity>();
		(response.data ?? []).forEach((column) => {
			const columnNodeId = `column:${column.id}`;
			nodes.push({
				id: columnNodeId,
				kind: 'column',
				label: column.column_name,
				schemaId: table.schemaId,
				detail: columnDetail(table.name, column.data_type),
			});
			edges.push({ source: table.id, target: columnNodeId });
			entities.set(columnNodeId, {
				id: columnNodeId,
				kind: 'column',
				name: column.column_name,
				description: column.description ?? null,
				viewHref: catalogPathFromFocusId(
					`${table.databaseId}|${table.schemaId}|${table.id}|${column.id}`,
				),
				databaseId: table.databaseId,
				databaseName: table.databaseName,
				schemaId: table.schemaId,
				schemaName: table.schemaName,
				tableId: table.id,
				tableName: table.name,
				dataType: column.data_type ?? undefined,
			});
		});
		if (nodes.length === 0) return;

		revealBatchRef.current?.enqueue({
			controller: activeController,
			key,
			request,
			parentId: table.id,
			kind: 'column',
			nodes,
			edges,
			entities,
		});
	}, []);

	// The selected node, readable inside callbacks without making them depend on it.
	const activeNodeIdLiveRef = useRef<string | null>(activeNodeId);
	useEffect(() => {
		activeNodeIdLiveRef.current = activeNodeId;
	}, [activeNodeId]);

	const selectNode = useCallback(
		(nodeId: string | null, keepPopups = false) => {
			activeNodeIdLiveRef.current = nodeId;
			setHoveredNodePosition(null);
			// Close the connection card and clear its highlight when selecting a node.
			setSelectedSemanticEdgeId(null);
			setHighlightedPath(null);
			if (!keepPopups) {
				setRelationshipsNodeId(null);
				setDataDetailsType(null);
				setColumnAttributesNodeId(null);
				setSqlAttributesNodeId(null);
			}
			setActiveNodeId(nodeId);
			let nextUrl = '/exploration';
			if (layer === ExplorationLayer.Data) {
				nextUrl = nodeId
					? `/exploration?view=data&dataId=${encodeURIComponent(nodeId)}`
					: '/exploration?view=data';
			} else if (nodeId) {
				nextUrl = `/exploration?semanticId=${encodeURIComponent(nodeId)}`;
			}
			router.replace(nextUrl, { scroll: false });
			// No `controllerRef.current?.refresh()` here: `GraphCanvas`'s own
			// `activeNodeId` prop-sync effect already refreshes once the ref
			// its node/edge reducers actually read is updated (see that
			// effect's own comment). Calling `refresh()` from here instead
			// would fire *before* `setActiveNodeId` above has committed and
			// that effect has run — repainting with the *previous* node's id
			// still in the ref — and, whenever the force simulation has
			// already settled, nothing else would ever repaint over that
			// stale frame afterwards. That's what made picking a search
			// result (or an expansion's "Focus" button) visually keep the
			// ring on whatever was selected *before*, one pick behind.
			// Bring the newly-selected node into view — most relevant when
			// it was picked from the search dropdown or a deep link rather
			// than clicked directly on the visible canvas, since it may
			// otherwise sit off-screen with no visual indication it was
			// actually selected.
			if (nodeId != null) {
				controllerRef.current?.focusNode(nodeId);
			}
		},
		[layer, router],
	);

	const clearSelectedColumn = useCallback(() => {
		const id = activeNodeIdLiveRef.current;
		if (id != null && expandedNodesById.get(id)?.kind === 'column') selectNode(null);
	}, [expandedNodesById, selectNode]);

	const toggleKind = (kind: NodeType) => {
		// Hiding columns keeps the expansion cached, but not its selection or URL.
		if (kind === 'column' && !hiddenKinds.has(kind)) clearSelectedColumn();
		setHiddenKinds((current) => {
			const next = new Set(current);
			if (!next.delete(kind)) next.add(kind);
			return next;
		});
	};
	const toggleSettingsKind = (kind: NodeType) => {
		if (!isTermAttributeKind(kind)) {
			toggleKind(kind);
			return;
		}
		const enable = !autoRevealAttributeKinds.has(kind);
		setAutoRevealAttributeKinds((current) => {
			const next = new Set(current);
			if (enable) next.add(kind);
			else next.delete(kind);
			return next;
		});
		setHiddenKinds((current) => {
			const next = new Set(current);
			if (enable) next.delete(kind);
			else next.add(kind);
			return next;
		});
	};

	// Undo/redo history of the selected node (null = nothing selected). A click or a search pick
	// records where the selection was; undo and redo step through those without recording.
	const undoStackRef = useRef<(string | null)[]>([]);
	const redoStackRef = useRef<(string | null)[]>([]);
	const [historySizes, setHistorySizes] = useState({ undo: 0, redo: 0 });
	const syncHistorySizes = useCallback(() => {
		setHistorySizes({
			undo: undoStackRef.current.length,
			redo: redoStackRef.current.length,
		});
	}, []);

	const handleSelectNode = useCallback(
		(nodeId: string | null, keepPopups = false) => {
			const previous = activeNodeIdLiveRef.current;
			if (previous !== nodeId) {
				undoStackRef.current.push(previous);
				redoStackRef.current = [];
				syncHistorySizes();
			}
			selectNode(nodeId, keepPopups);
		},
		[selectNode, syncHistorySizes],
	);

	// The node ids on the canvas right now, so history can skip a node a collapse removed.
	const graphNodeIdsLiveRef = useRef<ReadonlySet<string>>(new Set());
	// Pops the nearest entry that can still be selected (nothing selected always can).
	const popSelectable = (stack: (string | null)[]): { found: boolean; target: string | null } => {
		while (stack.length > 0) {
			const candidate = stack.pop() ?? null;
			if (candidate == null || graphNodeIdsLiveRef.current.has(candidate)) {
				return { found: true, target: candidate };
			}
		}
		return { found: false, target: null };
	};

	const handleUndo = useCallback(() => {
		const { found, target } = popSelectable(undoStackRef.current);
		if (!found) {
			syncHistorySizes();
			return;
		}
		redoStackRef.current.push(activeNodeIdLiveRef.current);
		syncHistorySizes();
		selectNode(target);
	}, [selectNode, syncHistorySizes]);

	const handleRedo = useCallback(() => {
		const { found, target } = popSelectable(redoStackRef.current);
		if (!found) {
			syncHistorySizes();
			return;
		}
		undoStackRef.current.push(activeNodeIdLiveRef.current);
		syncHistorySizes();
		selectNode(target);
	}, [selectNode, syncHistorySizes]);

	// Cmd/Ctrl+Z and Shift+Cmd/Ctrl+Z, except while typing in a field.
	useEffect(() => {
		const onKeyDown = (event: KeyboardEvent) => {
			if (!(event.metaKey || event.ctrlKey) || event.key.toLowerCase() !== 'z') return;
			const target = event.target as HTMLElement | null;
			if (target?.closest('input, textarea, select, [contenteditable="true"]')) return;
			event.preventDefault();
			if (event.shiftKey) handleRedo();
			else handleUndo();
		};
		window.addEventListener('keydown', onKeyDown);
		return () => window.removeEventListener('keydown', onKeyDown);
	}, [handleUndo, handleRedo]);

	// Reads the real hop chain behind a clicked semantic edge for the Relationship pop-up.
	// Nothing is added to the graph: the pop-up lists the chain, the canvas only
	// spotlights the two terms and the line.
	const loadSemanticLinkPath = useCallback(
		async (sourceTermId: string, targetTermId: string, edgeId: string) => {
			// Only the newest lookup of an edge may commit, so an older one that settles
			// later cannot overwrite its hops or flag it as failed.
			const ticket = (hopLookupTicketsRef.current.get(edgeId) ?? 0) + 1;
			hopLookupTicketsRef.current.set(edgeId, ticket);
			setFailedHopEdgeIds((previous) => {
				if (!previous.has(edgeId)) return previous;
				const next = new Set(previous);
				next.delete(edgeId);
				return next;
			});
			const response = await explorationApi.getSemanticLinkPath(sourceTermId, targetTermId);
			if (hopLookupTicketsRef.current.get(edgeId) !== ticket) return;
			if (response.error) {
				setFailedHopEdgeIds((previous) => new Set(previous).add(edgeId));
				return;
			}
			const hops = response.data?.hops ?? [];
			setConnectionHopsByEdgeId((previous) => {
				const next = new Map(previous);
				next.set(edgeId, hops);
				return next;
			});
		},
		[],
	);

	// Only ever fires for a Semantic-layer (Term↔Term) edge. Clicking one opens its
	// Relationship pop-up; clicking the same line again closes it.
	const handleSelectEdge = useCallback(
		(edgeId: string) => {
			setActiveNodeId(null);
			if (selectedSemanticEdgeIdRef.current === edgeId) {
				setSelectedSemanticEdgeId(null);
				setHighlightedPath(null);
				return;
			}

			setSelectedSemanticEdgeId(edgeId);
			const link = semanticGraph.links.find(
				(candidate) => `${candidate.source}:${candidate.target}` === edgeId,
			);
			if (link == null) {
				setHighlightedPath(null);
				return;
			}
			setHighlightedPath({ nodeIds: [link.source, link.target], edgeKeys: [edgeId] });
			void loadSemanticLinkPath(link.source, link.target, edgeId);
		},
		[semanticGraph.links, loadSemanticLinkPath],
	);

	// A press outside the Related Terms pop-up closes only the pop-up. The canvas click that follows
	// such a press would also deselect the node (closing its info card), so that one click is skipped.
	const popupPressAtRef = useRef(0);
	const relationshipsOpen = relationshipsNodeId != null;
	useEffect(() => {
		if (!relationshipsOpen) return;
		const notePress = (event: PointerEvent) => {
			if (
				event.target instanceof Element &&
				event.target.closest('[role="dialog"]') != null
			) {
				return;
			}
			popupPressAtRef.current = performance.now();
		};
		document.addEventListener('pointerdown', notePress, true);
		return () => document.removeEventListener('pointerdown', notePress, true);
	}, [relationshipsOpen]);
	const handleStageSelect = useCallback(
		(nodeId: string | null) => {
			if (nodeId == null && performance.now() - popupPressAtRef.current < 600) {
				// Consumed: only the click that dismissed the pop-up is swallowed.
				popupPressAtRef.current = 0;
				return;
			}
			handleSelectNode(nodeId);
		},
		[handleSelectNode],
	);

	const clearGraphInteraction = useCallback(() => {
		setActiveNodeId(null);
		setHoveredNodePosition(null);
		setSelectedSemanticEdgeId(null);
		setHighlightedPath(null);
		setRelationshipsNodeId(null);
		setDataDetailsType(null);
		setColumnAttributesNodeId(null);
		setSqlAttributesNodeId(null);
		revealedAttributeKeysRef.current.clear();
		revealRequestsRef.current.clear();
		revealBatchRef.current?.clear();
		setLimitNoticeDismissed(false);
		setGraphLimitNoticeDismissed(false);
		undoStackRef.current = [];
		redoStackRef.current = [];
		setHistorySizes({ undo: 0, redo: 0 });
		setExpandedNodesById(new Map());
		setConnectionHopsByEdgeId(new Map());
	}, []);

	const handleToggleLayer = useCallback(() => {
		setSearch('');
		setPickedSearchNodeId(null);
		setHiddenSchemaIds(new Set());
		clearGraphInteraction();
		router.replace(
			layer === ExplorationLayer.Semantic ? '/exploration?view=data' : '/exploration',
			{ scroll: false },
		);
	}, [clearGraphInteraction, layer, router]);

	const handleDatabaseFilterChange = useCallback(
		(next: string | null) => {
			setSelectedDatabaseId(next);
			clearGraphInteraction();
			router.replace(
				layer === ExplorationLayer.Data ? '/exploration?view=data' : '/exploration',
				{ scroll: false },
			);
		},
		[clearGraphInteraction, layer, router],
	);

	// Reset also clears the database filter, through the same cleanup as picking one.
	const handleReset = useCallback(() => {
		handleResetSettings();
		if (selectedDatabaseId != null) handleDatabaseFilterChange(null);
		else if (layer === ExplorationLayer.Data) clearSelectedColumn();
	}, [
		handleResetSettings,
		handleDatabaseFilterChange,
		selectedDatabaseId,
		layer,
		clearSelectedColumn,
	]);

	const handleControllerChange = useCallback((nextController: GraphController | null) => {
		controllerRef.current = nextController;
		// A replacement canvas owns none of the previous canvas's work.
		revealedAttributeKeysRef.current.clear();
		revealRequestsRef.current.clear();
		revealBatchRef.current?.clear();
		setController(nextController);
	}, []);
	const handleHoverNode = useCallback((hoveredNode: HoveredNode | null) => {
		setHoveredNodePosition(hoveredNode);
	}, []);
	// Data layer: the connection under the cursor ("View Connection" tooltip) and the one
	// whose query details are open.
	const [hoveredEdgePosition, setHoveredEdgePosition] = useState<HoveredNode | null>(null);
	const [connectionEdgeId, setConnectionEdgeId] = useState<string | null>(null);

	const graph = layer === ExplorationLayer.Semantic ? semanticGraph : dataGraph;
	const connectionLink = useMemo(
		() =>
			connectionEdgeId == null
				? null
				: (dataGraph.links.find(
						(link) => `${link.source}:${link.target}` === connectionEdgeId,
					) ?? null),
		[connectionEdgeId, dataGraph.links],
	);
	const connectionTables = useMemo(
		() =>
			connectionLink == null
				? []
				: dataGraph.nodes.filter(
						(node): node is ExplorationDataNode =>
							node.layer === ExplorationLayer.Data &&
							(node.id === connectionLink.source ||
								node.id === connectionLink.target),
					),
		[connectionLink, dataGraph.nodes],
	);
	const hasDynamicTables = useMemo(
		() =>
			dataGraph.nodes.some(
				(node) =>
					node.layer === ExplorationLayer.Data &&
					node.nodeType === TableType.DYNAMIC_TABLE,
			),
		[dataGraph.nodes],
	);
	const hasMaterializedViews = useMemo(
		() =>
			dataGraph.nodes.some(
				(node) =>
					node.layer === ExplorationLayer.Data &&
					node.nodeType === TableType.MATERIALIZED_VIEW,
			),
		[dataGraph.nodes],
	);
	// Data layer: objects carrying every tag chosen in Settings; null while none is set.
	const matchingDataIds = useMemo(() => {
		if (layer !== ExplorationLayer.Data || selectedTagIds.length === 0) return null;
		const hasEveryTag = (tagIds: string[] | undefined) =>
			selectedTagIds.every((tagId) => tagIds?.includes(tagId));
		const ids = new Set<string>();
		graph.nodes.forEach((node) => {
			if (node.layer === ExplorationLayer.Data && hasEveryTag(node.tagIds)) ids.add(node.id);
		});
		return ids;
	}, [layer, selectedTagIds, graph.nodes]);

	// Bulk loading applies only to parents left on the canvas after filtering, not to
	// omitted API results or to the attributes/columns that this feature adds.
	const visibleBaseNodes = useMemo(
		() =>
			graph.nodes.filter((node) =>
				node.layer === ExplorationLayer.Semantic
					? !hiddenKinds.has('term') && !isTermExcluded(node.id, matchingTermIds)
					: !hiddenKinds.has(dataNodeKind(node.nodeType)) &&
						!hiddenSchemaIds.has(node.schemaId) &&
						(matchingDataIds == null || matchingDataIds.has(node.id)),
			),
		[graph.nodes, hiddenKinds, hiddenSchemaIds, matchingTermIds, matchingDataIds],
	);
	const visibleBaseNodeIds = useMemo(
		() => new Set(visibleBaseNodes.map(({ id }) => id)),
		[visibleBaseNodes],
	);
	const allowBulkReveal =
		(!hasTermFilters || matchingTermIds != null) &&
		isBulkRevealAvailable(
			visibleBaseNodes.length,
			graph.hasMoreNodes,
			visibleBaseNodes.length < graph.nodes.length,
		);
	const pruneBulkReveals = useCallback(
		(activeController: GraphController, keep: (kind: string, parentId: string) => boolean) => {
			const originsToRemove: string[] = [];
			revealedAttributeKeysRef.current.forEach((key) => {
				const separator = key.indexOf(':');
				if (keep(key.slice(0, separator), key.slice(separator + 1))) return;
				// Revoke in-flight requests before dropping a finished reveal.
				revealedAttributeKeysRef.current.delete(key);
				revealRequestsRef.current.delete(key);
				originsToRemove.push(`reveal:${key}`);
			});
			if (originsToRemove.length === 0) return;
			const removedIds = activeController.removeExpansions(originsToRemove);
			if (removedIds.size === 0) return;
			setExpandedNodesById((previous) => {
				const next = new Map(previous);
				removedIds.forEach((id) => next.delete(id));
				return next;
			});
			if (activeNodeIdRef.current != null && removedIds.has(activeNodeIdRef.current)) {
				// Not a history entry: the node is gone, but the URL must stop naming it.
				selectNode(null);
			}
		},
		[selectNode],
	);
	// Kinds currently on the canvas (base nodes plus expansions), for the legend.
	const [kindCountsState, setVisibleKindCounts] = useState<Partial<Record<NodeType, number>>>({});
	useEffect(() => controller?.subscribeNodeKinds(setVisibleKindCounts), [controller]);
	const visibleKindCounts = controller == null ? {} : kindCountsState;

	const revealColumnAttributes = canAutoRevealAttributes(
		'columnAttribute',
		autoRevealAttributeKinds,
		hiddenKinds,
	);
	const revealSqlAttributes = canAutoRevealAttributes(
		'sqlAttribute',
		autoRevealAttributeKinds,
		hiddenKinds,
	);
	const revealColumns = allowBulkReveal && !hiddenKinds.has('column');
	useLayoutEffect(() => {
		// A scheduled frame must see the latest committed settings, even before passive effects prune.
		canCommitRevealRef.current = (kind, parentId) =>
			allowBulkReveal &&
			visibleBaseNodeIds.has(parentId) &&
			(layer === ExplorationLayer.Data
				? kind === 'column' && revealColumns
				: kind === 'columnAttribute'
					? revealColumnAttributes
					: kind === 'sqlAttribute' && revealSqlAttributes);
	}, [
		allowBulkReveal,
		layer,
		revealColumnAttributes,
		revealColumns,
		revealSqlAttributes,
		visibleBaseNodeIds,
	]);
	useEffect(() => {
		if (
			controller == null ||
			layer !== ExplorationLayer.Semantic ||
			loadedSemanticDatabaseIdRef.current !== selectedDatabaseId
		) {
			return;
		}
		if (autoRevealAttributeKinds.size === 0 && revealedAttributeKeysRef.current.size === 0) {
			return;
		}
		pruneBulkReveals(
			controller,
			(kind, termId) =>
				!isTermAttributeKind(kind) ||
				(allowBulkReveal &&
					autoRevealAttributeKinds.has(kind) &&
					visibleBaseNodeIds.has(termId)),
		);
		if (!allowBulkReveal) return;
		visibleBaseNodeIds.forEach((termId) => {
			if (revealColumnAttributes) void revealTermAttributes(termId, 'columnAttribute');
			if (revealSqlAttributes) void revealTermAttributes(termId, 'sqlAttribute');
		});
	}, [
		controller,
		layer,
		selectedDatabaseId,
		allowBulkReveal,
		visibleBaseNodeIds,
		autoRevealAttributeKinds,
		revealColumnAttributes,
		revealSqlAttributes,
		revealTermAttributes,
		pruneBulkReveals,
	]);
	// Likewise the Columns toggle on the Data layer, for visible base tables and views.
	useEffect(() => {
		if (
			controller == null ||
			layer !== ExplorationLayer.Data ||
			loadedDatabaseIdRef.current !== selectedDatabaseId
		) {
			return;
		}
		if (!revealColumns && revealedAttributeKeysRef.current.size === 0) return;
		pruneBulkReveals(
			controller,
			(kind, tableId) =>
				kind !== 'column' || (allowBulkReveal && visibleBaseNodeIds.has(tableId)),
		);
		if (!revealColumns) return;
		visibleBaseNodes.forEach((node) => {
			if (node.layer === ExplorationLayer.Data) void revealTableColumns(node);
		});
	}, [
		controller,
		layer,
		visibleBaseNodes,
		visibleBaseNodeIds,
		selectedDatabaseId,
		allowBulkReveal,
		revealColumns,
		revealTableColumns,
		pruneBulkReveals,
	]);
	const dataIsLoading = layer === ExplorationLayer.Semantic ? semanticLoading : dataLoading;
	// The first load shows the loader at once: the page has nothing else to show, so a
	// delay would only leave it blank. Later reloads use the delay to avoid a flash.
	const [firstLoadDone, setFirstLoadDone] = useState(false);
	if (!firstLoadDone && !dataIsLoading) setFirstLoadDone(true);
	const { busy: loading, visible: loaderVisible } = useDelayedLoader(
		dataIsLoading,
		firstLoadDone ? LOADER_DELAY_MS : 0,
		LOADER_MIN_MS,
	);
	const error = layer === ExplorationLayer.Semantic ? semanticError : dataError;

	const filteredNodes = useMemo(() => {
		const query = search.trim().toLowerCase();
		if (query === '' || pickedSearchNodeId != null) return [];
		return graph.nodes.filter((node) => node.name.toLowerCase().includes(query));
	}, [graph.nodes, search, pickedSearchNodeId]);

	const activeNode = useMemo(
		() => graph.nodes.find((node) => node.id === activeNodeId) ?? null,
		[activeNodeId, graph.nodes],
	);
	// The side panel also supports columns and attributes revealed by Settings.
	const activeExpansionEntity = useMemo(
		() =>
			activeNode == null && activeNodeId != null
				? (expandedNodesById.get(activeNodeId) ?? null)
				: null,
		[activeNode, activeNodeId, expandedNodesById],
	);
	// Look for related objects in either layer.
	const relationshipsNode = useMemo(
		() =>
			dataGraph.nodes.find((node) => node.id === relationshipsNodeId) ??
			semanticGraph.nodes.find((node) => node.id === relationshipsNodeId) ??
			null,
		[dataGraph.nodes, semanticGraph.nodes, relationshipsNodeId],
	);
	// Includes nodes revealed by Settings so they can be focused and selected.
	const graphNodeIds = useMemo(
		() => new Set([...graph.nodes.map((node) => node.id), ...expandedNodesById.keys()]),
		[graph.nodes, expandedNodesById],
	);
	// History may only land on a node the canvas shows: visible base nodes plus revealed ones.
	useEffect(() => {
		const visibleIds = new Set(visibleBaseNodeIds);
		for (const [id, { kind }] of expandedNodesById) {
			if (kind !== 'connection' && !hiddenKinds.has(kind)) visibleIds.add(id);
		}
		graphNodeIdsLiveRef.current = visibleIds;
	}, [visibleBaseNodeIds, expandedNodesById, hiddenKinds]);
	// Attribute Columns/SQL Attributes only ever belong to a Term, so these
	// two look themselves up directly in `semanticGraph` — unlike
	// `relationshipsNode` above, there's no Data-layer counterpart to also
	// check.
	const columnAttributesNode = useMemo(
		() => semanticGraph.nodes.find((node) => node.id === columnAttributesNodeId) ?? null,
		[columnAttributesNodeId, semanticGraph.nodes],
	);
	const sqlAttributesNode = useMemo(
		() => semanticGraph.nodes.find((node) => node.id === sqlAttributesNodeId) ?? null,
		[semanticGraph.nodes, sqlAttributesNodeId],
	);
	const hoveredNode = useMemo(
		() => graph.nodes.find((node) => node.id === hoveredNodePosition?.id) ?? null,
		[graph.nodes, hoveredNodePosition?.id],
	);
	const selectedSemanticEdge = useMemo(
		() =>
			graph.links.find(
				(link) => `${link.source}:${link.target}` === selectedSemanticEdgeId,
			) ?? null,
		[graph.links, selectedSemanticEdgeId],
	);
	// Memoized (rather than plain `const`s recomputed every render) since
	// `graph.nodes` is typically hundreds of nodes and every hover move
	// re-renders this component via `handleHoverNode`'s `setHoveredNodePosition`
	// — without this, moving the mouse re-scanned it twice on every single
	// frame for a value that only actually changes when the graph itself or
	// the selected connection does.
	const semanticEdgeSourceName = useMemo(
		() => graph.nodes.find((node) => node.id === selectedSemanticEdge?.source)?.name ?? '',
		[graph.nodes, selectedSemanticEdge],
	);
	const semanticEdgeTargetName = useMemo(
		() => graph.nodes.find((node) => node.id === selectedSemanticEdge?.target)?.name ?? '',
		[graph.nodes, selectedSemanticEdge],
	);
	// The `connection`-kind entity `ActiveExpansionCard` shows for a clicked
	// Semantic-layer edge — reuses that same card/kind (see its own
	// `ExpansionEntityKind` doc comment) for one consistent card shape
	// across every Exploration side panel. A Data-layer (Table↔Table) edge
	// no longer shows anything on click at all (see `buildGraphologyGraph`
	// in `GraphCanvas.tsx`). `viewHref` is never read: the card skips its
	// own "View" button entirely for this kind.
	const activeSemanticConnectionEntity: ExpansionEntity | null = useMemo(
		() =>
			selectedSemanticEdge == null
				? null
				: {
						id: selectedSemanticEdgeId ?? '',
						kind: 'connection',
						name: `${semanticEdgeSourceName} ↔ ${semanticEdgeTargetName}`,
						description: null,
						viewHref: '',
						relationshipTypes: selectedSemanticEdge.relationshipTypes,
						connectionHops:
							selectedSemanticEdgeId != null
								? (connectionHopsByEdgeId.get(selectedSemanticEdgeId) ?? null)
								: null,
						connectionSource: {
							id: selectedSemanticEdge.source,
							name: semanticEdgeSourceName,
						},
						connectionTarget: {
							id: selectedSemanticEdge.target,
							name: semanticEdgeTargetName,
						},
					},
		[
			selectedSemanticEdge,
			selectedSemanticEdgeId,
			semanticEdgeSourceName,
			semanticEdgeTargetName,
			connectionHopsByEdgeId,
		],
	);

	// Counts every Data-layer node's `nodeType` in one pass over `graph.nodes`
	// rather than the bottom-right legend running its own separate
	// `graph.nodes.filter(...).length` per `TableType` (multiple full scans) —
	// same "recomputed on every hover" waste `semanticEdgeSourceName`/
	// `semanticEdgeTargetName` above had, since this component re-renders on
	// every `handleHoverNode` call. Only actually used by the Data-layer
	// legend below, so it skips the scan entirely on the Semantic layer.
	const dataLayerTableTypeCounts = useMemo(() => {
		if (layer !== ExplorationLayer.Data) return null;
		const counts: Record<TableType, number> = {
			[TableType.BASE_TABLE]: 0,
			[TableType.VIEW]: 0,
			[TableType.MATERIALIZED_VIEW]: 0,
			[TableType.DYNAMIC_TABLE]: 0,
		};
		graph.nodes.forEach((node) => {
			if (node.layer === ExplorationLayer.Data) counts[node.nodeType] += 1;
		});
		return counts;
	}, [graph.nodes, layer]);

	const settingsSchemas = useMemo<SettingsSchema[]>(() => {
		if (layer !== ExplorationLayer.Data) return [];
		const byId = new Map<string, SettingsSchema>();
		graph.nodes.forEach((node) => {
			if (node.layer === ExplorationLayer.Data && !byId.has(node.schemaId)) {
				byId.set(node.schemaId, { id: node.schemaId, name: node.schemaName });
			}
		});
		return [...byId.values()].sort((a, b) => a.name.localeCompare(b.name));
	}, [graph.nodes, layer]);

	// Filtering the canvas does not bring back objects omitted from the server response.
	const graphLimitNotice =
		!loading && error == null && !graphLimitNoticeDismissed && graph.hasMoreNodes;
	const graphObjectLabel = layer === ExplorationLayer.Semantic ? 'terms' : 'data objects';
	const attributeLimitNotice =
		!limitNoticeDismissed &&
		(layer === ExplorationLayer.Semantic
			? !hiddenKinds.has('columnAttribute') || !hiddenKinds.has('sqlAttribute')
			: revealColumns);

	// Dot Grid (design system): 2px dots on a 6px pitch, first dot centred at (1,1),
	// hence the -2px offset from the tile's own centre.
	const graphBackground = !showGrid
		? 'bg-surface-header dark:bg-surface-system'
		: 'bg-surface-header bg-[radial-gradient(circle,#e9eaea_1px,transparent_1px)] bg-[size:6px_6px] bg-[position:-2px_-2px] dark:bg-surface-system dark:bg-[radial-gradient(circle,#1b1b1d_1px,transparent_1px)]';

	return (
		<main className={`relative h-full min-h-0 w-full overflow-hidden ${graphBackground}`}>
			{graphLimitNotice ? (
				<ExplorationAlertHeader
					label="Graph limit:"
					text={`Only the first ${graph.nodes.length} ${graphObjectLabel} are loaded. Filters apply to those results. Select a database to load its full graph.`}
					onDismiss={() => setGraphLimitNoticeDismissed(true)}
				/>
			) : (
				attributeLimitNotice && (
					<ExplorationAlertHeader
						label="Limit:"
						text={
							layer === ExplorationLayer.Semantic
								? `Attributes are shown up to ${TERM_COLUMN_ATTRIBUTE_EXPAND_LIMIT} per term, so a term with more shows only the first ones. Open a term to see them all.`
								: `Columns are shown up to ${COLUMN_EXPAND_LIMIT} per table, so a table with more shows only the first ones. Open a table to see them all.`
						}
						onDismiss={() => setLimitNoticeDismissed(true)}
					/>
				)
			)}
			{/* `pointer-events-none` on the row (re-enabled per child below) so the
			empty space `justify-between` leaves in the middle of this strip lets
			clicks/drags on the canvas through to Sigma instead of being swallowed
			by this absolutely-positioned row's own invisible hit box — otherwise
			any node whose top edge falls under this strip becomes undraggable. */}
			<div
				className={`pointer-events-none absolute left-4 right-4 z-20 flex items-start justify-between gap-4 ${graphLimitNotice || attributeLimitNotice ? 'top-14' : 'top-4'}`}
			>
				<div className="pointer-events-auto flex items-start gap-2">
					<div className="relative w-[262px]">
						<InputsSearch
							className="h-10! shadow-menu"
							value={search}
							onChange={(next) => {
								const wasPicked = pickedSearchNodeId != null;
								setSearch(next);
								setPickedSearchNodeId(null);
								// The X on a picked name also drops that node's selection.
								if (wasPicked && next === '') handleSelectNode(null);
							}}
							placeholder={
								layer === ExplorationLayer.Semantic
									? 'Search terms…'
									: 'Search data objects…'
							}
							aria-label={
								layer === ExplorationLayer.Semantic
									? 'Search terms in exploration'
									: 'Search data objects in exploration'
							}
						/>
						{filteredNodes.length > 0 && (
							<ul className="absolute top-12 max-h-[calc(100dvh-8.5rem)] w-full overflow-y-auto rounded-lg bg-[var(--color-menu-surface)] py-1.5 shadow-menu">
								{filteredNodes.map((node) => (
									<li key={node.id}>
										{/* AO "Dropdown Menus" / "Menu Items" (Icon), as in `PopoverMenu`. */}
										<button
											type="button"
											className="flex w-full cursor-pointer items-center gap-1 px-3 py-1 text-left text-sm text-body hover:bg-action-light-hover hover:text-action-text"
											onClick={() => {
												setSearch(node.name);
												setPickedSearchNodeId(node.id);
												handleSelectNode(node.id);
											}}
										>
											<Icon
												name={
													node.layer === ExplorationLayer.Semantic
														? IconName.Terms
														: catalogNodeInfo[node.nodeType].icon
												}
												className="h-6 w-6 shrink-0"
											/>
											<span className="min-w-0 truncate">
												<HighlightedMatch text={node.name} query={search} />
											</span>
										</button>
									</li>
								))}
							</ul>
						)}
					</div>
					<ViewToggle layer={layer} onToggle={handleToggleLayer} />
					<UndoRedoControls
						canUndo={historySizes.undo > 0}
						canRedo={historySizes.redo > 0}
						onUndo={handleUndo}
						onRedo={handleRedo}
					/>
				</div>
				<div className="pointer-events-auto flex items-start gap-2">
					<ZoomControls controller={controller} />
					<ExplorationSettings
						isDataLayer={layer === ExplorationLayer.Data}
						selectedDatabaseId={selectedDatabaseId}
						onSelectedDatabaseIdChange={handleDatabaseFilterChange}
						selectedCertifications={selectedCertifications}
						onSelectedCertificationsChange={setSelectedCertifications}
						selectedTagIds={selectedTagIds}
						onSelectedTagIdsChange={setSelectedTagIds}
						schemas={settingsSchemas}
						hiddenSchemaIds={hiddenSchemaIds}
						onHiddenSchemaIdsChange={setHiddenSchemaIds}
						hiddenKinds={hiddenKinds}
						autoRevealAttributeKinds={autoRevealAttributeKinds}
						allowBulkReveal={allowBulkReveal}
						hasMaterializedViews={hasMaterializedViews}
						hasDynamicTables={hasDynamicTables}
						onToggleKind={toggleSettingsKind}
						showDetails={showDetails}
						onShowDetailsChange={setShowDetails}
						showGrid={showGrid}
						onShowGridChange={setShowGrid}
						showEdges={showEdges}
						onShowEdgesChange={setShowEdges}
						onReset={handleReset}
					/>
				</div>
			</div>

			{loaderVisible && <ExplorationLoader overlay />}

			{!loading && error != null && (
				<div className="flex h-full items-center justify-center px-6 text-center">
					<div className="rounded-xl border border-error-bg bg-surface-default px-8 py-6 text-sm text-error-text shadow-lg dark:border-error-bg">
						Couldn&apos;t load exploration: {error}
					</div>
				</div>
			)}

			{!loading && error == null && graph.nodes.length === 0 && (
				<EmptyState
					variant={EmptyStateVariant.Borderless}
					icon={IconName.Exploration}
					title={
						layer === ExplorationLayer.Semantic
							? selectedDatabaseId !== null
								? 'No Terms Match This Filter'
								: 'No Terms Created Yet'
							: selectedDatabaseId !== null
								? 'No Data Objects Match This Filter'
								: 'No Data Objects Found'
					}
				/>
			)}

			{/* Mounts as soon as the data is in, under the loader, so the canvas is already drawn
			    when the loader's hold ends instead of leaving a blank page while it starts up. */}
			{!dataIsLoading && error == null && graph.nodes.length > 0 && (
				<GraphCanvas
					graph={graph}
					activeNodeId={activeNodeId}
					highlightedPath={highlightedPath}
					hiddenKinds={hiddenKinds}
					hiddenSchemaIds={hiddenSchemaIds}
					visibleTermIds={layer === ExplorationLayer.Semantic ? matchingTermIds : null}
					visibleDataIds={matchingDataIds}
					showDetails={showDetails}
					showEdges={showEdges}
					onSelectNode={handleStageSelect}
					onSelectEdge={handleSelectEdge}
					onClickNode={handleSelectNode}
					onHoverNode={handleHoverNode}
					onHoverEdge={setHoveredEdgePosition}
					onOpenConnection={setConnectionEdgeId}
					onControllerChange={handleControllerChange}
				/>
			)}

			{hoveredEdgePosition != null && (
				<div
					style={{ left: hoveredEdgePosition.x, top: hoveredEdgePosition.y }}
					className="pointer-events-none absolute z-30 rounded-lg border border-divider bg-surface-default dark:bg-surface-system px-2 py-1 text-xs whitespace-nowrap text-body shadow-menu"
				>
					View Connection
				</div>
			)}

			<Toast
				open={termFilterError !== null}
				message={termFilterError ?? ''}
				variant={ToastVariant.Error}
				onClose={() => setTermFilterError(null)}
			/>
			<ConnectionQueryModal
				link={connectionLink}
				tables={connectionTables}
				onClose={() => setConnectionEdgeId(null)}
			/>

			{hoveredNode != null && hoveredNodePosition != null && (
				<HoverNodeCard
					node={hoveredNode}
					x={hoveredNodePosition.x}
					y={hoveredNodePosition.y}
				/>
			)}

			{!loading && activeNode?.layer === ExplorationLayer.Semantic && (
				<ActiveTermCard
					key={activeNode.id}
					node={activeNode}
					onView={() => openInNewTab(`/terms?focus=${encodeURIComponent(activeNode.id)}`)}
					onShowRelationships={() => setRelationshipsNodeId(activeNode.id)}
					onShowColumnAttributes={() => setColumnAttributesNodeId(activeNode.id)}
					onShowSqlAttributes={() => setSqlAttributesNodeId(activeNode.id)}
					onShowTag={(tagId) => router.push(`/terms?tag=${encodeURIComponent(tagId)}`)}
					onShowTags={() => router.push('/settings/tags')}
				/>
			)}

			{!loading && activeNode?.layer === ExplorationLayer.Data && (
				<ActiveDataCard
					key={activeNode.id}
					node={activeNode}
					onView={() =>
						openInNewTab(
							`/data?focus=${encodeURIComponent(
								`${activeNode.databaseId}|${activeNode.schemaId}|${activeNode.id}`,
							)}`,
						)
					}
					onShowRelationships={() => setRelationshipsNodeId(activeNode.id)}
					onShowColumns={() => setDataDetailsType('columns')}
					onShowQueries={() => setDataDetailsType('queries')}
					onShowTerms={() => setDataDetailsType('terms')}
					onShowTags={() => router.push('/settings/tags')}
				/>
			)}

			{!loading && activeNode == null && activeExpansionEntity != null && (
				<ActiveExpansionCard
					key={activeExpansionEntity.id}
					node={activeExpansionEntity}
					onClose={() => handleSelectNode(null)}
					onView={() => openInNewTab(activeExpansionEntity.viewHref)}
					onOpen={openInNewTab}
				/>
			)}

			{!loading && (
				<div className="absolute bottom-4 right-4 z-20 flex max-w-[calc(100%-2rem)] flex-wrap items-center justify-end gap-2 rounded-lg border border-divider bg-surface-default px-3 py-2 shadow-menu">
					<span className="text-sm text-secondary">Viewing:</span>
					{layer === ExplorationLayer.Semantic ? (
						<>
							{legendKinds.map((item) => {
								const count = visibleKindCounts[item.kind];
								return count == null ? null : (
									<LegendItem
										key={item.kind}
										kind={item.kind}
										icon={item.icon}
										label={item.label}
										count={count}
										hidden={hiddenKinds.has(item.kind)}
										onToggle={() => toggleKind(item.kind)}
									/>
								);
							})}
						</>
					) : (
						<>
							{[
								{ type: TableType.BASE_TABLE, label: 'Tables' },
								{ type: TableType.DYNAMIC_TABLE, label: 'Dynamic Tables' },
								{ type: TableType.VIEW, label: 'Views' },
								{ type: TableType.MATERIALIZED_VIEW, label: 'Materialized' },
							].map((item) =>
								(dataLayerTableTypeCounts?.[item.type] ?? 0) > 0 ? (
									<LegendItem
										key={item.type}
										kind={dataNodeKind(item.type)}
										icon={catalogNodeInfo[item.type].icon}
										label={item.label}
										count={dataLayerTableTypeCounts?.[item.type] ?? 0}
										hidden={hiddenKinds.has(dataNodeKind(item.type))}
										onToggle={() => toggleKind(dataNodeKind(item.type))}
									/>
								) : null,
							)}
							{legendKinds
								.filter(
									(item) =>
										!isSquareKind(item.kind) &&
										(allowBulkReveal || item.kind !== 'column'),
								)
								.map((item) => {
									const count = visibleKindCounts[item.kind];
									return count == null ? null : (
										<LegendItem
											key={item.kind}
											kind={item.kind}
											icon={item.icon}
											label={item.label}
											count={count}
											hidden={hiddenKinds.has(item.kind)}
											onToggle={() => toggleKind(item.kind)}
										/>
									);
								})}
						</>
					)}
				</div>
			)}

			<RelationshipModal
				entity={activeSemanticConnectionEntity}
				failed={
					selectedSemanticEdgeId != null && failedHopEdgeIds.has(selectedSemanticEdgeId)
				}
				onRetry={() => {
					const entity = activeSemanticConnectionEntity;
					if (entity?.connectionSource == null || entity.connectionTarget == null) return;
					void loadSemanticLinkPath(
						entity.connectionSource.id,
						entity.connectionTarget.id,
						entity.id,
					);
				}}
				onClose={() => {
					// Closing the pop-up only deselects/un-highlights this connection,
					// same as closing a node's own card never collapses that node's
					// expansion. Collapsing a connection is only ever the explicit
					// toggle in `handleSelectEdge` (clicking the same edge again).
					setSelectedSemanticEdgeId(null);
					setHighlightedPath(null);
				}}
			/>
			<RelationshipsModal
				node={relationshipsNode}
				onClose={() => setRelationshipsNodeId(null)}
				onFocus={(nodeId) => handleSelectNode(nodeId, true)}
				focusableNodeIds={graphNodeIds}
			/>
			<DataDetailsModal
				target={activeNode?.layer === ExplorationLayer.Data ? activeNode : null}
				type={dataDetailsType}
				onClose={() => setDataDetailsType(null)}
			/>
			<ColumnAttributesModal
				term={columnAttributesNode}
				onClose={() => setColumnAttributesNodeId(null)}
			/>
			<SqlAttributesModal
				term={sqlAttributesNode}
				onClose={() => setSqlAttributesNodeId(null)}
			/>
		</main>
	);
};
