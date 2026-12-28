// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { rulesApi } from '@/api/rules';
import {
	globalSearchCountsFromResponse,
	globalSearchItemsFromResponse,
	searchApi,
} from '@/api/search';
import { Button } from '@/common/Button';
import { EmptyState, NoResults } from '@/common/EmptyState';
import {
	isTaggableSearchHit,
	SEARCH_TYPE_LABEL,
	searchObjectTypeFromHit,
} from '@/common/globalSearchMeta';
import {
	GlobalSearchResults,
	GlobalSearchResultsSkeleton,
	globalSearchItemKey,
} from '@/common/GlobalSearchResults';
import { QuickView } from './QuickView';
import {
	GlobalSearchTabs,
	GlobalSearchTabsSkeleton,
	isSearchObjectType,
	totalGlobalSearchCount,
} from '@/common/GlobalSearchTabs';
import { PageTitle } from '@/common/PageTitle';
import { RuleTagPopover } from '@/common/RuleTagPopover';
import { Popover } from '@/common/Popover';
import { PopoverAlign } from '@/enums/popover';
import { Icon, IconName } from '@/common/icons';
import { SortMenu } from '@/common/SortMenu';
import { Toast } from '@/common/Toast';
import { ToastVariant } from '@/enums/toast';
import { InputsSearch } from '@/common/InputsSearch';
import { RecentSearches } from '@/common/RecentSearches';
import { queuedDiscoverySearch } from '@/lib/queuedDiscoverySearch';
import { addRecentSearch, useRecentSearches } from '@/lib/recentSearches';
import { DEFAULT_DISCOVERY_FILTERS } from '@/constants/discovery';
import {
	GLOBAL_SEARCH_ALL_TAB,
	GLOBAL_SEARCH_MIN_QUERY_LENGTH,
	UNTAGGED_TAG_FILTER,
} from '@/constants/search';
import { ButtonTheme, Size } from '@/enums/button';
import { EmptyStateVariant } from '@/enums/emptyState';
import { TextMatchOption, type SearchObjectType } from '@/enums/search';
import { notifyRulesChanged } from '@/hooks/useRulesChanged';
import type {
	DiscoveryFilters,
	DiscoverySearch,
	DiscoverySortKey,
	SavedDiscovery,
} from '@/types/discovery';
import type { SortDirection } from '@/types/sortMenu';
import type { RuleTagDraft } from '@/types/rules';
import type {
	RecentSearch,
	CertificationFilter,
	DataTypeFilter,
	GlobalSearchItem,
	GlobalSearchRequest,
} from '@/types/search';
import {
	DiscoveryFiltersPanel,
	changedDiscoveryFilterCount,
	discoveryFiltersMatchNothing,
	discoveryFiltersNarrow,
	summarizeDiscoveryFilters,
} from './DiscoveryFiltersPanel';

const SORT_OPTIONS: { key: DiscoverySortKey; label: string }[] = [
	{ key: 'type', label: 'Type' },
	{ key: 'name', label: 'Name' },
	{ key: 'modified', label: 'Last Modified' },
];

/**
 * The loaded results in the order chosen: by kind (Term, Table, …) or name, or by last edit.
 * They re-order the list without another request, which is why they only reach the hits already
 * loaded. A hit with no edit
 * time sorts after every one that has one, in either direction.
 */
const sortItems = (
	items: GlobalSearchItem[],
	sortBy: DiscoverySortKey,
	direction: SortDirection,
): GlobalSearchItem[] => {
	const sign = direction === 'asc' ? 1 : -1;
	return [...items].sort((a, b) => {
		if (sortBy === 'type') {
			return (
				sign *
					SEARCH_TYPE_LABEL[searchObjectTypeFromHit(a)].localeCompare(
						SEARCH_TYPE_LABEL[searchObjectTypeFromHit(b)],
					) || (a.name ?? '').localeCompare(b.name ?? '')
			);
		}
		if (sortBy === 'name') return sign * (a.name ?? '').localeCompare(b.name ?? '');
		const left = a.modified ?? null;
		const right = b.modified ?? null;
		if (left === null || right === null) {
			return left === right ? 0 : left === null ? 1 : -1;
		}
		return sign * left.localeCompare(right);
	});
};

/**
 * The request behind one tab of results, and behind a rule saved from it.
 *
 * A tab other than All narrows to its own kind instead of the filter's, which
 * is a narrowing rather than a contradiction: the tabs are drawn from a count
 * taken with the filter applied, so the only tabs on offer are kinds the
 * filter already left standing.
 */
const discoveryRequest = (search: DiscoverySearch, tabId: string): GlobalSearchRequest => {
	const tabbed = tabId !== GLOBAL_SEARCH_ALL_TAB && isSearchObjectType(tabId);
	const f = search.filters;
	const { objects, description, tags, data } = f;

	return {
		search_term: search.term,
		text_match_option: TextMatchOption.Contains,
		filters: {
			description,
			// Sent rather than left to the backend's default, which happens to
			// agree: it is what the top bar's dialog sends, and the two have to
			// answer the same query with the same results.
			synonyms: true,
			tag_names: f.tagNames,
			// Null is "no narrowing" on both sides, and the request spells that
			// as an omitted field. An *empty* selection never reaches here —
			// the backend reads an empty list as every kind, the opposite of
			// what it means in the panel — so the caller answers that case
			// itself instead of asking; see `appliedMatchesNothing`.
			objects: tabbed ? [tabId] : (objects ?? undefined),
			tags: tags ?? undefined,
			data: data ?? undefined,
			// Every one of these is omitted at its default, so an untouched
			// panel sends exactly what it did before they existed — and a rule
			// saved from it stores no filter the person never set.
			owners: f.owners ?? undefined,
			modified: f.modified ?? undefined,
			documentation: f.documentation ?? undefined,
			data_types: (f.dataTypes as DataTypeFilter[] | null) ?? undefined,
			columns_count: f.columnsCount ?? undefined,
			certification: (f.certification as CertificationFilter[] | null) ?? undefined,
			attributes_count: f.attributesCount ?? undefined,
		},
	};
};

type DiscoveryResultsProps = {
	loading: boolean;
	searched: boolean;
	items: GlobalSearchItem[];
	query: string;
	descriptionSearched: boolean;
	error: string | null;
	onRetry: () => void;
	onSelect: (item: GlobalSearchItem) => void;
	selectedKey: string | null;
	/** Searches to offer before anything has been searched. */
	recentSearches: readonly RecentSearch[];
	onSelectRecent: (search: RecentSearch) => void;
	/** A result's link was followed to its own page. */
	onNavigate: () => void;
};

const DiscoveryResults = ({
	loading,
	searched,
	items,
	query,
	descriptionSearched,
	error,
	onRetry,
	onSelect,
	selectedKey,
	recentSearches,
	onSelectRecent,
	onNavigate,
}: DiscoveryResultsProps) => {
	if (loading) return <GlobalSearchResultsSkeleton className="px-5 pt-1 pb-5" />;

	if (error !== null) {
		return (
			<EmptyState
				variant={EmptyStateVariant.Borderless}
				title="Search Is Unavailable"
				description={error}
				action={{ label: 'Try Again', onClick: onRetry }}
			/>
		);
	}

	if (items.length > 0) {
		// A result here is a link to another page rather than a row inside a
		// dialog, so there is nothing for it to dismiss on the way out.
		return (
			<GlobalSearchResults
				items={items}
				query={query}
				descriptionSearched={descriptionSearched}
				onNavigate={onNavigate}
				showGoTo
				onSelect={onSelect}
				selectedKey={selectedKey}
				className="px-5 pt-1 pb-5"
			/>
		);
	}

	// Before any search the design offers the searches already run, as a card on the page.
	if (!searched && recentSearches.length > 0) {
		return (
			<RecentSearches
				searches={recentSearches}
				onSelect={onSelectRecent}
				className="mx-5 my-1 rounded-lg border border-divider"
			/>
		);
	}

	// The design's animated search illustration, captioned for the two ways of
	// arriving at it: before any search, and after one that found nothing.
	return (
		<NoResults
			className="h-full pb-0!"
			message={
				searched
					? query.trim() === ''
						? 'We’re sorry, we couldn’t find results matching these filters'
						: `We’re sorry, we couldn’t find results for your search “${query}”`
					: 'Search data objects, semantic objects, tags, your items, # and more...'
			}
		/>
	);
};

/**
 * The search a `?q=` arrives as, or null for a term too short to run.
 *
 * Always at the panel's defaults, which is what makes the handover honest: the
 * dialog searches with no narrowing, so the page it hands over to has to open
 * with none either — landing on a narrowed view of somebody else's search
 * would report fewer hits than the dialog just showed.
 */
const openingSearch = (term: string): DiscoverySearch | null => {
	const trimmed = term.trim();
	if (trimmed.length < GLOBAL_SEARCH_MIN_QUERY_LENGTH) return null;
	return { term: trimmed, filters: DEFAULT_DISCOVERY_FILTERS };
};

/** A queued recent search as the search it ran as, or null when it could not run now. */
const queuedOpeningSearch = (search: RecentSearch): DiscoverySearch | null => {
	const filters = search.filters ?? DEFAULT_DISCOVERY_FILTERS;
	const term = search.term.trim();
	const browsing = term === '' && discoveryFiltersNarrow(filters);
	return browsing || term.length >= GLOBAL_SEARCH_MIN_QUERY_LENGTH ? { term, filters } : null;
};

const SEARCH_DEBOUNCE_MS = 350;

let savedDiscovery: SavedDiscovery | null = null;

export type DiscoveryViewProps = {
	/**
	 * A search to open on, from `?q=` — the term the top bar's dialog was
	 * showing results for when Advanced Search was pressed.
	 */
	initialQuery?: string;
	/**
	 * A token that differs on every hand-over, from `?n=`. It lets the view take
	 * over a search whose term is the one already on screen, which `initialQuery`
	 * alone cannot tell apart from no navigation at all.
	 */
	handoverId?: string;
	hiddenSearchTypes?: readonly SearchObjectType[];
};

/**
 * Discovery: the global search as a page of its own, with the filters it
 * accepts beside it.
 *
 * Searches as the term is typed or a filter is changed, after a short pause so
 * that every keystroke or tick of a filter is not a query of its own; the X in
 * the field (or emptying it) goes back to the empty page at once. Enter runs
 * the search without waiting.
 *
 * An `initialQuery` is searched on arrival, because it was already searched
 * elsewhere: arriving with results is the point of coming here from the
 * dialog. It is applied in the initial state rather than by an effect,
 * so there is no first paint with the term in the field and nothing beneath it.
 */
export const DiscoveryView = ({
	initialQuery = '',
	handoverId = '',
	hiddenSearchTypes = [],
}: DiscoveryViewProps) => {
	// A search handed over (`?q=`) is a new one; without it the page comes back as it was left.
	// A recent search that ran with filters is queued by the dialog; it opens as a new search too.
	// A hand-over whose queued entry is gone (dropped, or another account's) opens by its URL term.
	const [queuedSearch] = useState<RecentSearch | null>(() => queuedDiscoverySearch(handoverId));
	const [restored] = useState<SavedDiscovery | null>(() =>
		initialQuery.trim() === '' && handoverId === '' ? savedDiscovery : null,
	);
	// The field comes back with the term the restored results were run for, not with text typed
	// after it that never searched.
	const [query, setQuery] = useState(
		restored != null
			? (restored.applied?.term ?? restored.query)
			: (queuedSearch?.term ?? initialQuery),
	);
	const [filters, setFilters] = useState<DiscoveryFilters>(
		restored?.filters ?? queuedSearch?.filters ?? DEFAULT_DISCOVERY_FILTERS,
	);
	const [applied, setApplied] = useState<DiscoverySearch | null>(() =>
		restored != null
			? restored.applied
			: queuedSearch !== null
				? queuedOpeningSearch(queuedSearch)
				: openingSearch(initialQuery),
	);
	/**
	 * The filters the last search ran with, which `applied` cannot say once the
	 * term is emptied and it goes null. Typing searches with these rather than
	 * with the panel's, so filters set but not yet applied stay out of it.
	 */
	const [committed, setCommitted] = useState<DiscoveryFilters>(
		restored?.committed ?? queuedSearch?.filters ?? DEFAULT_DISCOVERY_FILTERS,
	);
	const [selectedTab, setSelectedTab] = useState<string>(
		restored?.selectedTab ?? GLOBAL_SEARCH_ALL_TAB,
	);
	// Whether the results have scrolled, which draws the line beneath the search and tabs as on the other pages.
	const [resultsScrolled, setResultsScrolled] = useState(false);
	const [sortBy, setSortBy] = useState<DiscoverySortKey>(restored?.sortBy ?? 'name');
	const [sortDirection, setSortDirection] = useState<SortDirection>(
		restored?.sortDirection ?? 'asc',
	);
	useEffect(() => {
		savedDiscovery = {
			query,
			filters,
			applied,
			committed,
			selectedTab,
			sortBy,
			sortDirection,
		};
	}, [query, filters, applied, committed, selectedTab, sortBy, sortDirection]);
	const recentSearches = useRecentSearches();
	const [items, setItems] = useState<GlobalSearchItem[]>([]);
	const [counts, setCounts] = useState<Record<string, number>>({});
	const [listError, setListError] = useState<string | null>(null);
	/**
	 * Bumped by every search and every retry, so that re-running the search a
	 * second time over an unchanged term and unchanged filters still counts as a
	 * new search rather than as the one already answered.
	 */
	// The result whose Quick View is open, kept as the item itself and the search it came from: moving
	// between the tabs reloads the list, and the panel stays up through that.
	const [selected, setSelected] = useState<{ item: GlobalSearchItem; epoch: number } | null>(
		null,
	);
	const [epoch, setEpoch] = useState(0);
	const [answeredKey, setAnsweredKey] = useState('');
	const [countedKey, setCountedKey] = useState('');
	const [countsFailed, setCountsFailed] = useState(false);
	/** Bumped by retrying the counts alone, which leaves the list as it is. */
	const [countsAttempt, setCountsAttempt] = useState(0);

	/**
	 * Whether the applied search asks for nothing, which is answered here
	 * rather than by the backend.
	 *
	 * Deselecting every object kind, or every tag, is a filter that excludes
	 * everything, and the request has no way to say so: an omitted `objects`
	 * means all of them and an empty one means the same, so asking would come
	 * back with the whole catalog — the one answer the panel is not
	 * describing. The empty result is therefore produced without a round
	 * trip, and reads on screen exactly like a search that found nothing,
	 * because that is what it is.
	 */
	const appliedMatchesNothing = applied !== null && discoveryFiltersMatchNothing(applied.filters);

	// What is in flight, and whether the list in hand is the answer to it —
	// derived rather than flagged, which keeps the whole of "loading" out of the
	// effect below and out of step with nothing. A search nobody sent is never
	// loading: no response will arrive to settle it.
	const searchKey = applied === null ? '' : `${epoch}::${selectedTab}`;
	const loading = applied !== null && !appliedMatchesNothing && answeredKey !== searchKey;
	// A search is kept when a person commits to it — Enter, or opening a result — and not as it is
	// typed, which would list every half-typed term the pause happened to answer.
	const rememberSearch = (term: string, searchFilters: DiscoveryFilters) => {
		// With no text, only a narrowing filter gives something to run again.
		if (term === '' && !discoveryFiltersNarrow(searchFilters)) return;
		addRecentSearch({
			term,
			filters: changedDiscoveryFilterCount(searchFilters) > 0 ? searchFilters : null,
			summary: summarizeDiscoveryFilters(searchFilters),
		});
	};
	const rememberApplied = () => {
		if (applied !== null) rememberSearch(applied.term, applied.filters);
	};
	// Tracked apart from the list, which can land first: the tab strip has to
	// stay up as a skeleton until the counts it is drawn from have answered.
	const countsKey = applied === null ? '' : `${epoch}::${countsAttempt}`;
	const countsLoading = applied !== null && !appliedMatchesNothing && countedKey !== countsKey;

	useEffect(() => {
		if (applied === null || appliedMatchesNothing) return;

		const abort = new AbortController();
		void searchApi
			.globalSearch(discoveryRequest(applied, selectedTab), abort)
			.then((response) => {
				if (abort.signal.aborted) return;
				setListError(response.error ? (response.message ?? 'Request failed') : null);
				setItems(globalSearchItemsFromResponse(response));
				setAnsweredKey(searchKey);
			});

		return () => abort.abort();
	}, [applied, appliedMatchesNothing, selectedTab, searchKey]);

	// Taken over every kind the filter left rather than over the selected tab,
	// which is what keeps the other tabs on screen once one of them is chosen.
	useEffect(() => {
		if (applied === null || appliedMatchesNothing) return;

		const abort = new AbortController();
		void searchApi
			.globalSearchCount(discoveryRequest(applied, GLOBAL_SEARCH_ALL_TAB), abort)
			.then((response) => {
				if (abort.signal.aborted) return;
				if (!response.error) setCounts(globalSearchCountsFromResponse(response));
				setCountsFailed(response.error === true);
				setCountedKey(countsKey);
			});

		return () => abort.abort();
	}, [applied, appliedMatchesNothing, countsKey]);

	const searchTimer = useRef<number | null>(null);
	const cancelPendingSearch = () => {
		if (searchTimer.current === null) return;
		window.clearTimeout(searchTimer.current);
		searchTimer.current = null;
	};
	useEffect(() => cancelPendingSearch, []);

	const clearResults = () => {
		setItems([]);
		setCounts({});
		setListError(null);
		setAnsweredKey('');
		setCountedKey('');
		setCountsFailed(false);
		setSelectedTab(GLOBAL_SEARCH_ALL_TAB);
		// A cleared search has no results left for an open Quick View to belong to.
		setSelected(null);
	};

	// The term is the only thing a search waits on. A filter that excludes
	// everything is a search like any other and runs like one — it just has a
	// knowable answer, which `appliedMatchesNothing` gives without asking.
	const runSearch = (term: string, nextFilters: DiscoveryFilters) => {
		cancelPendingSearch();
		setCommitted(nextFilters);
		const trimmed = term.trim();
		clearResults();
		// No text is a search of its own when a filter narrows it: the filters
		// alone say what to bring back. One character is neither.
		const browsing = trimmed === '' && discoveryFiltersNarrow(nextFilters);
		if (!browsing && trimmed.length < GLOBAL_SEARCH_MIN_QUERY_LENGTH) {
			setApplied(null);
			return;
		}
		setEpoch((value) => value + 1);
		setApplied({ term: trimmed, filters: nextFilters });
	};

	// Typing and filtering search after a pause; an emptied field is the empty
	// page straight away, which is what the X is for.
	const scheduleSearch = (term: string, nextFilters: DiscoveryFilters) => {
		cancelPendingSearch();
		if (term === '') {
			runSearch('', nextFilters);
			return;
		}
		searchTimer.current = window.setTimeout(
			() => runSearch(term, nextFilters),
			SEARCH_DEBOUNCE_MS,
		);
	};

	const handleRecentSelect = (search: RecentSearch) => {
		const next = search.filters ?? DEFAULT_DISCOVERY_FILTERS;
		setQuery(search.term);
		setFilters(next);
		runSearch(search.term, next);
	};

	const handleQueryChange = (value: string) => {
		setQuery(value);
		scheduleSearch(value, committed);
	};

	// Editing the filters only changes the panel; Apply is what searches.
	const handleFiltersChange = (next: DiscoveryFilters) => setFilters(next);

	const handleFiltersApply = () => {
		runSearch(query, filters);
	};

	const handleFiltersReset = () => {
		setFilters(DEFAULT_DISCOVERY_FILTERS);
		runSearch(query, DEFAULT_DISCOVERY_FILTERS);
	};

	// Whether the panel holds filters the results on screen were not run with.
	const filtersDirty = JSON.stringify(filters) !== JSON.stringify(committed);

	/**
	 * Take over a `?q=` that arrived while this page was already on screen.
	 *
	 * The dialog opens from the top bar, so Discovery is one of the pages
	 * Advanced Search is pressed *from*. That navigation keeps this component
	 * mounted — same route, same position in the tree — so the initial state
	 * above never runs again and the handed-over term would land nowhere.
	 *
	 * Adjusted during render rather than from an effect, which is what React
	 * prescribes for state derived from a changed prop: the corrected values
	 * are what reach the DOM, so there is no paint showing the previous search
	 * under the new term, and no effect that has to be kept from running twice.
	 *
	 * The filters go back to their defaults with it. They belong to the search
	 * that was on screen, not to the one arriving, and leaving them on would
	 * narrow somebody else's search without saying so.
	 *
	 * A hand-over is the term *and* its token. The term alone misses the one
	 * that matters most: Advanced Search for the term already on screen, after
	 * its filters were narrowed, changes nothing but the token — and must still
	 * start over.
	 */
	const handover = `${initialQuery}\u0000${handoverId}`;
	const [handedOver, setHandedOver] = useState(handover);
	// Spent once the page has opened with it, on arrival or on a hand-over while already here.
	const [ruleCreated, setRuleCreated] = useState(false);

	// The toast dismisses itself; the link inside it is the way to the new rule.
	useEffect(() => {
		if (!ruleCreated) return;
		const timer = window.setTimeout(() => setRuleCreated(false), 8000);
		return () => window.clearTimeout(timer);
	}, [ruleCreated]);
	// A search still waiting on its pause belongs to the term a hand-over replaces; left to fire it
	// would overwrite the new search with the old term. (A ref cannot be touched while rendering; a layout effect
	// runs during the commit, before any timer can fire, which a passive effect does not guarantee.)
	useLayoutEffect(() => cancelPendingSearch(), [handedOver]);
	if (handover !== handedOver) {
		setHandedOver(handover);
		const queuedNow = queuedDiscoverySearch(handoverId);
		const nextFilters = queuedNow?.filters ?? DEFAULT_DISCOVERY_FILTERS;
		setQuery(queuedNow?.term ?? initialQuery);
		setFilters(nextFilters);
		setCommitted(nextFilters);
		clearResults();
		setEpoch((value) => value + 1);
		setApplied(
			queuedNow !== null ? queuedOpeningSearch(queuedNow) : openingSearch(initialQuery),
		);
	}

	/**
	 * Save a rule over the search these results came from.
	 *
	 * The request is rebuilt from `applied` rather than from the panel, so a
	 * rule records the search it was made from even when the filters have been
	 * changed since without being applied.
	 */
	const handleCreateRule = async (draft: RuleTagDraft): Promise<string | null> => {
		if (applied === null) return 'Run a search before saving a rule.';
		if (applied.term === '') return 'Enter a search term to save a rule.';
		if (applied.filters.tags?.includes(UNTAGGED_TAG_FILTER) === true) {
			return 'A search for untagged objects cannot be saved as a rule.';
		}

		const response = await rulesApi.create({
			...discoveryRequest(applied, selectedTab),
			name: draft.name,
			tags: draft.tags,
		});
		if (response.error) return response.message ?? 'Failed to save the rule.';
		notifyRulesChanged();
		setRuleCreated(true);
		return null;
	};

	/**
	 * Whether the applied search asks for untagged objects, which is the one
	 * search that cannot become a rule.
	 *
	 * A rule replays its search on every pass, so one that tags what carries no
	 * tag stops matching the moment it has run: the next pass finds nothing,
	 * takes its own labels back, and the objects it tagged are untagged again.
	 * The backend refuses it with a 400; this disables the button rather than
	 * letting somebody fill a rule in and be told at the end.
	 */
	const untaggedSearch = applied?.filters.tags?.includes(UNTAGGED_TAG_FILTER) ?? false;

	const sortedItems = useMemo(
		() => sortItems(items, sortBy, sortDirection),
		[items, sortBy, sortDirection],
	);
	const hasCounts = totalGlobalSearchCount(counts) > 0;
	const tabTotal =
		selectedTab === GLOBAL_SEARCH_ALL_TAB
			? totalGlobalSearchCount(counts)
			: (counts[selectedTab] ?? 0);
	// What the search matched against what a rule built from it could label —
	// see `RuleTagPopover`, which shows the two apart when they differ.
	const matchedCount = tabTotal > 0 ? tabTotal : items.length;
	const taggableCount = items.filter(isTaggableSearchHit).length;
	// A new search closes the panel (the result belongs to the old one); another tab of the same
	// search does not, so the item is the list's current copy when it has one and the held one when
	// the list is still loading or the tab does not show it.
	const selectedKey = selected === null ? null : globalSearchItemKey(selected.item);
	const quickViewItem =
		selected === null || selected.epoch !== epoch
			? null
			: (sortedItems.find((item) => globalSearchItemKey(item) === selectedKey) ??
				selected.item);

	return (
		<div className="flex h-full w-full flex-col bg-surface-system">
			<div className="flex min-h-0 min-w-0 flex-1">
				<main className="flex min-h-0 min-w-0 flex-1 flex-col bg-surface-system">
					<div className="flex shrink-0 items-center justify-between gap-3 px-10 pt-10 pb-5">
						<PageTitle icon={IconName.Discovery}>Discovery</PageTitle>
						{/* A rule tags whatever the current search matched, so it can
							    only be offered once the search has matched something — and
							    once the list in hand is the answer to the tab selected: during
							    a tab change `items` is still the previous tab's, so the counts
							    shown would belong to one list and the rule to another. */}
						{!loading && items.length > 0 && (
							<RuleTagPopover
								itemsCount={taggableCount}
								matchedCount={matchedCount}
								listedCount={items.length}
								onSubmit={handleCreateRule}
								disabledReason={
									untaggedSearch
										? 'A search for untagged objects cannot be saved as a rule'
										: applied?.term === ''
											? 'Enter a search term to save a rule'
											: taggableCount === 0
												? 'These results cannot carry tags, so a rule cannot be saved from them'
												: undefined
								}
							/>
						)}
					</div>
					{/* A form so that Enter in the field searches without waiting for the
						    pause, which is the only reason it is one — every control inside
						    it is a `type="button"`. */}
					<form
						onSubmit={(event) => {
							event.preventDefault();
							runSearch(query, filters);
							rememberSearch(query.trim(), filters);
						}}
						className="flex shrink-0 items-center gap-2 px-10 pb-5"
					>
						<InputsSearch
							value={query}
							onChange={handleQueryChange}
							placeholder="Search…"
							aria-label="Search Auto Ontology"
							autoFocus
							className="min-w-0 flex-1"
						/>

						{/* Only once there is a list to order: during a tab change `items`
							    is still the previous tab's, so it waits for the answer. */}
						{!loading && items.length > 0 && (
							<SortMenu
								bordered
								options={SORT_OPTIONS}
								sortBy={sortBy}
								direction={sortDirection}
								onChange={(nextSortBy, nextDirection) => {
									setSortBy(nextSortBy);
									setSortDirection(nextDirection);
								}}
							/>
						)}
						{/* One press to drop the filters the results were run with — the way out of a search by
							    filters alone, which has no text to clear. Reads the applied filters, not the panel's. */}
						{changedDiscoveryFilterCount(committed) > 0 && (
							<button
								type="button"
								onClick={handleFiltersReset}
								className="flex h-9 shrink-0 cursor-pointer items-center gap-1 rounded-lg border border-divider bg-surface-default pr-[15px] pl-[7px] text-sm text-body transition-colors hover:border-action-selected hover:bg-action-light-hover hover:text-action-text focus-visible:bg-action-light-hover focus-visible:text-action-text focus-visible:outline-none"
							>
								<Icon
									name={IconName.CloseX}
									className="h-6 w-6 shrink-0"
									aria-hidden
								/>
								Clear Filters
							</button>
						)}
						{/* The filters open as a pop-up at the far right of the search row, wherever the buttons before it appear, as
							    Exploration's settings do from its corner. */}
						<Popover
							align={PopoverAlign.Right}
							ignorePress={(target) =>
								target instanceof Element &&
								target.closest('[data-popover-panel]') !== null
							}
							panelClassName="w-[376px] overflow-hidden !border-0 !shadow-menu"
							trigger={({ open, toggle }) => (
								<button
									type="button"
									onClick={toggle}
									aria-haspopup="dialog"
									aria-expanded={open}
									aria-label="Advanced Filters"
									className="flex h-9 shrink-0 cursor-pointer items-center gap-1 rounded-lg border border-divider bg-surface-default pr-[15px] pl-[7px] text-sm text-body transition-colors hover:border-action-selected hover:bg-action-light-hover hover:text-action-text"
								>
									<Icon
										name={
											changedDiscoveryFilterCount(filters) > 0
												? IconName.FilterFilled
												: IconName.Filter
										}
										className="h-6 w-6 shrink-0"
										aria-hidden
									/>
									Advanced Filters
								</button>
							)}
						>
							{({ close }) => (
								<div className="h-[min(860px,calc(var(--popover-room)-40px))]">
									<DiscoveryFiltersPanel
										filters={filters}
										onChange={handleFiltersChange}
										onReset={handleFiltersReset}
										onApply={() => {
											handleFiltersApply();
											close();
										}}
										dirty={filtersDirty}
										hiddenTypes={hiddenSearchTypes}
									/>
								</div>
							)}
						</Popover>
					</form>
					{applied !== null &&
						(hasCounts || loading || countsLoading || countsFailed) && (
							<div className="shrink-0 pr-10 pb-5 pl-8">
								{hasCounts ? (
									<GlobalSearchTabs
										counts={counts}
										selected={selectedTab}
										onSelect={setSelectedTab}
									/>
								) : countsFailed && !countsLoading ? (
									<div className="flex items-center gap-2 px-2 pb-2 text-sm text-secondary">
										<span>Result counts are unavailable.</span>
										<Button
											theme={ButtonTheme.Minimal}
											size={Size.SMALL}
											type="button"
											onClick={() => {
												setCountsFailed(false);
												setCountsAttempt((value) => value + 1);
											}}
										>
											Try Again
										</Button>
									</div>
								) : (
									<GlobalSearchTabsSkeleton />
								)}
							</div>
						)}
					<div
						className={`min-h-0 flex-1 scroll-pt-1 overflow-y-auto border-t px-5 ${resultsScrolled ? 'border-divider' : 'border-transparent'}`}
						onScroll={(event) => setResultsScrolled(event.currentTarget.scrollTop > 0)}
						aria-busy={loading}
					>
						<DiscoveryResults
							loading={loading}
							searched={applied !== null}
							items={sortedItems}
							query={applied?.term ?? ''}
							// Read from the applied search rather than
							// from the panel, like the query beside it:
							// changing the toggle without applying it
							// must not restyle the results already on
							// screen, which came from the old one.
							descriptionSearched={applied?.filters.description ?? false}
							error={listError}
							onRetry={() => {
								clearResults();
								setEpoch((value) => value + 1);
							}}
							onSelect={(item) => {
								rememberApplied();
								setSelected({ item, epoch });
							}}
							selectedKey={quickViewItem === null ? null : selectedKey}
							recentSearches={recentSearches}
							onSelectRecent={handleRecentSelect}
							onNavigate={rememberApplied}
						/>
					</div>
				</main>
				{quickViewItem !== null && (
					<div className="relative z-10 h-full w-[400px] shrink-0 border-l border-divider shadow-menu">
						<QuickView
							key={globalSearchItemKey(quickViewItem)}
							item={quickViewItem}
							onClose={() => setSelected(null)}
							onNavigate={rememberApplied}
						/>
					</div>
				)}
			</div>
			<Toast
				open={ruleCreated}
				message="Rule successfully created!"
				variant={ToastVariant.Success}
				action={{ label: 'View Rule', href: '/settings/rules' }}
				onClose={() => setRuleCreated(false)}
			/>
		</div>
	);
};
