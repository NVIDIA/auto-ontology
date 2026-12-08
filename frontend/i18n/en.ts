// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * The English catalogue, and the shape every other one is written against.
 *
 * `zh.ts` is typed as `typeof en`, so a key a translation forgets is a build
 * error rather than a string that silently falls back at run time. The
 * comments in this file are the same comments the UI text replaces: they say
 * what a string is for, so a translation is not guessed at from a bare noun.
 */

/** The document title and the sign-in screen's wordmark. */
export const brand = {
	name: 'Auto Ontology',
	description: 'NVIDIA Auto Ontology',
};

/** The left navigation rail, in the order it is drawn. */
export const nav = {
	chat: 'Chat',
	discovery: 'Discovery',
	terms: 'Glossary',
	analysis: 'Analysis',
	exploration: 'Exploration',
	data: 'Data',
	analytics: 'Analytics',
	settings: 'Settings',
};

/** The top bar: search, the account menu, and the language switcher. */
export const chrome = {
	searchPlaceholder: 'Search Auto Ontology',
	searchAriaLabel: 'Search Auto Ontology',
	searchDialogAriaLabel: 'Search results',
	advancedSearch: 'Advanced Search',
	userMenuAriaLabel: 'User menu',
	signOut: 'Sign out',
	signingOut: 'Signing out…',
	apiTokens: 'API Tokens',
	version: 'Version',
	languageSwitcherAriaLabel: 'Language',
	breadcrumbAriaLabel: 'Breadcrumb',
};

/** The section names the breadcrumb trail is drawn from. */
export const sections = {
	chat: 'Chat',
	discovery: 'Discovery',
	terms: 'Business Glossary',
	analysis: 'Analysis',
	exploration: 'Exploration',
	data: 'All Data',
	analytics: 'Analytics',
	settings: 'Settings',
};

/** The Settings sections named by the breadcrumb's second crumb. */
export const settingsSections = {
	connections: 'Connections',
	zones: 'Zones',
	tags: 'Tags',
	rules: 'Rules',
	'semantic-input': 'Semantic Input',
	'semantic-compilation': 'Semantic Compilation',
	pii: 'PII Settings',
	'agent-settings': 'Agent Settings',
	users: 'Users',
	sso: 'Single Sign-On',
	'import-export': 'Import / Export',
};

/** The Settings navigation sidebar, which mirrors the sections above. */
export const settingsNav = {
	connections: 'Connections',
	zones: 'Zones',
	tags: 'Tags',
	rules: 'Rules',
	pii: 'PII Settings',
	'semantic-input': 'Semantic Input',
	users: 'Users',
	sso: 'Single Sign-On',
	'semantic-compilation': 'Semantic Compilation',
	'agent-settings': 'Agent Settings',
	'import-export': 'Import / Export',
	sectionsAriaLabel: 'Settings sections',
};

/**
 * The kinds a global search can hit, in the singular: used as a result's
 * label, and as the name of a kind in a filter.
 */
export const objectTypes = {
	term: 'Term',
	attribute: 'Column Attribute',
	sqlAttribute: 'SQL Attribute',
	analysis: 'Analysis',
	pqlAnalysis: 'PQL Analysis',
	db: 'Database',
	schema: 'Schema',
	table: 'Table',
	view: 'View',
	column: 'Column',
	tag: 'Tag',
};

/** The same kinds as the tabs under a search, which are always plural. */
export const objectTypeTabs = {
	term: 'Terms',
	attribute: 'Column Attributes',
	sqlAttribute: 'SQL Attributes',
	analysis: 'Analyses',
	pqlAnalysis: 'PQL Analyses',
	db: 'Databases',
	schema: 'Schemas',
	table: 'Tables',
	view: 'Views',
	column: 'Columns',
	tag: 'Tags',
};

/** The search dialog and the Discovery page around it. */
export const search = {
	filtersTitle: 'Filters',
	filterObjects: 'Objects',
	filterTags: 'Tags',
	filterData: 'Data',
	filterDescription: 'Search In Description',
	filterDescriptionAriaLabel: 'Search in description',
	resetAll: 'Reset All',
	tagBlanks: '(Blanks)',
	searchTagsPlaceholder: 'Search tags…',
	searchTagsAriaLabel: 'Search tags',
	filterByTagAriaLabel: 'Filter by tag',
	tagsLoadFailed: 'Could not load tags',
	tagsLoading: 'Loading tags…',
	tagsNoneExist: 'No tags exist yet',
	tagsNoMatch: 'No tag matches this search',
	placeholder: 'Search…',
	all: 'All',
	apply: 'Apply',
	reset: 'Reset',
	tryAgain: 'Try Again',
	requestFailed: 'Request failed',
	unavailableTitle: 'Search Is Unavailable',
	noResultsTitle: 'No Results Match Your Search',
	discoveryTitle: 'Search Auto Ontology',
	discoveryDescription:
		'Find terms, attributes, analyses and catalog objects by name, description or synonym.',
	noResultsHint: "Don't give up, search harder!",
	limitBanner: 'Viewing the top {limit} results.',
	limitBannerHint: 'Try filtering for more accurate results.',
	countsUnavailable: 'Result counts are unavailable.',
	tabsAriaLabel: 'Search result types',
	filtersAriaLabel: 'Discovery filters',
	expandFilters: 'Expand filters',
	collapseFilters: 'Collapse filters',
	filterBy: 'Filter By',
	selectAll: 'Select All',
	deselectAll: 'Deselect All',
	selectionAll: 'All',
	selectionNone: 'None',
	selectionSome: 'Selected ({count})',
	filterByObjectType: 'Filter by object type',
	ruleSearchFirst: 'Run a search before saving a rule.',
	ruleUntagged: 'A search for untagged objects cannot be saved as a rule.',
	ruleSaveFailed: 'Failed to save the rule.',
	ruleUntaggedNote: 'A search for untagged objects cannot be saved as a rule',
	ruleUntaggedTagsNote: 'These results cannot carry tags, so a rule cannot be saved from them',
};

/** The catalog picker beside the search: which databases and schemas to reach. */
export const dataFilter = {
	all: 'All',
	none: 'None',
	filtered: 'Filtered',
	loadFailed: 'Could not load databases',
	loading: 'Loading databases…',
	noneConnected: 'No databases are connected',
	filterAriaLabel: 'Filter by database or schema',
	/**
	 * What the field matches the blank-tag option against when typed into.
	 *
	 * Lowercase and separate from `tagBlanks`, which is what the option is
	 * labelled: the label is shown as written, this is the substring a reader's
	 * typing has to hit for the option to stay reachable.
	 */
	tagBlanksQuery: '(blanks)',
};

/** The chat page: the conversation list, the input, and the answer. */
export const chat = {
	newChat: 'New Chat',
	newConversation: 'New conversation',
	noConversations: 'No Conversations Yet',
	rename: 'Rename',
	delete: 'Delete',
	deleteTitle: 'Delete Conversation',
	deleteMessage:
		'Are you sure you want to delete this conversation? This action cannot be undone.',
	toggleSidebar: 'Toggle sidebar',
	conversationOptions: 'Conversation options',
	loadingConversations: 'Loading conversations',
	loadingMessages: 'Loading messages',
	checkingSemanticLayer: 'Checking semantic layer',
	askAQuestion: 'Ask a Question',
	askAQuestionDescription:
		'Type a natural-language question and the system will search your data, construct a SQL query, and return results.',
	askPlaceholder: 'Ask a Question…',
	send: 'Send message',
	stop: 'Stop generation',
	semanticNotReadyTitle: 'Semantic Layer Not Ready',
	semanticNotReadyDescription:
		"The semantic layer hasn't been created yet, so I can't answer questions.",
	agentName: 'Auto Ontology Agent',
};

/** Shared controls, dialogs, and the states they render in. */
export const common = {
	term: 'Term',
	queryResults: 'Query results',
	chartNoteTop: 'Showing top {shown} of {total}',
	chartAriaLabel: '{type} chart: {title}',
	synonyms: 'Synonyms',
	close: 'Close',
	cancel: 'Cancel',
	delete: 'Delete',
	save: 'Save',
	confirm: 'Confirm',
	create: 'Create',
	edit: 'Edit',
	back: 'Back',
	next: 'Next',
	loading: 'Loading…',
	yes: 'Yes',
	no: 'No',
	on: 'Enabled',
	off: 'Disabled',
	copy: 'Copy',
	copied: 'Copied',
	download: 'Download',
	refresh: 'Refresh',
	showData: 'Show data',
	hideData: 'Hide data',
	chartDataAriaLabel: 'Chart data',
	downloadChartCsv: 'Download the Chart Data as CSV',
	previousChart: 'Previous Chart',
	nextChart: 'Next Chart',
	resultFallbackTitle: 'Result',
};

/** The sign-in screen. */
export const auth = {
	email: 'Email',
	password: 'Password',
	signIn: 'Sign in',
	signingIn: 'Signing in…',
	signInWithSso: 'Sign In with SSO',
	signInWithPassword: 'Sign In with Password',
	backToSso: 'Back to SSO',
	invalidCredentials: 'Invalid email or password.',
	loadingProviders: 'Loading sign-in options',
};

/** Roles, shown under the account name in the top bar's menu. */
export const roles = {
	admin: 'Admin',
	viewer: 'Viewer',
};

/** Every catalogue, keyed by locale. `en` is the fallback for a missing key. */
export const dictionaries = {
	en: {
		brand,
		nav,
		chrome,
		sections,
		settingsSections,
		objectTypes,
		objectTypeTabs,
		search,
		dataFilter,
		chat,
		common,
		auth,
		roles,
		settingsNav,
	},
} as const;

/** The whole catalogue, which a translation is written against. */
export type Dictionary = typeof dictionaries.en;

/** The `{name}` values one entry can be given. */
export type TranslationValues = Readonly<Record<string, string | number>>;

/**
 * Every dotted path to a string in the English catalogue.
 *
 * Derived rather than written out, so adding an entry to `en` adds its key
 * here too and a translation that misses it fails to compile.
 */
type LeafKeys<T> = T extends string
	? never
	: {
			[K in keyof T & string]-?: T[K] extends string ? K : `${K}.${LeafKeys<T[K]>}`;
		}[keyof T & string];

export type TranslationKey = LeafKeys<Dictionary>;
