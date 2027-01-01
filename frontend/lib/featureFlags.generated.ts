// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// GENERATED FILE - DO NOT EDIT.
// Source: auto_ontology/infra/feature_flags.json
// Regenerate: uv run python -m dev_tools.generate_frontend_feature_flags

export const FEATURE_FLAG_DEFAULTS = {
	data_profiling_enabled: true,
	columns_sample_values_enabled: true,
	distinct_value_probing_enabled: true,
	description_sample_values_enabled: false,
	description_generation_enabled: true,
	date_time_format_detection_enabled: true,
	pii_detection_enabled: false,
	table_sql_attributes_enabled: false,
	sql_attributes_from_history_enabled: true,
	junction_tables_enabled: true,
	bridge_tables_enabled: true,
	term_families_enabled: true,
	semantic_fk_validation_enabled: true,
	supplement_digest_enabled: false,
	custom_analysis_enabled: true,
	semantic_compilation_enabled: false,
	visualization_enabled: true,
	kumo_prediction_enabled: false,
	conversation_enabled: false,
	app_conversation_enabled: false,
	slack_conversation_enabled: false,
	conversation_briefing_enabled: true,
	document_chat_enabled: false,
};

export type FeatureFlagKey = keyof typeof FEATURE_FLAG_DEFAULTS;

export interface FeatureFlagDetails {
	name: string;
	group: string;
	category: string;
	description: string;
}

export const FEATURE_FLAG_DETAILS: Record<FeatureFlagKey, FeatureFlagDetails> = {
	data_profiling_enabled: {
		name: "Data Profiling",
		group: "Catalog Ingest",
		category: "Structured - population",
		description: "Records whether each column is unique, and its distinct ratio.",
	},
	columns_sample_values_enabled: {
		name: "Columns Sample Values",
		group: "Catalog Ingest",
		category: "Structured - population",
		description: "Captures sample values per column for descriptions and enum-like fields.",
	},
	distinct_value_probing_enabled: {
		name: "Distinct Column Sample Values",
		group: "Catalog Ingest",
		category: "Structured - population",
		description: "Captures the distinct value set per column to detect enum-like fields.",
	},
	description_sample_values_enabled: {
		name: "Sample Values From Descriptions",
		group: "Catalog Ingest",
		category: "Structured - population",
		description: "Takes each column's sample values from its description (e.g. 'Possible values: \u2026', 'Example: \u2026') and removes them from it. Sample values are no longer taken from the warehouse, and the distinct and key value probes are skipped. Data Profiling and Date Time Fields - Date Format may still read a bounded sample of rows. Edits descriptions even when certified, so use it only on stores no one curates by hand (e.g. benchmark datasets).",
	},
	description_generation_enabled: {
		name: "Description Generation",
		group: "Catalog Ingest",
		category: "Structured - population",
		description: "LLM writes descriptions for tables and columns.",
	},
	date_time_format_detection_enabled: {
		name: "Date Time Fields - Date Format",
		group: "Semantic Layer",
		category: "Structured - population",
		description: "Detects date/time columns and infers their stored format.",
	},
	pii_detection_enabled: {
		name: "PII Detection",
		group: "Semantic Layer",
		category: "Structured - population",
		description: "Rules-first classification of columns as PII, with an LLM fallback.",
	},
	table_sql_attributes_enabled: {
		name: "SQL Attribute - Table Aggregations",
		group: "Semantic Layer",
		category: "Structured - population",
		description: "Rolls table field formulas into common ontology-level aggregations.",
	},
	sql_attributes_from_history_enabled: {
		name: "SQL Attribute Based on SQL History",
		group: "Semantic Layer",
		category: "Structured - population",
		description: "Builds SQL attributes from users' SQL history.",
	},
	junction_tables_enabled: {
		name: "Junction Tables Identification",
		group: "Semantic Layer",
		category: "Structured - population",
		description: "Detects many-to-many junction tables.",
	},
	bridge_tables_enabled: {
		name: "Bridge Tables to SQL Attribute",
		group: "Semantic Layer",
		category: "Structured - population",
		description: "Builds sql attributes for tables with two fk columns.",
	},
	term_families_enabled: {
		name: "Terms Families",
		group: "Semantic Layer",
		category: "Structured - population",
		description: "Groups terms by common structure.",
	},
	semantic_fk_validation_enabled: {
		name: "Validate Semantic Foreign Keys Relations",
		group: "Semantic Layer",
		category: "Structured - population",
		description: "Queries the warehouse to confirm inferred foreign keys: value probes on key columns and a join check before an inferred FK is stored.",
	},
	supplement_digest_enabled: {
		name: "Supplement Digest",
		group: "Semantic Layer",
		category: "Structured - population",
		description: "At the end of each compile, turns the Supplements (the custom prompts) into notes on tables and columns, SqlAttributes and rewritten descriptions. Off by default because those prompts also hold agent prompt overrides not written for the semantic layer.",
	},
	custom_analysis_enabled: {
		name: "Custom Analysis",
		group: "Semantic Layer",
		category: "Structured - population",
		description: "SQL snippets across tables.",
	},
	semantic_compilation_enabled: {
		name: "Semantic Compilation",
		group: "Semantic Layer",
		category: "Structured - population",
		description: "Master switch for running semantic compilation at all.",
	},
	visualization_enabled: {
		name: "Visualize Query Results",
		group: "Retrieval",
		category: "Structured - Retrieval",
		description: "Graph, indicator and table views of the sql result.",
	},
	kumo_prediction_enabled: {
		name: "Kumo Prediction",
		group: "Retrieval",
		category: "Structured - Retrieval",
		description: "Predictive questions via KumoRFM.",
	},
	conversation_enabled: {
		name: "Conversation Memory",
		group: "Conversation Memory",
		category: "Conversations - retrieval",
		description: "Lets the chat agent answer from conversation memory: the asking user's own remembered app chats, the transcripts they uploaded and the Slack channels they are in, never another user's. Memory is double-checked against the original turns as it is built, which makes builds slower.",
	},
	app_conversation_enabled: {
		name: "Learn from App Chats",
		group: "Conversation Memory",
		category: "Conversations - population",
		description: "Turns app chats into conversation memory for their database once a chat has had no new answers for 30 minutes. Each chat is recalled only for the user who had it: one user's questions, answers and SQL are never shown to another. Deleting a chat removes its memory.",
	},
	slack_conversation_enabled: {
		name: "Learn from Slack Channels",
		group: "Conversation Memory",
		category: "Conversations - population",
		description: "Learns the Slack channels turned on below into chat memory. A channel is recalled only for its members. The bot reads only channels it was invited to, never direct messages.",
	},
	conversation_briefing_enabled: {
		name: "Conversation Overview",
		group: "Conversation Memory",
		category: "Conversations - retrieval",
		description: "Writes dated notes on each past conversation when its memory is built, and lets the agent list its subjects, outline and notes before searching it.",
	},
	document_chat_enabled: {
		name: "Documents in Chat",
		group: "Documents",
		category: "Documents - retrieval",
		description: "Lets the chat agent answer from the files uploaded in File Management, and cite them. Every user who can chat can get answers from every uploaded document, and documents are not checked for personal data.",
	},
};
