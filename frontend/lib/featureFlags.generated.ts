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
	description_generation_enabled: true,
	date_time_format_detection_enabled: true,
	pii_detection_enabled: false,
	table_sql_attributes_enabled: false,
	rules_based_taxonomy_labels_enabled: true,
	junction_tables_enabled: true,
	bridge_tables_enabled: true,
	term_families_enabled: true,
	semantic_fk_validation_enabled: true,
	sql_attributes_from_history_enabled: true,
	custom_analysis_enabled: true,
	export_ao_model_enabled: true,
	import_ao_model_enabled: true,
	export_ossie_model_enabled: true,
	import_ossie_model_enabled: true,
	glossary_configuration_enabled: true,
	custom_domain_prompts_enabled: true,
	semantic_compilation_enabled: false,
	visualization_enabled: false,
	information_questions_enabled: true,
	kumo_prediction_enabled: false,
	ask_question_enabled: true,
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
		description: "Samples rows per table: sample values, uniqueness, nullability.",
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
		description: "LLM proposes derived-metric SQL attributes from each term's columns.",
	},
	rules_based_taxonomy_labels_enabled: {
		name: "Rules Based Taxonomies Labels",
		group: "Semantic Layer",
		category: "Structured - population",
		description: "Tags attached to terms, attributes, tables, columns and sql attributes.",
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
	sql_attributes_from_history_enabled: {
		name: "SQL Attribute Based on SQL History",
		group: "Semantic Layer",
		category: "Structured - population",
		description: "Builds sql attributes from users' sql history.",
	},
	custom_analysis_enabled: {
		name: "Custom Analysis",
		group: "Semantic Layer",
		category: "Structured - population",
		description: "SQL snippets across tables.",
	},
	export_ao_model_enabled: {
		name: "Export AO Model",
		group: "General Settings and Operations",
		category: "Structured - settings",
		description: "Exports the compiled semantic model as a portable file.",
	},
	import_ao_model_enabled: {
		name: "Import AO Model",
		group: "General Settings and Operations",
		category: "Structured - settings",
		description: "Imports a previously exported AO model.",
	},
	export_ossie_model_enabled: {
		name: "Export Ossie Model",
		group: "General Settings and Operations",
		category: "Structured - settings",
		description: "Exports the semantic model as Apache Ossie YAML.",
	},
	import_ossie_model_enabled: {
		name: "Import Ossie Model",
		group: "General Settings and Operations",
		category: "Structured - settings",
		description: "Imports an Apache Ossie YAML semantic model.",
	},
	glossary_configuration_enabled: {
		name: "Glossary Configuration",
		group: "General Settings and Operations",
		category: "Structured - settings",
		description: "Settings for the business glossary.",
	},
	custom_domain_prompts_enabled: {
		name: "Custom System / Domain Prompts",
		group: "General Settings and Operations",
		category: "Structured - settings",
		description: "Lets admins override system/domain prompts.",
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
	information_questions_enabled: {
		name: "Information Questions",
		group: "Retrieval",
		category: "Structured - Retrieval",
		description: "Answers catalog and semantic-metadata questions.",
	},
	kumo_prediction_enabled: {
		name: "Kumo Prediction",
		group: "Retrieval",
		category: "Structured - Retrieval",
		description: "Predictive questions via KumoRFM.",
	},
	ask_question_enabled: {
		name: "Ask Question",
		group: "Retrieval",
		category: "Structured - Retrieval",
		description: "Runs all retrieval steps.",
	},
};
