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
	sso_configuration_enabled: true,
	glossary_configuration_enabled: true,
	custom_domain_prompts_enabled: true,
	semantic_compilation_enabled: false,
	visualization_enabled: false,
	information_questions_enabled: true,
	kumo_prediction_enabled: false,
	ask_question_enabled: true,
	seed_benchmark_enabled: true,
	run_evaluation_enabled: true,
	judge_score_enabled: true,
};

export type FeatureFlagKey = keyof typeof FEATURE_FLAG_DEFAULTS;
