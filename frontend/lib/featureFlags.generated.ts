// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// GENERATED FILE - DO NOT EDIT.
// Source: auto_ontology/infra/feature_flags.json
// Regenerate: uv run python -m dev_tools.generate_frontend_feature_flags

export const FEATURE_FLAG_DEFAULTS = {
	data_profiling_enabled: false,
	columns_sample_values_enabled: false,
	distinct_value_probing_enabled: false,
	description_generation_enabled: false,
	date_time_format_detection_enabled: false,
	pii_detection_enabled: false,
	table_sql_attributes_enabled: false,
	rules_based_taxonomy_labels_enabled: false,
	junction_tables_enabled: false,
	bridge_tables_enabled: false,
	term_families_enabled: false,
	semantic_fk_validation_enabled: false,
	sql_attributes_from_history_enabled: false,
	custom_analysis_enabled: false,
	export_ao_model_enabled: false,
	import_ao_model_enabled: false,
	export_ossie_model_enabled: false,
	import_ossie_model_enabled: false,
	sso_configuration_enabled: false,
	glossary_configuration_enabled: false,
	custom_domain_prompts_enabled: false,
	semantic_compilation_enabled: false,
	visualization_enabled: false,
	information_questions_enabled: false,
	kumo_prediction_enabled: false,
	ask_question_enabled: false,
	seed_benchmark_enabled: false,
	run_evaluation_enabled: false,
	judge_score_enabled: false,
};

export type FeatureFlagKey = keyof typeof FEATURE_FLAG_DEFAULTS;
