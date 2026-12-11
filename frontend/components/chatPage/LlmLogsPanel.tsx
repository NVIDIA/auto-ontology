// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import type { LlmLogEntry } from '@/types/chat';
import { Icon, IconName } from '@/common/icons';

type LlmLogsPanelProps = {
	logs: LlmLogEntry[];
	collapsible?: boolean;
	defaultOpen?: boolean;
	className?: string;
};

const STAGE_LABELS: Record<string, string> = {
	follow_up: 'Follow-up',
	requirements: 'Requirements',
	react_loop: 'ReAct LLM',
	answer_synthesis: 'Synthesis',
	visualization: 'Chart',
	llm: 'LLM',
};

const formatDuration = (durationMs?: number | null): string => {
	if (durationMs == null) return '';
	if (durationMs < 1000) return `${durationMs}ms`;
	return `${(durationMs / 1000).toFixed(2)}s`;
};

const LogRow = ({ entry }: { entry: LlmLogEntry }) => (
	<li className="flex items-start justify-between gap-2 rounded-md border border-zinc-200/80 bg-white/70 px-2.5 py-1.5 text-xs dark:border-zinc-700/80 dark:bg-zinc-900/60">
		<div className="flex min-w-0 items-start gap-2">
			<span className="mt-1 shrink-0">
				{entry.status === 'running' ? (
					<span className="block h-2 w-2 animate-pulse rounded-full bg-action" />
				) : entry.status === 'error' ? (
					<span className="block h-2 w-2 rounded-full bg-red-500" />
				) : entry.status === 'stopped' ? (
					<span className="block h-2 w-2 rounded-full bg-zinc-400" />
				) : (
					<Icon name={IconName.Check} className="h-3 w-3 text-action" />
				)}
			</span>
			<div className="min-w-0">
				<div className="flex flex-wrap items-center gap-1.5">
					<span className="rounded bg-zinc-200/80 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-heading dark:bg-zinc-700">
						{STAGE_LABELS[entry.stage] ?? entry.stage}
					</span>
					<span className="font-medium text-heading">{entry.action}</span>
					{entry.detail && (
						<span className="font-mono text-[11px] text-action">{entry.detail}</span>
					)}
				</div>
				{(entry.model || entry.schema) && (
					<div className="mt-0.5 truncate font-mono text-[10px] text-secondary">
						{entry.model ?? ''}
						{entry.model && entry.schema ? ' · ' : ''}
						{entry.schema ?? ''}
					</div>
				)}
			</div>
		</div>
		<span className="shrink-0 font-mono text-[10px] text-secondary">
			{entry.status === 'running'
				? 'running…'
				: entry.status === 'stopped'
					? 'stopped'
					: formatDuration(entry.durationMs)}
		</span>
	</li>
);

export const LlmLogsPanel = ({
	logs,
	collapsible = false,
	defaultOpen = true,
	className = '',
}: LlmLogsPanelProps) => {
	if (logs.length === 0) return null;

	const totalMs = logs.reduce((acc, item) => acc + (item.durationMs ?? 0), 0);
	const list = (
		<ul className="max-h-52 space-y-1 overflow-y-auto pr-0.5">
			{logs.map((entry) => (
				<LogRow key={entry.id} entry={entry} />
			))}
		</ul>
	);

	if (collapsible) {
		return (
			<details
				open={defaultOpen}
				className={`rounded-lg border border-zinc-200/80 bg-zinc-50/80 px-2.5 py-2 dark:border-zinc-700/80 dark:bg-zinc-900/40 ${className}`}
			>
				<summary className="cursor-pointer select-none text-xs font-medium text-secondary hover:text-heading">
					LLM activity ({logs.length} {logs.length === 1 ? 'call' : 'calls'}
					{totalMs > 0 ? ` · ${formatDuration(totalMs)}` : ''})
				</summary>
				<div className="mt-2">{list}</div>
			</details>
		);
	}

	return (
		<div className={`w-full ${className}`}>
			<div className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-secondary">
				LLM Activity ({logs.length})
			</div>
			{list}
		</div>
	);
};
