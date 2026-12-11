// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import type { GraphStep, LlmLogEntry } from '@/types/chat';
import { Icon, IconName } from '@/common/icons';
import { SqlBlock } from '@/common/SqlBlock';
import { LlmLogsPanel } from './LlmLogsPanel';

type ThinkingMessageProps = {
	steps: GraphStep[];
	llmLogs?: LlmLogEntry[];
	/**
	 * The validated query the agent is running, shown while it executes.
	 * Replaced in place if execution fails and the query is rebuilt, so a run
	 * that retries doesn't stack up discarded attempts.
	 */
	liveSql?: string | null;
};

const Dot = ({ delay }: { delay: string }) => (
	<span
		className="inline-block h-1.5 w-1.5 rounded-full bg-action"
		style={{
			animation: 'thinking-bounce 1.2s linear infinite',
			animationDelay: delay,
		}}
	/>
);

export const ThinkingMessage = ({ steps, llmLogs = [], liveSql }: ThinkingMessageProps) => {
	const activeStep = [...steps].reverse().find((s) => s.status === 'active');
	const completedSteps = steps.filter((s) => s.status === 'completed');

	return (
		<div className="flex justify-start">
			<style>
				{`@keyframes thinking-bounce {
					0%, 100% { transform: translateY(0); }
					50% { transform: translateY(-5px); }
				}`}
			</style>

			<div className="w-full max-w-[80%] rounded-2xl bg-zinc-100 px-4 py-3 dark:bg-zinc-800">
				<div className="mb-2 flex items-center gap-2">
					<div className="flex h-6 w-6 items-center justify-center rounded-md bg-action-light-hover">
						<Icon name={IconName.NvidiaLogo} className="h-6 w-6 text-action-text" />
					</div>
					<span className="text-xs font-semibold text-body">Auto Ontology Agent</span>
				</div>

				{completedSteps.length > 0 && (
					<ul className="mb-2 space-y-1">
						{completedSteps.map((step, i) => (
							<li
								key={`${step.node}-${i}`}
								className="flex items-start gap-2 text-xs text-secondary"
							>
								<Icon
									name={IconName.Check}
									className="mt-0.5 h-6 w-6 shrink-0 text-action-text"
								/>
								<span>
									<span>{step.label}</span>
									{step.thought && (
										<span className="block text-secondary">{step.thought}</span>
									)}
								</span>
							</li>
						))}
					</ul>
				)}

				<div className="flex w-full flex-col items-start gap-2">
					{activeStep && (
						<span className="text-sm text-heading">
							<span>{activeStep.label}</span>
							{activeStep.thought && (
								<span className="block text-xs font-normal text-secondary">
									{activeStep.thought}
								</span>
							)}
						</span>
					)}

					{/* Below the active step, not above it: the query is cleared
					    for execution by the step currently showing, so rendering
					    it higher up would read as having happened first. */}
					{liveSql && (
						<SqlBlock
							sql={liveSql}
							label={
								liveSql.trim().toUpperCase().startsWith('PREDICT') ? 'PQL' : 'SQL'
							}
							className="w-full"
						/>
					)}

					{llmLogs.length > 0 && <LlmLogsPanel logs={llmLogs} />}

					<span className="flex items-end gap-1">
						<Dot delay="0s" />
						<Dot delay="0.2s" />
						<Dot delay="0.4s" />
					</span>
				</div>
			</div>
		</div>
	);
};
