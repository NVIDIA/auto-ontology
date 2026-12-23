// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useState } from 'react';
import type { GraphStep } from '@/types/chat';
import { Button } from '@/common/Button';
import { ButtonTheme, Size } from '@/enums/button';
import { Icon, IconName } from '@/common/icons';
import { Hint } from '@/common/Hint';
import { SqlBlock } from '@/common/SqlBlock';
import { WorkingDots } from '@/common/WorkingDots';

type ThinkingMessageProps = {
	steps: GraphStep[];
	/**
	 * The validated query the agent is running, shown while it executes.
	 * Replaced in place if execution fails and the query is rebuilt, so a run
	 * that retries doesn't stack up discarded attempts.
	 */
	liveSql?: string | null;
	/** Stops the running answer; shows a small stop button beside the name. */
	onStop?: () => void;
};

/** How long each line of a long-running step stays before the next one replaces it. */
const PHRASE_MS = 3200;

/**
 * Lines that stand in for a step while it runs, so a long wait reads as progress. They only
 * go with the step that does the searching and writing, which is the one that takes a while.
 */
const STEP_PHRASES: Record<string, string[]> = {
	'Searching the data and writing SQL': [
		'Searching the data and writing SQL',
		'Looking through your catalog for the right tables',
		'Reading table and column descriptions',
		'Matching your question to the business terms',
		'Drafting a SQL query',
		'Checking the query before running it',
		'Running the query on your data',
		'Putting the results together',
	],
};

/** A step's label, replaced every few seconds by the next of its phrases (if it has any). */
const RotatingLabel = ({ label }: { label: string }) => {
	const phrases = STEP_PHRASES[label];
	const [index, setIndex] = useState(0);
	useEffect(() => {
		if (!phrases) return;
		const timer = setInterval(() => setIndex((i) => (i + 1) % phrases.length), PHRASE_MS);
		return () => clearInterval(timer);
	}, [phrases]);
	if (!phrases) return <span>{label}</span>;
	// Keyed by line so each one fades in as it arrives.
	return (
		<span key={index} className="thinking-phrase" aria-live="polite">
			{phrases[index]}
		</span>
	);
};

export const ThinkingMessage = ({ steps, liveSql, onStop }: ThinkingMessageProps) => {
	const activeStep = [...steps].reverse().find((s) => s.status === 'active');
	const completedSteps = steps.filter((s) => s.status === 'completed');

	return (
		<div className="flex items-start gap-[9px] pr-11">
			<style>
				{`@keyframes thinking-phrase-in {
					from { opacity: 0; transform: translateY(4px); }
					to { opacity: 1; transform: translateY(0); }
				}
				.thinking-phrase { display: inline-block; animation: thinking-phrase-in 0.5s ease-out; }
				@media (prefers-reduced-motion: reduce) {
					.thinking-phrase { animation: none; }
				}`}
			</style>

			<div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-action">
				<Icon name={IconName.ChatBubble} className="h-6 w-6 text-on-main" aria-hidden />
			</div>
			<div className="min-w-0 flex-1">
				<div className="flex h-9 items-center gap-0.5">
					<span className="text-sm font-semibold text-body">AO Agent</span>
					{onStop && (
						<Hint text="Stop generating">
							<Button
								theme={ButtonTheme.IconDanger}
								size={Size.SMALL}
								iconOnly
								type="button"
								onClick={() => onStop()}
								aria-label="Stop generating"
							>
								<Icon
									name={IconName.Stop}
									className="h-4 w-4 text-error"
									aria-hidden
								/>
							</Button>
						</Hint>
					)}
				</div>
				<div className="rounded-[20px] rounded-tl-md bg-surface-default p-4">
					{completedSteps.length > 0 && (
						<ul className="mb-2 space-y-1">
							{completedSteps.map((step, i) => (
								<li
									key={`${step.node}-${i}`}
									className="flex items-start gap-2 text-sm leading-[18px] text-body"
								>
									<Icon
										name={IconName.CheckCircle}
										className="h-6 w-6 shrink-0 text-body"
									/>
									<span className="pt-[3px]">
										<span>{step.label}</span>
										{step.thought && (
											<span className="block text-sm leading-[18px] font-normal text-secondary">
												{step.thought}
											</span>
										)}
									</span>
								</li>
							))}
						</ul>
					)}

					<div className="flex w-full flex-col items-start gap-2">
						<div className="flex items-start gap-2">
							{/* The same 24px slot as a finished step's check, so the labels line up. */}
							<span className="flex h-6 w-6 shrink-0 items-center justify-center">
								<WorkingDots />
							</span>
							{activeStep && (
								<span className="min-w-0 pt-[3px] text-sm leading-[18px] text-body">
									<RotatingLabel label={activeStep.label} />
									{activeStep.thought && (
										<span className="block text-sm leading-[18px] font-normal text-secondary">
											{activeStep.thought}
										</span>
									)}
								</span>
							)}
						</div>

						{/* Below the active step, not above it: the query is cleared
					    for execution by the step currently showing, so rendering
					    it higher up would read as having happened first. */}
						{liveSql && (
							<SqlBlock
								sql={liveSql}
								label={
									liveSql.trim().toUpperCase().startsWith('PREDICT')
										? 'PQL'
										: 'SQL'
								}
								className="w-full"
							/>
						)}
					</div>
				</div>
			</div>
		</div>
	);
};
