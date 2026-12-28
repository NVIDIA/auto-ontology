// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useState } from 'react';
import { fetchStarterQuestions, type StarterQuestion } from '@/api/chat';

type StarterQuestionsProps = {
	/** Asks the question; resolves false when it was refused. */
	onAsk: (text: string) => Promise<boolean>;
};

/**
 * Four questions under the empty chat's input, built by the backend from the connected
 * data. Nothing is shown while they load, when there is no semantic layer to build them
 * from, or when the request fails: the empty chat is then just the greeting and the input.
 */
export const StarterQuestions = ({ onAsk }: StarterQuestionsProps) => {
	const [questions, setQuestions] = useState<StarterQuestion[]>([]);
	const [asked, setAsked] = useState(false);

	useEffect(() => {
		let cancelled = false;
		fetchStarterQuestions()
			.then((list) => {
				if (!cancelled) setQuestions(list);
			})
			.catch(() => {
				// no suggestions this time
			});
		return () => {
			cancelled = true;
		};
	}, []);

	if (questions.length === 0) return null;

	return (
		<section aria-labelledby="starter-questions-label" className="flex flex-col gap-3">
			<h2
				id="starter-questions-label"
				className="text-sm leading-5 font-semibold text-secondary"
			>
				Try asking
			</h2>
			<ul className="grid grid-cols-4 gap-3">
				{questions.map((q) => (
					<li key={q.text} className="flex">
						<button
							type="button"
							disabled={asked}
							onClick={() => {
								setAsked(true);
								void onAsk(q.text).then((accepted) => {
									if (!accepted) setAsked(false);
								});
							}}
							className="w-full cursor-pointer rounded-xl border border-divider bg-surface-default px-3.5 py-3 text-left text-sm leading-5 text-body transition-[color,background-color,border-color,box-shadow] hover:border-action-light-hover hover:bg-action-light-hover hover:text-action-dark-hover hover:shadow-menu focus-visible:outline-2 focus-visible:outline-action disabled:cursor-default"
						>
							{/* Always three lines tall, so the cards read as a set; longer text is clamped. */}
							<span className="line-clamp-3 min-h-15">{q.text}</span>
						</button>
					</li>
				))}
			</ul>
		</section>
	);
};
