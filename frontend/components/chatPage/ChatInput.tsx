// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import {
	useCallback,
	useEffect,
	useRef,
	useState,
	type KeyboardEvent,
	type FormEvent,
	type MouseEvent,
} from 'react';
import { Icon, IconName } from '@/common/icons';
import { isImeComposing } from '@/lib/imeComposition';

type ChatInputProps = {
	/** Resolves false when the question was refused, so the text can be restored. */
	onSend: (text: string) => Promise<boolean>;
	onStop: () => void;
	isLoading: boolean;
	placeholder?: string;
	/** `hero`: the rounded box inside the empty-state greeting, not the bottom bar. */
	variant?: 'bar' | 'hero';
	/** Text a refused send left behind, taken back into the field if it is empty. */
	draft?: string | null;
	onDraftUsed?: () => void;
};

export const ChatInput = ({
	onSend,
	onStop,
	isLoading,
	placeholder = 'Ask AO anything about your data...',
	variant = 'bar',
	draft = null,
	onDraftUsed,
}: ChatInputProps) => {
	const textareaRef = useRef<HTMLTextAreaElement>(null);
	// Track whether the textarea currently has any non-whitespace text so the
	// Send button can be disabled/greyed-out when there's nothing to send.
	// We intentionally keep the textarea uncontrolled (perf + caret behaviour)
	// and only mirror the empty/non-empty flag into React state.
	const [hasText, setHasText] = useState(false);

	const resetHeight = () => {
		const el = textareaRef.current;
		if (!el) return;
		el.style.height = 'auto';
		el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
	};

	useEffect(() => {
		if (draft === null) return;
		const el = textareaRef.current;
		if (el && !el.value.trim()) {
			el.value = draft;
			el.style.height = 'auto';
			el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
			setHasText(true);
		}
		onDraftUsed?.();
	}, [draft, onDraftUsed]);

	const handleInput = useCallback((e: FormEvent<HTMLTextAreaElement>) => {
		resetHeight();
		setHasText(e.currentTarget.value.trim().length > 0);
	}, []);

	const handleSubmit = useCallback(
		async (e?: FormEvent) => {
			e?.preventDefault();
			const el = textareaRef.current;
			if (!el) return;
			const text = el.value.trim();
			if (!text || isLoading) return;

			// Clear straight away so sending feels immediate, then put the text
			// back if the backend refused it — a rejected question is never added
			// to the transcript, so discarding it would lose it entirely.
			el.value = '';
			el.style.height = 'auto';
			setHasText(false);

			const accepted = await onSend(text);
			if (accepted) return;

			const target = textareaRef.current;
			if (!target || target.value.trim()) return;
			target.value = text;
			resetHeight();
			setHasText(true);
		},
		[onSend, isLoading],
	);

	const handleKeyDown = useCallback(
		(e: KeyboardEvent<HTMLTextAreaElement>) => {
			if (isImeComposing(e)) return;
			if (e.key === 'Enter' && !e.shiftKey) {
				e.preventDefault();
				handleSubmit();
			}
		},
		[handleSubmit],
	);

	const handleStop = useCallback(
		(e: MouseEvent<HTMLButtonElement>) => {
			e.preventDefault();
			onStop();
		},
		[onStop],
	);

	return (
		<form
			onSubmit={handleSubmit}
			className={variant === 'hero' ? 'w-full' : 'bg-surface-system px-10 pt-1 pb-10'}
		>
			<div className="group mx-auto flex w-full max-w-[1200px] items-center gap-2.5 rounded-3xl border border-divider bg-surface-default py-1.5 pr-1.5 pl-4 transition-colors focus-within:border-divider-strong">
				<Icon
					name={IconName.ChatBubble}
					className="h-6 w-6 shrink-0 text-body"
					aria-hidden
				/>
				<textarea
					ref={textareaRef}
					rows={1}
					placeholder={placeholder}
					onInput={handleInput}
					onKeyDown={handleKeyDown}
					className="flex-1 resize-none self-center bg-transparent py-2 text-sm leading-5 text-body outline-none selection:bg-text-edit placeholder:text-secondary group-hover:placeholder:text-body disabled:text-disabled"
				/>

				{isLoading ? (
					<button
						key="stop"
						type="button"
						onClick={handleStop}
						aria-label="Stop generation"
						className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-error transition-colors hover:bg-error-bg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-error/40"
					>
						<Icon name={IconName.Stop} className="h-6 w-6" />
					</button>
				) : (
					<button
						key="send"
						type="submit"
						disabled={!hasText}
						aria-label="Send message"
						className="group/send relative flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-action text-on-main transition-colors hover:bg-action-dark-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-action/40 disabled:cursor-not-allowed disabled:bg-surface-header disabled:text-disabled"
					>
						<span
							aria-hidden
							className="pointer-events-none absolute inset-0 rounded-full bg-action opacity-0 group-enabled/send:group-hover/send:animate-icon-ripple motion-reduce:hidden"
						/>
						<Icon name={IconName.Send} className="relative h-[18px] w-[18px]" />
					</button>
				)}
			</div>
		</form>
	);
};
