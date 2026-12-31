// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useRef, type ReactNode } from 'react';
import type { ChatMessage, GraphStep } from '@/types/chat';
import { useSession } from '@/auth/auth-client';
import { Icon, IconName } from '@/common/icons';
import { SkeletonBlock } from '@/common/Skeleton';
import { isUnansweredReply } from '@/lib/unansweredReply';
import { MessageBubble } from './MessageBubble';
import { ThinkingMessage } from './ThinkingMessage';

type MessageListProps = {
	messages: ChatMessage[];
	isLoading: boolean;
	steps: GraphStep[];
	/** SQL the running agent has produced but not finished executing. */
	liveSql?: string | null;
	messageListLoading?: boolean;
	/** Asks the question again after a failed answer; given that answer's id. */
	onRetry?: (messageId: string) => void;
	onStop?: () => void;
	/** A message to scroll into view; a new `nonce` scrolls to it again. */
	focusMessage?: { id: string; nonce: number } | null;
	/** Shows a question's answer details; returns nothing for a question with no SQL answer. */
	onSelectQuestion?: (questionNumber: number) => (() => void) | undefined;
	/** The question whose answer details the panel shows. */
	activeQuestion?: number | null;
	/** The question box shown inside the empty-state greeting. */
	emptyInput?: ReactNode;
};

/** The two green washes behind the empty-state greeting, in the theme's illustration tokens. */
/**
 * The greeting's soft wave. Each layer is two periods wide and drifts left by one period
 * on a slow loop, so the motion is endless and seamless; reduced motion keeps it still.
 */
const ChatWave = () => (
	<div aria-hidden className="relative h-[229px] w-full shrink-0 overflow-hidden">
		<svg
			viewBox="0 0 2116 229"
			preserveAspectRatio="none"
			className="absolute top-0 left-0 block h-[229px] w-[200%] animate-wave-drift-slow motion-reduce:animate-none"
		>
			<path
				opacity="0.84"
				d="M0 0V190C176 146 353 146 529 190S882 234 1058 190S1411 146 1587 190S1940 234 2116 190V0Z"
				className="fill-illustration-green-light"
			/>
		</svg>
		<svg
			viewBox="0 0 2116 229"
			preserveAspectRatio="none"
			className="absolute top-0 left-0 block h-[229px] w-[200%] animate-wave-drift motion-reduce:animate-none"
		>
			<path
				opacity="0.48"
				d="M0 0V146C176 102 353 102 529 146S882 190 1058 146S1411 102 1587 146S1940 190 2116 146V0Z"
				className="fill-illustration-green"
			/>
		</svg>
	</div>
);

export const MessageList = ({
	messages,
	isLoading,
	steps,
	liveSql,
	messageListLoading = false,
	onRetry,
	onStop,
	focusMessage,
	onSelectQuestion,
	activeQuestion,
	emptyInput,
}: MessageListProps) => {
	const { data } = useSession();
	const userName = data?.user?.name?.trim();
	const bottomRef = useRef<HTMLDivElement>(null);
	const scrollRef = useRef<HTMLDivElement>(null);

	// Re-pin to the bottom whenever the rendered content grows. `steps` is
	// tracked by identity rather than length because a step event that only
	// attaches a node's thought keeps the list the same length while making it
	// taller, and `liveSql` because the SQL block lands between step events —
	// neither would scroll into view otherwise.
	useEffect(() => {
		if (!focusMessage) return;
		const target = Array.from(
			scrollRef.current?.querySelectorAll<HTMLElement>('[data-message-id]') ?? [],
		).find((el) => el.dataset.messageId === focusMessage.id);
		target?.scrollIntoView({ behavior: 'smooth', block: 'start' });
	}, [focusMessage]);

	// A chat that has just been opened jumps to its end; only new content scrolls smoothly,
	// so opening a chat does not replay a long animated scroll from the top.
	const hasScrolledRef = useRef(false);
	useEffect(() => {
		if (messageListLoading || messages.length === 0) {
			hasScrolledRef.current = false;
			return;
		}
		bottomRef.current?.scrollIntoView({
			behavior: hasScrolledRef.current ? 'smooth' : 'instant',
		});
		hasScrolledRef.current = true;
	}, [messages.length, isLoading, steps, liveSql, messageListLoading]);

	if (messageListLoading) {
		return (
			<div
				className="flex flex-1 flex-col gap-4 bg-surface-default p-6"
				role="status"
				aria-label="Loading messages"
			>
				<SkeletonBlock className="h-16 w-2/3" />
				<SkeletonBlock className="ml-auto h-12 w-1/2" />
				<SkeletonBlock className="h-20 w-3/5" />
			</div>
		);
	}

	if (messages.length === 0 && !isLoading) {
		return (
			<div className="relative flex flex-1 flex-col overflow-y-auto bg-surface-system">
				<div className="absolute inset-x-0 top-0">
					<ChatWave />
				</div>
				<div className="flex flex-1 items-center justify-center px-6 py-10">
					<div className="flex w-full max-w-[738px] flex-col gap-10">
						<div className="flex flex-col gap-5">
							<div className="flex flex-col items-start gap-4">
								<div className="relative animate-icon-float motion-reduce:animate-none">
									<span
										aria-hidden
										className="absolute inset-0 animate-icon-ripple rounded-3xl bg-action motion-reduce:hidden"
									/>
									<div className="relative flex size-12 shrink-0 items-center justify-center rounded-3xl bg-action">
										<Icon
											name={IconName.ChatBubble}
											className="h-6 w-6 text-on-main"
											aria-hidden
										/>
									</div>
								</div>
								<h1 className="flex min-w-0 flex-col text-[32px] leading-9 font-semibold text-heading">
									{userName ? (
										<>
											<span className="wrap-anywhere">Hi {userName},</span>
											<span>what would you like to know?</span>
										</>
									) : (
										'What would you like to know?'
									)}
								</h1>
							</div>
							<p className="text-sm text-secondary">
								Ask AO anything about your data: the system will search your
								connected data and files, construct a SQL query, and return results.
							</p>
						</div>
						{emptyInput}
					</div>
				</div>
			</div>
		);
	}

	// A tag numbering the questions only helps when there is more than one.
	const questionCount = messages.filter((m) => m.role === 'user').length;

	return (
		<div ref={scrollRef} className="flex-1 overflow-y-auto bg-surface-system p-5">
			<div className="mx-auto flex min-h-full w-full max-w-[1240px] flex-col gap-3 p-5">
				{messages.map((msg, index) => (
					<div key={msg.id} data-message-id={msg.id} className="scroll-mt-5">
						<MessageBubble
							message={msg}
							question={
								msg.role === 'assistant'
									? messages.slice(0, index).findLast((m) => m.role === 'user')
											?.content
									: undefined
							}
							questionNumber={
								msg.role === 'user' && questionCount > 1
									? messages.slice(0, index + 1).filter((m) => m.role === 'user')
											.length
									: undefined
							}
							onSelectQuestion={
								msg.role === 'user'
									? onSelectQuestion?.(
											messages
												.slice(0, index + 1)
												.filter((m) => m.role === 'user').length,
										)
									: undefined
							}
							questionActive={
								msg.role === 'user' &&
								activeQuestion ===
									messages.slice(0, index + 1).filter((m) => m.role === 'user')
										.length
							}
							continued={
								msg.role !== 'user' && messages[index - 1]?.role === msg.role
							}
							// Only the latest answer can be asked again, and only when idle and it did not answer.
							onRetry={
								onRetry &&
								!isLoading &&
								isUnansweredReply(msg) &&
								index === messages.length - 1
									? () => onRetry(msg.id)
									: undefined
							}
						/>
					</div>
				))}
				{isLoading && <ThinkingMessage steps={steps} liveSql={liveSql} onStop={onStop} />}
				<div ref={bottomRef} />
			</div>
		</div>
	);
};
