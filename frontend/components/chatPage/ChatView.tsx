// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useBreadcrumbTrail } from '@/contexts/BreadcrumbContext';
import { ProductSpinner } from '@/common/Spinner';
import { usePathname, useRouter, useSearchParams } from 'next/navigation';
import { useChat } from '@/lib/useChat';
import { isUnansweredReply, saysCouldNotAnswer } from '@/lib/unansweredReply';
import { readSeen, writeSeen, type SeenStore } from '@/lib/chatSeen';
import type { ChatMessage, Conversation } from '@/types/chat';
import {
	conversationsApi,
	toConversation,
	type ConversationSummary,
	type ConversationDetail,
} from '@/api/conversations';
import { semanticCompilationApi } from '@/api/settings';
import { watchChat } from '@/api/chat';
import { ChatSidebar } from './ChatSidebar';
import { AnswerDetails } from './AnswerDetails';
import { Button } from '@/common/Button';
import { Hint } from '@/common/Hint';
import { TOOLBAR_BUTTON } from '@/common/SortMenu';
import { Icon, IconName } from '@/common/icons';
import { Size, ButtonTheme } from '@/enums/button';
import { MessageList } from './MessageList';
import { ChatInput } from './ChatInput';
import { StarterQuestions } from './StarterQuestions';
import { SemanticNotReady } from './SemanticNotReady';

type QuestionAnswer = {
	/** The question's place among the chat's questions, from 1. */
	number: number;
	/** The user message that asked it. */
	questionId: string;
	message: ChatMessage;
	sqlResponse?: string;
};

/**
 * The answer that ran SQL for each question, in order. Result rows may arrive on the chart
 * message that follows the query, so a later assistant message of the same question can
 * supply them. Questions the agent could not answer with SQL are left out.
 */
const answersByQuestion = (messages: ChatMessage[]): QuestionAnswer[] => {
	const answers: QuestionAnswer[] = [];
	let number = 0;
	let questionId = '';
	let current: QuestionAnswer | null = null;
	for (const m of messages) {
		if (m.role === 'user') {
			number++;
			questionId = m.id;
			current = null;
			continue;
		}
		if (m.role !== 'assistant' || number === 0) continue;
		if (!current && m.sql) {
			current = { number, questionId, message: m, sqlResponse: m.sqlResponse };
			answers.push(current);
		} else if (current && !current.sqlResponse && m.sqlResponse) {
			current.sqlResponse = m.sqlResponse;
		}
	}
	return answers;
};

export const ChatView = () => {
	const router = useRouter();
	const pathname = usePathname();
	const searchParams = useSearchParams();
	const rawFocus = searchParams.get('focus');
	const focusId = rawFocus != null && rawFocus.trim() !== '' ? rawFocus.trim() : null;

	const [activeConvId, setActiveConvId] = useState<string | null>(focusId);
	const [sidebarOpen, setSidebarOpen] = useState(false);
	const [historyCollapsed, setHistoryCollapsed] = useState(false);
	const [detailsOpen, setDetailsOpen] = useState(true);
	// The question whose answer the panel shows; only kept until the next message arrives.
	const [picked, setPicked] = useState<{ index: number; count: number } | null>(null);
	const [renaming, setRenaming] = useState(false);
	const [titleDraft, setTitleDraft] = useState('');
	const [conversations, setConversations] = useState<Conversation[]>([]);
	const [sidebarLoading, setSidebarLoading] = useState(true);
	const [messageListLoading, setMessageListLoading] = useState<boolean>(focusId != null);
	// null = still checking; false = semantic layer missing (block the chat area).
	const [semanticReady, setSemanticReady] = useState<boolean | null>(null);
	const loadedFocusRef = useRef<string | null>(null);
	// Advances on every focus change, so a slow load for a conversation that was left and returned
	// to is told apart from the load under way for it now.
	const loadSeqRef = useRef(0);
	// The conversation the latest send created, so a refusal can tell it from one the user chose.
	const firstSendConvRef = useRef<string | null>(null);
	// Text a refused first question leaves behind: its input has unmounted by then, so the input
	// that mounts in its place takes the text back.
	const [refusedDraft, setRefusedDraft] = useState<string | null>(null);
	// Chats left behind while their answer was still being worked on. The agent keeps running
	// server-side, so each is watched on its own stream just to know when it is done, which
	// lets the history list show it as busy meanwhile.
	const [runningIds, setRunningIds] = useState<ReadonlySet<string>>(new Set());
	// How a chat left behind ended, until the user opens it: marks its history row as unread.
	const [unreadStatus, setUnreadStatus] = useState<ReadonlyMap<string, 'success' | 'failed'>>(
		new Map(),
	);
	const backgroundWatchersRef = useRef(new Map<string, AbortController>());

	const {
		messages,
		setMessages,
		steps,
		liveSql,
		isLoading,
		sendMessage,
		resumeIfRunning,
		stopGeneration,
		clearConversation,
	} = useChat();

	const updateFocusInUrl = useCallback(
		(id: string | null) => {
			const params = new URLSearchParams(searchParams.toString());
			if (id) {
				params.set('focus', id);
			} else {
				params.delete('focus');
			}
			const query = params.toString();
			router.replace(query ? `${pathname}?${query}` : pathname, { scroll: false });
		},
		[router, pathname, searchParams],
	);

	// The open chat is always read; a chat opened or renamed is marked read at its new time.
	const activeConvIdRef = useRef(activeConvId);
	useEffect(() => {
		activeConvIdRef.current = activeConvId;
	}, [activeConvId]);
	const seenRef = useRef<SeenStore | null>(null);
	const quietIdsRef = useRef(new Set<string>());
	const markSeen = useCallback((id: string, updatedAt: number) => {
		seenRef.current = { ...(seenRef.current ?? readSeen()), [id]: updatedAt };
		writeSeen(seenRef.current);
		setUnreadStatus((prev) => {
			if (!prev.has(id)) return prev;
			const next = new Map(prev);
			next.delete(id);
			return next;
		});
	}, []);

	// A chat updated since it was last open is unread; its last answer says how it went.
	const classifyUnread = useCallback(async (id: string) => {
		try {
			const messages = toConversation(await conversationsApi.get(id)).messages;
			const last = [...messages].reverse().find((m) => m.role === 'assistant');
			if (!last) return;
			setUnreadStatus((prev) =>
				prev.has(id)
					? prev
					: new Map(prev).set(id, isUnansweredReply(last) ? 'failed' : 'success'),
			);
		} catch {
			// no mark this time
		}
	}, []);

	const refreshConversations = useCallback(async () => {
		try {
			const summaries = await conversationsApi.list();
			setConversations(
				summaries.map((s: ConversationSummary) => ({
					id: s.id,
					title: s.title || 'New conversation',
					messages: [],
					createdAt: new Date(s.created_at).getTime(),
				})),
			);
			const seen = seenRef.current ?? readSeen();
			for (const s of summaries) {
				const updated = new Date(s.updated_at).getTime();
				const quiet = quietIdsRef.current.delete(s.id);
				if (s.id === activeConvIdRef.current || quiet || seen[s.id] === undefined) {
					// First sight is the baseline, not news.
					markSeen(s.id, updated);
				} else if (updated > seen[s.id]) {
					void classifyUnread(s.id);
				}
			}
		} catch {
			// ignore fetch errors
		}
	}, [markSeen, classifyUnread]);

	// First load. `sidebarLoading` already starts true, so nothing is set up front.
	useEffect(() => {
		let cancelled = false;
		const loadSidebar = async () => {
			await refreshConversations();
			if (!cancelled) setSidebarLoading(false);
		};
		void loadSidebar();

		semanticCompilationApi
			.getStatus()
			.then((res) => {
				if (!cancelled) setSemanticReady(res.calculated);
			})
			.catch(() => {
				if (!cancelled) setSemanticReady(false);
			});
		return () => {
			cancelled = true;
		};
	}, [refreshConversations]);

	// When the URL stops naming a conversation, nothing is left to load. That is
	// state following a prop, so it is adjusted while rendering instead of by an
	// effect that would clear it a commit late.
	const [previousFocusId, setPreviousFocusId] = useState(focusId);
	if (previousFocusId !== focusId) {
		setPreviousFocusId(focusId);
		if (focusId == null) setMessageListLoading(false);
	}

	useEffect(() => {
		if (!focusId) {
			if (loadedFocusRef.current !== null) loadSeqRef.current += 1;
			loadedFocusRef.current = null;
			return;
		}
		if (loadedFocusRef.current === focusId) return;
		loadedFocusRef.current = focusId;
		loadSeqRef.current += 1;
		const loadSeq = loadSeqRef.current;
		clearConversation();

		// A load belongs to the conversation it was asked for, not to this run of the effect:
		// the effect also re-runs when a callback's identity changes, and that run returns early
		// because the load is already under way. Cancelling by run would drop its result and
		// leave the skeleton up for good, so a load is stale only once the focus has moved on.
		const isStale = () => loadSeqRef.current !== loadSeq;
		const loadFocused = async () => {
			setMessageListLoading(true);
			try {
				const detail: ConversationDetail = await conversationsApi.get(focusId);
				if (isStale()) return;
				const conv = toConversation(detail);
				setActiveConvId(detail.id);
				setMessages(conv.messages);
				resumeIfRunning(detail.id);
			} catch {
				if (isStale()) return;
				loadedFocusRef.current = null;
				updateFocusInUrl(null);
				setMessageListLoading(false);
			} finally {
				if (!isStale()) setMessageListLoading(false);
			}
		};
		void loadFocused();
	}, [focusId, setMessages, resumeIfRunning, clearConversation, updateFocusInUrl]);

	const stopBackgroundWatch = useCallback((id: string) => {
		backgroundWatchersRef.current.get(id)?.abort();
		backgroundWatchersRef.current.delete(id);
		setRunningIds((prev) => {
			if (!prev.has(id)) return prev;
			const next = new Set(prev);
			next.delete(id);
			return next;
		});
	}, []);

	// Called as the user leaves a chat. A chat that is still answering keeps going on the
	// server, so it is marked busy and followed on a stream of its own until it finishes.
	const keepWatchingInBackground = useCallback(
		(id: string | null) => {
			if (!id || !isLoading || backgroundWatchersRef.current.has(id)) return;
			const finish = (outcome: 'success' | 'failed' = 'success') => {
				if (!backgroundWatchersRef.current.has(id)) return;
				stopBackgroundWatch(id);
				setUnreadStatus((prev) => new Map(prev).set(id, outcome));
				void refreshConversations();
			};
			const controller = watchChat(id, {
				onStep: () => {},
				onResult: (event) => {
					// Without result rows there is no chart step to wait for. An answer that
					// says it could not answer counts as failed, like a run that errored.
					if (!event.answer.sql_response_from_db) {
						const { response, document_citations: citations } = event.answer;
						finish(saysCouldNotAnswer(response, citations) ? 'failed' : 'success');
					}
				},
				onCharts: () => finish(),
				onError: () => finish('failed'),
				onDone: () => finish(),
			});
			backgroundWatchersRef.current.set(id, controller);
			setRunningIds((prev) => new Set(prev).add(id));
		},
		[isLoading, refreshConversations, stopBackgroundWatch],
	);

	useEffect(() => {
		const watchers = backgroundWatchersRef.current;
		return () => {
			watchers.forEach((controller) => controller.abort());
			watchers.clear();
		};
	}, []);

	// Counts new-chat sessions: New chat starts a fresh one, so a creation still in flight for
	// an earlier session neither blocks the new session's first send nor switches the view.
	const chatSessionRef = useRef(0);
	const handleNewChat = useCallback(async () => {
		chatSessionRef.current += 1;
		// Clearing `loadedFocusRef` below would let the focus effect skip its own bump, so a load
		// still pending for the conversation being left must be dropped here.
		loadSeqRef.current += 1;
		keepWatchingInBackground(activeConvId);
		clearConversation();
		setActiveConvId(null);
		setSidebarOpen(false);
		loadedFocusRef.current = null;
		updateFocusInUrl(null);
		await refreshConversations();
	}, [
		activeConvId,
		clearConversation,
		keepWatchingInBackground,
		refreshConversations,
		updateFocusInUrl,
	]);

	// Following a link to /chat (the side nav icon, the breadcrumb) drops the `focus` of the
	// conversation that is open: that means "back to the empty chat", same as New chat.
	const lastFocusRef = useRef(focusId);
	useEffect(() => {
		const previous = lastFocusRef.current;
		lastFocusRef.current = focusId;
		if (previous && !focusId && activeConvId) void handleNewChat();
	}, [focusId, activeConvId, handleNewChat]);

	const handleSelectConversation = useCallback(
		async (id: string) => {
			if (id === activeConvId) {
				setSidebarOpen(false);
				updateFocusInUrl(id);
				return;
			}

			keepWatchingInBackground(activeConvId);
			stopBackgroundWatch(id);
			setUnreadStatus((prev) => {
				if (!prev.has(id)) return prev;
				const next = new Map(prev);
				next.delete(id);
				return next;
			});
			clearConversation();
			// Opening a chat here supersedes any load the URL started for another one: it would
			// otherwise land after this one and replace it. A second pick supersedes this one too.
			loadSeqRef.current += 1;
			const loadSeq = loadSeqRef.current;
			setMessageListLoading(true);
			try {
				const detail: ConversationDetail = await conversationsApi.get(id);
				if (loadSeqRef.current !== loadSeq) return;
				const conv = toConversation(detail);
				loadedFocusRef.current = id;
				setActiveConvId(id);
				markSeen(id, new Date(detail.updated_at).getTime());
				setMessages(conv.messages);
				resumeIfRunning(id);
				setSidebarOpen(false);
				updateFocusInUrl(id);
			} catch {
				// ignore fetch errors
			} finally {
				if (loadSeqRef.current === loadSeq) setMessageListLoading(false);
			}
		},
		[
			activeConvId,
			setMessages,
			resumeIfRunning,
			clearConversation,
			keepWatchingInBackground,
			stopBackgroundWatch,
			updateFocusInUrl,
			markSeen,
		],
	);

	const handleRename = useCallback(
		async (id: string, title: string) => {
			try {
				await conversationsApi.rename(id, title);
				quietIdsRef.current.add(id);
				await refreshConversations();
			} catch {
				// ignore
			}
		},
		[refreshConversations],
	);

	const handleDelete = useCallback(
		async (id: string) => {
			try {
				await conversationsApi.delete(id);
				if (activeConvId === id || loadedFocusRef.current === id) {
					// A history read for this chat may still be in flight; it must not bring the
					// deleted transcript back once the marker is cleared.
					loadSeqRef.current += 1;
					clearConversation();
					setActiveConvId(null);
					loadedFocusRef.current = null;
					updateFocusInUrl(null);
				}
				await refreshConversations();
			} catch {
				// ignore
			}
		},
		[activeConvId, clearConversation, refreshConversations, updateFocusInUrl],
	);

	const handleDeleteMany = useCallback(
		async (ids: string[]) => {
			await Promise.allSettled(ids.map((id) => conversationsApi.delete(id)));
			const focused = loadedFocusRef.current;
			if (
				(activeConvId && ids.includes(activeConvId)) ||
				(focused && ids.includes(focused))
			) {
				// See handleDelete: drop any history read still in flight for a deleted chat.
				loadSeqRef.current += 1;
				clearConversation();
				setActiveConvId(null);
				loadedFocusRef.current = null;
				updateFocusInUrl(null);
			}
			await refreshConversations();
		},
		[activeConvId, clearConversation, refreshConversations, updateFocusInUrl],
	);

	// A chat that is being opened has no name until the list or the chat itself arrives; showing
	// "New chat" meanwhile would flash a wrong title, so the header stays blank until then.
	const knownTitle = conversations.find((c) => c.id === activeConvId)?.title;
	const titlePending = !knownTitle && focusId != null && (sidebarLoading || messageListLoading);
	const activeTitle = knownTitle ?? (titlePending ? '' : 'New chat');

	// The top bar's trail names the open conversation after "Chat"; a new chat has no name yet.
	const trailTitle = conversations.find((c) => c.id === activeConvId)?.title;
	useBreadcrumbTrail(useMemo(() => (trailTitle ? [{ label: trailTitle }] : []), [trailTitle]));

	const questionAnswers = answersByQuestion(messages);
	const answerIndex =
		picked && picked.count === messages.length && picked.index < questionAnswers.length
			? picked.index
			: questionAnswers.length - 1;
	const answer = questionAnswers[answerIndex] ?? null;
	// Stepping to a question also brings it into view in the chat.
	const [focusMessage, setFocusMessage] = useState<{ id: string; nonce: number } | null>(null);
	const goToQuestion = (index: number) => {
		setPicked({ index, count: messages.length });
		setFocusMessage({ id: questionAnswers[index].questionId, nonce: Date.now() });
	};
	const showDetails = Boolean(answer && detailsOpen && semanticReady);
	// The empty state is a full-bleed greeting, so it has no conversation header.
	const isEmptyState =
		semanticReady === true && messages.length === 0 && !isLoading && !messageListLoading;

	const submitRename = useCallback(() => {
		const trimmed = titleDraft.trim();
		if (activeConvId && trimmed && trimmed !== activeTitle) {
			void handleRename(activeConvId, trimmed);
		}
		setRenaming(false);
	}, [titleDraft, activeConvId, activeTitle, handleRename]);

	// The new-chat session whose first conversation is being created, so a typed question and
	// a starter card can't each create one.
	const creatingSessionRef = useRef<number | null>(null);
	const handleSend = useCallback(
		async (text: string): Promise<boolean> => {
			let convId = activeConvId;
			if (!convId) {
				const session = chatSessionRef.current;
				if (creatingSessionRef.current === session) return false;
				creatingSessionRef.current = session;
				try {
					const title = text.slice(0, 200) || 'New conversation';
					const created = await conversationsApi.create(title);
					if (chatSessionRef.current !== session) {
						// The user started another new chat meanwhile; this one stays in the sidebar only.
						refreshConversations();
						return false;
					}
					convId = created.id;
					firstSendConvRef.current = convId;
					loadedFocusRef.current = convId;
					setActiveConvId(convId);
					updateFocusInUrl(convId);
					refreshConversations();
				} catch {
					return false;
				} finally {
					if (creatingSessionRef.current === session) creatingSessionRef.current = null;
				}
			}
			return sendMessage(text, convId);
		},
		[activeConvId, sendMessage, refreshConversations, updateFocusInUrl],
	);

	const handleInputSend = useCallback(
		async (text: string): Promise<boolean> => {
			// A refused question goes back only to the view it was typed in: the new chat, or the
			// conversation this send created, or the conversation it was sent to. If the user has
			// moved to another conversation meanwhile, its composer is not the place for it.
			const origin = activeConvIdRef.current;
			const session = chatSessionRef.current;
			firstSendConvRef.current = null;
			const accepted = await handleSend(text);
			if (!accepted && chatSessionRef.current === session) {
				const now = activeConvIdRef.current;
				const sameView =
					now === origin || (origin === null && now === firstSendConvRef.current);
				if (sameView) setRefusedDraft(text);
			}
			return accepted;
		},
		[handleSend],
	);

	// Asks a failed answer's question again: drops that answer and its question, then sends it anew.
	const handleRetry = useCallback(
		(messageId: string) => {
			const index = messages.findIndex((m) => m.id === messageId);
			const question = messages
				.slice(0, index)
				.reverse()
				.find((m) => m.role === 'user');
			if (index < 0 || !question) return;
			setMessages((prev) => prev.filter((m) => m.id !== messageId && m.id !== question.id));
			void handleSend(question.content);
		},
		[messages, setMessages, handleSend],
	);

	// The open chat counts as working too while its own answer is being written.
	const sidebarRunningIds =
		isLoading && activeConvId ? new Set([...runningIds, activeConvId]) : runningIds;

	return (
		<div className="flex h-full bg-surface-default dark:bg-surface-system">
			<ChatSidebar
				conversations={conversations}
				activeId={activeConvId}
				onSelect={handleSelectConversation}
				onNewChat={handleNewChat}
				onRename={handleRename}
				onDelete={handleDelete}
				onDeleteMany={handleDeleteMany}
				isOpen={sidebarOpen}
				onToggle={() => setSidebarOpen((o) => !o)}
				sidebarLoading={sidebarLoading}
				collapsed={historyCollapsed}
				onCollapse={() => setHistoryCollapsed(true)}
				onExpand={() => setHistoryCollapsed(false)}
				runningIds={sidebarRunningIds}
				unreadStatus={unreadStatus}
				hideNewChat={isEmptyState}
			/>

			<div className="flex min-w-0 flex-1 flex-col">
				{!isEmptyState && (
					<header className="flex shrink-0 items-center justify-between gap-2 border-b border-divider bg-surface-default py-4 pr-5 pl-7 sm:pl-10">
						<div className="flex min-w-0 items-center gap-2">
							<Hint text="Go back to New chat">
								<button
									type="button"
									onClick={handleNewChat}
									aria-label="Go back to New chat"
									className={`inline-flex shrink-0 cursor-pointer items-center justify-center transition-colors focus-visible:outline-2 focus-visible:outline-action ${TOOLBAR_BUTTON}`}
								>
									<Icon name={IconName.ChevronDoubleLeft} className="h-6 w-6" />
								</button>
							</Hint>
							<Icon
								name={IconName.ChatBubble}
								className="h-6 w-6 shrink-0 text-body"
								aria-hidden
							/>
							{renaming ? (
								<>
									<div className="flex min-h-9 max-w-full min-w-0 items-center rounded-lg border border-dashed border-[var(--color-text-edit)] bg-[var(--color-surface-text-edit)] px-4">
										<input
											autoFocus
											value={titleDraft}
											onChange={(e) => setTitleDraft(e.target.value)}
											onBlur={submitRename}
											onKeyDown={(e) => {
												if (e.key === 'Enter') submitRename();
												if (e.key === 'Escape') setRenaming(false);
											}}
											aria-label="Conversation title"
											className="field-sizing-content min-w-24 bg-transparent py-0.5 text-sm text-body outline-none"
										/>
									</div>
									<button
										type="button"
										aria-label="Dismiss rename"
										onMouseDown={(e) => e.preventDefault()}
										onClick={() => setRenaming(false)}
										className="flex h-6 w-6 shrink-0 cursor-pointer items-center justify-center opacity-60 transition-opacity hover:opacity-100 focus-visible:outline-2 focus-visible:outline-action"
									>
										<Icon name={IconName.StatusError} className="h-5 w-5" />
									</button>
									<button
										type="button"
										aria-label="Approve rename"
										onMouseDown={(e) => e.preventDefault()}
										onClick={submitRename}
										className="flex h-6 w-6 shrink-0 cursor-pointer items-center justify-center opacity-60 focus-visible:outline-2 focus-visible:outline-action"
									>
										<Icon name={IconName.StatusSuccess} className="h-6 w-6" />
									</button>
								</>
							) : (
								<>
									<h1
										className="truncate py-1 text-xl leading-7 font-semibold text-heading"
										aria-busy={titlePending}
									>
										{activeTitle}
									</h1>
									{activeConvId && !titlePending && (
										<Hint text="Rename conversation">
											<Button
												theme={ButtonTheme.IconNeutral}
												size={Size.SMALL}
												iconOnly
												type="button"
												onClick={() => {
													setTitleDraft(activeTitle);
													setRenaming(true);
												}}
												aria-label="Rename conversation"
											>
												<Icon name={IconName.Edit} className="h-6 w-6" />
											</Button>
										</Hint>
									)}
								</>
							)}
						</div>
						<div className="ml-auto flex shrink-0 items-center gap-2">
							{answer && (
								<Hint
									text={
										detailsOpen ? 'Hide answer details' : 'Show answer details'
									}
								>
									<Button
										theme={ButtonTheme.IconNeutral}
										size={Size.SMALL}
										iconOnly
										type="button"
										onClick={() => setDetailsOpen((o) => !o)}
										aria-label={
											detailsOpen
												? 'Hide answer details'
												: 'Show answer details'
										}
										aria-pressed={detailsOpen}
									>
										<Icon
											name={
												detailsOpen
													? IconName.SidePanel
													: IconName.SidePanelOff
											}
											className="h-6 w-6"
										/>
									</Button>
								</Hint>
							)}
						</div>
					</header>
				)}

				<div className="flex min-h-0 flex-1">
					<main
						className={`flex min-w-0 flex-1 flex-col ${showDetails ? 'border-r border-divider' : ''}`}
					>
						{semanticReady == null ? (
							<div className="flex flex-1 items-center justify-center">
								<ProductSpinner aria-label="Checking semantic layer" />
							</div>
						) : !semanticReady ? (
							<SemanticNotReady />
						) : (
							<>
								<MessageList
									messages={messages}
									isLoading={isLoading}
									steps={steps}
									liveSql={liveSql}
									messageListLoading={messageListLoading}
									onRetry={handleRetry}
									onStop={stopGeneration}
									focusMessage={focusMessage}
									activeQuestion={showDetails ? (answer?.number ?? null) : null}
									onSelectQuestion={(number) => {
										const index = questionAnswers.findIndex(
											(a) => a.number === number,
										);
										if (index < 0) return undefined;
										return () => {
											goToQuestion(index);
											setDetailsOpen(true);
										};
									}}
									emptyInput={
										<div className="flex flex-col gap-8">
											<ChatInput
												variant="hero"
												onSend={handleInputSend}
												draft={refusedDraft}
												onDraftUsed={() => setRefusedDraft(null)}
												onStop={stopGeneration}
												isLoading={isLoading}
											/>
											<StarterQuestions onAsk={handleSend} />
										</div>
									}
								/>

								{!isEmptyState && (
									<ChatInput
										onSend={handleInputSend}
										draft={refusedDraft}
										onDraftUsed={() => setRefusedDraft(null)}
										onStop={stopGeneration}
										isLoading={isLoading}
										placeholder="Ask a follow-up about this…"
									/>
								)}
							</>
						)}
					</main>

					{showDetails && answer && (
						<div className="hidden xl:flex">
							<AnswerDetails
								message={answer.message}
								questionNumber={answer.number}
								onPrevious={
									questionAnswers.length > 1
										? () =>
												goToQuestion(
													(answerIndex - 1 + questionAnswers.length) %
														questionAnswers.length,
												)
										: undefined
								}
								onNext={
									questionAnswers.length > 1
										? () =>
												goToQuestion(
													(answerIndex + 1) % questionAnswers.length,
												)
										: undefined
								}
							/>
						</div>
					)}
				</div>
			</div>
		</div>
	);
};
