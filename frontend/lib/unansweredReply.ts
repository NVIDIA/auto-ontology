// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ChatMessage, DocumentCitation } from '@/types/chat';

/** Phrases an answer uses to say it could not produce what was asked for. */
const COULD_NOT_ANSWER =
	/\b(?:couldn['’]t|could not|can['’]t|cannot|can not|unable to|wasn['’]t able|was not able|not able to|failed to|something went wrong|don['’]t have (?:access|the data|enough))\b/i;

/**
 * True when the wording says the answer could not be produced. Never for an answer that
 * cites a document: "Contractors cannot expense flights" quotes a policy.
 */
export const saysCouldNotAnswer = (
	text: string,
	documentCitations?: DocumentCitation[] | null,
): boolean => !documentCitations?.length && COULD_NOT_ANSWER.test(text);

/**
 * True for an answer that says it could not answer: one that ran no query, cites no
 * document and drew no chart, and whose wording is an inability ("I couldn't calculate…"). The backend
 * stores these as ordinary replies, so the wording is the only signal; a retry
 * offered on a false match costs the user one click.
 */
export const isUnansweredReply = (message: ChatMessage): boolean => {
	if (message.role !== 'assistant') return false;
	if (message.failed) return true;
	if (message.sqlResponse) return false;
	if (/```chart/.test(message.content)) return false;
	return saysCouldNotAnswer(message.content, message.documentCitations);
};
