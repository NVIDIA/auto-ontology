// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { Prompt } from '@/api/settings';

/**
 * The prompt fields the API returns. `digests` stays out: it names the
 * catalog tables and columns the compile derived from the text.
 */
export const PROMPT_FIELDS = { id: true, content: true, created_at: true } as const;

/**
 * The list to adopt after a create failed, or `null` to keep the current one.
 *
 * The create may have committed with its response lost, so a reload holding
 * `content` means it succeeded. Any other reload is not adopted: the editor
 * updates `prompts[0]` once the list is non-empty, so a prompt someone else
 * created would become the target of the retry.
 */
export const promptsAfterFailedCreate = (current: Prompt[], content: string): Prompt[] | null =>
	current.some((p) => p.content === content) ? current : null;

/**
 * Whether saving `next` over `current` voids the prompt's digests, so the next
 * semantic compile of each database digests the text again. Saving the same
 * text does not.
 */
export const clearsDigest = (current: string, next: string): boolean => current !== next;
