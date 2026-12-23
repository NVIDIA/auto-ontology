// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Held as the only entry of a Certification or Tags selection to mean "nothing is
 * ticked": an empty selection already means "no filter", so it cannot say so itself.
 * The graph then shows no Terms, and no request is made.
 */
export const NOTHING_SELECTED = '__nothing__';

/** The Terms matching a selection with nothing ticked: none. */
export const NO_TERM_IDS: ReadonlySet<string> = new Set();
