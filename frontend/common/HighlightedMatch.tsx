// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const escapeRegExp = (value: string): string => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

/**
 * Text with every occurrence of the typed query marked, as in global search, for a
 * list that is filtered by "contains the query".
 */
export const HighlightedMatch = ({ text, query }: { text: string; query: string }) => {
	const needle = query.trim();
	if (needle === '') return <>{text}</>;

	const parts = text.split(new RegExp(`(${escapeRegExp(needle)})`, 'gi'));
	return (
		<>
			{parts.map((part, index) =>
				part.toLowerCase() === needle.toLowerCase() ? (
					<mark
						key={`${part}-${index}`}
						className="rounded-sm bg-action-selected text-inherit"
					>
						{part}
					</mark>
				) : (
					<span key={`${part}-${index}`}>{part}</span>
				),
			)}
		</>
	);
};
