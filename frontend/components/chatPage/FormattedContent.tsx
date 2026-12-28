// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { HighlightedSql } from '@/common/HighlightedSql';
import { Fragment, useMemo, type ReactNode } from 'react';
import {
	MessageType,
	formatAndModifyContent,
	type ContentSegment,
} from '@/lib/formatMessageContent';
import { ChartBlock, fenceBareSpecs } from '@/components/ResultChart';

type FormattedContentProps = {
	content: string;
	className?: string;
};

const renderCodeFallback = (text: string, key: number) => (
	<pre
		key={key}
		className="my-2 overflow-x-auto rounded-lg bg-surface-code p-3 text-sm text-action-text"
	>
		<code>
			<HighlightedSql code={text} />
		</code>
	</pre>
);

const renderInline = (segments: ContentSegment[]) =>
	segments.map((segment, index) => renderSegment(segment, index));

const renderSegment = (segment: ContentSegment, key: number): ReactNode => {
	switch (segment.type) {
		case MessageType.INLINE_CODE:
			return (
				<code
					key={key}
					className="rounded bg-divider px-1 py-0.5 font-mono text-[0.8125rem] text-heading"
				>
					{segment.text}
				</code>
			);

		case MessageType.BULLET:
			return (
				<div key={key} className="flex gap-2 py-1.5 pl-1">
					<span aria-hidden="true" className="select-none text-secondary">
						•
					</span>
					<div className="min-w-0 flex-1">{renderInline(segment.children)}</div>
				</div>
			);

		case MessageType.TABLE:
			return (
				<div
					key={key}
					className="my-2 overflow-x-auto rounded-lg border border-divider first:mt-0"
				>
					<table className="w-full border-collapse text-left text-sm">
						<thead className="bg-surface-system">
							<tr>
								{segment.header.map((cell, c) => (
									<th key={c} className="px-3 py-2 font-semibold text-heading">
										{renderInline(cell)}
									</th>
								))}
							</tr>
						</thead>
						<tbody>
							{segment.rows.map((row, r) => (
								<tr key={r} className="border-t border-divider">
									{row.map((cell, c) => (
										<td key={c} className="px-3 py-2 align-top text-body">
											{renderInline(cell)}
										</td>
									))}
								</tr>
							))}
						</tbody>
					</table>
				</div>
			);

		case MessageType.TEXT:
			return <Fragment key={key}>{segment.text}</Fragment>;

		case MessageType.BOLD:
			return (
				<strong key={key} className="font-semibold">
					{segment.text}
				</strong>
			);

		case MessageType.LINK:
			return (
				<a
					key={key}
					href={segment.url}
					target="_blank"
					rel="noopener noreferrer"
					className="text-action-text underline hover:text-action-fill-hover"
				>
					{segment.text}
				</a>
			);

		case MessageType.LINK_BOLD:
			return (
				<a
					key={key}
					href={segment.url}
					target="_blank"
					rel="noopener noreferrer"
					className="font-semibold text-action-text underline hover:text-action-fill-hover"
				>
					{segment.text}
				</a>
			);

		case MessageType.CHART:
		case MessageType.CHART_CAROUSEL:
			return (
				<div key={key} className="my-3 first:mt-0 last:mb-0">
					<ChartBlock
						raw={segment.text}
						fallback={
							<pre className="my-2 overflow-x-auto rounded-lg bg-surface-code p-3 text-sm text-action-text">
								<code>{segment.text}</code>
							</pre>
						}
					/>
				</div>
			);

		case MessageType.CODE:
			return renderCodeFallback(segment.text, key);

		case MessageType.NEW_LINE:
			return <br key={key} />;
	}
};

const isInline = (segment: ContentSegment) =>
	segment.type !== MessageType.TABLE &&
	segment.type !== MessageType.BULLET &&
	segment.type !== MessageType.NEW_LINE &&
	segment.type !== MessageType.CHART &&
	segment.type !== MessageType.CHART_CAROUSEL &&
	segment.type !== MessageType.CODE;

/** Indices of the inline run that introduces a table ("The top 5 are:") or a list ("Related measures:"). */
const leadInIndices = (segments: ContentSegment[]): Set<number> => {
	const indices = new Set<number>();
	const isGap = (seg: ContentSegment) =>
		seg.type === MessageType.NEW_LINE ||
		(seg.type === MessageType.TEXT && seg.text.trim() === '');
	segments.forEach((segment, index) => {
		const isList =
			segment.type === MessageType.BULLET && segments[index - 1]?.type !== MessageType.BULLET;
		if (segment.type !== MessageType.TABLE && !isList) return;
		let i = index - 1;
		while (i >= 0 && isGap(segments[i])) i--;
		const run: number[] = [];
		while (i >= 0 && isInline(segments[i])) {
			run.push(i);
			i--;
		}
		// A list is only introduced by a line that ends in a colon.
		const last = segments[run[0]];
		const endsWithColon =
			last !== undefined && 'text' in last && String(last.text).trim().endsWith(':');
		if (!isList || endsWithColon) run.forEach((r) => indices.add(r));
	});
	return indices;
};

/** Line breaks and blank text hugging a table: the table's own margin spaces it. */
const tableGapIndices = (segments: ContentSegment[]): Set<number> => {
	const indices = new Set<number>();
	const isGap = (seg: ContentSegment) =>
		seg.type === MessageType.NEW_LINE ||
		(seg.type === MessageType.TEXT && seg.text.trim() === '');
	segments.forEach((segment, index) => {
		if (segment.type !== MessageType.TABLE) return;
		for (let i = index - 1; i >= 0 && isGap(segments[i]); i--) indices.add(i);
		for (let i = index + 1; i < segments.length && isGap(segments[i]); i++) indices.add(i);
	});
	return indices;
};

export const FormattedContent = ({ content, className }: FormattedContentProps) => {
	const segments = useMemo(() => formatAndModifyContent(fenceBareSpecs(content)), [content]);
	const leadIns = useMemo(() => leadInIndices(segments), [segments]);
	const nextToTable = useMemo(() => tableGapIndices(segments), [segments]);
	// The first bullet under a heading-style lead-in gets room below that heading.
	const listAfterLeadIn = useMemo(() => {
		const indices = new Set<number>();
		segments.forEach((segment, index) => {
			if (segment.type !== MessageType.BULLET) return;
			let i = index - 1;
			while (i >= 0 && segments[i].type === MessageType.NEW_LINE) i--;
			if (i >= 0 && leadIns.has(i)) indices.add(index);
		});
		return indices;
	}, [segments, leadIns]);

	return (
		<div className={className}>
			{segments.map((segment, index) =>
				nextToTable.has(index) ? null : listAfterLeadIn.has(index) ? (
					<div key={index} className="mt-2">
						{renderSegment(segment, index)}
					</div>
				) : leadIns.has(index) ? (
					<span key={index} className="text-base font-semibold leading-6">
						{renderSegment(segment, index)}
					</span>
				) : (
					renderSegment(segment, index)
				),
			)}
		</div>
	);
};
