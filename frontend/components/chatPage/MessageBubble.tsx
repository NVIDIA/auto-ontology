// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Hint } from '@/common/Hint';
import { useMemo, useRef, useState } from 'react';
import type { ChatMessage, DocumentCitation } from '@/types/chat';
import { Button, CopyButton } from '@/common/Button';
import { ButtonTheme, Size } from '@/enums/button';
import { formatDate } from '@/common/date';
import { parseSqlResponse, type ParsedTable } from '@/lib/parseSqlResponse';
import { useSession } from '@/auth/auth-client';
import { UserAvatar } from '@/common/UserAvatar';
import { downloadCsvText, tableToCsv } from '@/components/ResultChart';
import { printChartAsPdf } from '@/components/ResultChart/export-pdf';
import { firstMarkdownTable, splitAtMarkdownTable } from '@/lib/formatMessageContent';
import { DocumentPassageModal } from './DocumentPassageModal';
import { DynamicTable } from './DynamicTable';
import { FormattedContent } from './FormattedContent';
import { Icon, IconName } from '@/common/icons';
import { useRouter } from 'next/navigation';
import { Tag } from '@/common/Tag';
import { findTableHref, sourcesOf, useResolvedSources, type Source } from '@/lib/sqlSources';

type SingleCellResult = { column: string; value: string };

type QueryResultsSectionProps = {
	sqlResponse: string | undefined;
	parsedTable: ParsedTable | null;
	singleCell: SingleCellResult | null;
	timestamp: ChatMessage['timestamp'];
	/** Short title the agent gave the table; empty on older answers. */
	title?: string;
	className?: string;
};

const exportTable = (table: ParsedTable, timestamp: ChatMessage['timestamp']) => {
	const { filename, csv } = tableToCsv(
		table,
		`query-results-${formatDate(timestamp, 'YYYYMMDD-HHmm')}`,
	);
	downloadCsvText(filename, csv);
};

const QueryResultsSection = ({
	sqlResponse,
	parsedTable,
	singleCell,
	timestamp,
	title,
	className,
}: QueryResultsSectionProps) => (
	<div className={className}>
		<div className="mb-2 flex items-center justify-between gap-3">
			<span className="text-base font-semibold leading-6 text-heading">
				{title || 'Query results'}
			</span>
			{parsedTable && (
				<Hint text="Download the Query Results as CSV">
					<Button
						theme={ButtonTheme.SecondaryClear}
						size={Size.REGULAR}
						iconPosition="left"
						onClick={() => exportTable(parsedTable, timestamp)}
					>
						<Icon name={IconName.Download} className="h-6 w-6" />
						CSV
					</Button>
				</Hint>
			)}
		</div>
		{!sqlResponse && <p className="text-xs italic text-secondary">null</p>}
		{sqlResponse && singleCell && (
			<div className="rounded-lg border border-divider bg-surface-default px-3 py-2">
				<span className="text-xs text-secondary">{singleCell.column}: </span>
				<span className="text-sm font-semibold text-heading">{singleCell.value}</span>
			</div>
		)}
		{sqlResponse && parsedTable && !singleCell && <DynamicTable table={parsedTable} />}
		{sqlResponse && !parsedTable && (
			<div className="group relative overflow-hidden rounded-lg bg-surface-code">
				<div className="flex items-center justify-between border-b border-divider px-3 py-1.5">
					{/* Dark in both themes, so the light-theme text tokens do not apply here. */}
					<span className="text-xs font-semibold text-disabled">Raw</span>
					<CopyButton className="text-disabled!" text={sqlResponse} />
				</div>
				<pre className="overflow-x-auto p-3 text-xs text-light">
					<code>{sqlResponse}</code>
				</pre>
			</div>
		)}
	</div>
);

type MessageBubbleProps = {
	message: ChatMessage;
	/** The question this answer replies to; titles a result table that has no title of its own. */
	question?: string;
	/** Given only to a failed answer that can be asked again. */
	onRetry?: () => void;
	/** Follows another agent answer: no name, time or icon of its own. */
	continued?: boolean;
	/** For a question: its place among the chat's questions, shown as a "Question N" tag. */
	questionNumber?: number;
	/** Makes the question's tag clickable: it shows this question's answer details. */
	onSelectQuestion?: () => void;
	/** The details panel is showing this question's answer: its tag is highlighted. */
	questionActive?: boolean;
};

/** True when the assistant message embeds a ResultChart fence (illumex Message 2). */
const hasEmbeddedChart = (content: string): boolean =>
	/(^|\n)```(?:chart|chart-carousel)\b/.test(content);

const MessageMeta = ({
	name,
	timestamp,
	badge,
	onBadgeClick,
	badgeActive = false,
}: {
	name: string;
	timestamp: number;
	badge?: string;
	onBadgeClick?: () => void;
	badgeActive?: boolean;
}) => (
	<div className="flex h-9 items-center gap-[7px] whitespace-nowrap">
		{badge && <Tag label={badge} muted small selected={badgeActive} onClick={onBadgeClick} />}
		<div className="flex items-baseline gap-[7px]">
			<span className="text-sm leading-5 font-semibold text-body">{name}</span>
			<time className="text-xs leading-5 text-secondary">
				{formatDate(timestamp, 'h:mm A')}
			</time>
		</div>
	</div>
);

/**
 * The row under an answer: each table it was read from, as a link to its page in Data,
 * and each document passage it cites, which opens the passage. Open from the start when
 * there are passages: they are the only sign of where an answer in words came from.
 */
const SourceLinks = ({
	sources,
	citations,
}: {
	sources: Source[];
	citations: DocumentCitation[];
}) => {
	const router = useRouter();
	const [expanded, setExpanded] = useState(citations.length > 0);
	const [opened, setOpened] = useState<DocumentCitation | null>(null);
	const resolved = useResolvedSources(sources);
	const open = async (source: Source) => {
		try {
			router.push(await findTableHref(source));
		} catch {
			router.push('/data');
		}
	};
	return (
		<div className="flex flex-col gap-2 text-sm">
			{/* Pulled back over the button's own padding and border so the label lines up with the text. */}
			<div className="-ml-2">
				<Button
					theme={ButtonTheme.Minimal}
					size={Size.SMALL}
					iconPosition="right"
					aria-expanded={expanded}
					onClick={() => setExpanded((open) => !open)}
				>
					Sources ({sources.length + citations.length})
					<Icon
						name={expanded ? IconName.ChevronDown : IconName.ChevronRight}
						className="h-6 w-6"
					/>
				</Button>
			</div>
			{expanded && (
				<div className="flex flex-wrap items-center gap-x-2 gap-y-2">
					{sources.map((source) => {
						const database = resolved
							.get(source.name)
							?.crumbs.find((crumb) => crumb.type === 'database')?.label;
						return (
							<Tag
								key={source.name}
								outline
								label={`${database ? `${database}.` : ''}${source.name}`}
								onClick={() => void open(source)}
							/>
						);
					})}
					{citations.map((citation) => (
						<Tag
							key={`${citation.document_key}-${citation.ordinal}-${citation.content_hash}`}
							outline
							wrap
							label={citation.label}
							onClick={() => setOpened(citation)}
						/>
					))}
				</div>
			)}
			<DocumentPassageModal citation={opened} onClose={() => setOpened(null)} />
		</div>
	);
};

export const MessageBubble = ({
	message,
	question,
	onRetry,
	continued = false,
	questionNumber,
	onSelectQuestion,
	questionActive = false,
}: MessageBubbleProps) => {
	const { data } = useSession();
	const isUser = message.role === 'user';
	const parsedTable = useMemo(() => parseSqlResponse(message.sqlResponse), [message.sqlResponse]);

	const singleCellResult = useMemo<SingleCellResult | null>(() => {
		if (!parsedTable) return null;
		if (parsedTable.rows.length !== 1 || parsedTable.columns.length !== 1) return null;
		const [column] = parsedTable.columns;
		return { column, value: parsedTable.rows[0][column] ?? '' };
	}, [parsedTable]);

	// Illumex layout:
	// Message 1 — text; its SQL is listed in the Answer Details panel
	// Message 2 — charts only, OR table only
	const showCharts = !isUser && hasEmbeddedChart(message.content);
	const showQueryResults = !isUser && !showCharts && Boolean(message.sqlResponse);
	// A result table's content is its title, not prose.
	const showText = Boolean(message.content.trim()) && !showQueryResults;
	const sources = useMemo(() => (message.sql ? sourcesOf(message.sql) : []), [message.sql]);

	const citations = message.documentCitations ?? [];
	const hasSources = sources.length + citations.length > 0;

	// The PDF takes the whole answer, the written text and the table, not the table alone.
	const answerRef = useRef<HTMLDivElement>(null);
	// A table written into the answer text gets its own card, with the same PDF/CSV actions a
	// chart has; the rest of the text stays in the answer card above it.
	// The split counts only when its table parses, so the answer never goes blank.
	const answerSplit = useMemo(() => {
		if (isUser || showCharts) return null;
		const parts = splitAtMarkdownTable(message.content);
		const table = parts ? firstMarkdownTable(parts.table) : null;
		return parts && table ? { parts, table } : null;
	}, [isUser, showCharts, message.content]);
	const answerParts = answerSplit?.parts ?? null;
	// CSV exports the very table the card shows, parsed from the same split.
	const answerTable = answerSplit?.table ?? null;
	const proseText = answerParts ? answerParts.prose : message.content;
	const showProse = showText && Boolean(proseText.trim());

	if (isUser) {
		const name = data?.user?.name ?? '';
		return (
			<div className="group flex items-start justify-end gap-2 overflow-hidden pl-11">
				<div className="flex min-w-0 flex-1 flex-col items-end gap-1">
					<MessageMeta
						name="You"
						timestamp={message.timestamp}
						badge={questionNumber ? `Question ${questionNumber}` : undefined}
						onBadgeClick={onSelectQuestion}
						badgeActive={questionActive}
					/>
					<div className="max-w-full rounded-[20px] rounded-tr-md bg-action-selected p-4 dark:bg-divider text-sm font-semibold text-body">
						<FormattedContent content={message.content} className="text-sm" />
					</div>
					{/* Shown while the row is hovered or focused; the space is kept so nothing shifts. */}
					<div className="flex h-6 items-center">
						<CopyButton text={message.content} />
					</div>
				</div>
				<div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-divider bg-surface-default">
					<UserAvatar image={data?.user?.image} size="md">
						{name.charAt(0).toUpperCase() || (
							<Icon name={IconName.User} className="h-4 w-4" />
						)}
					</UserAvatar>
				</div>
			</div>
		);
	}

	return (
		<div className="group flex items-start gap-[9px] pr-11">
			{/* An answer that follows another answer skips the name and icon, keeping the column. */}
			<div
				className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg ${
					continued ? 'invisible h-0' : 'bg-action'
				}`}
			>
				{!continued && (
					<Icon name={IconName.ChatBubble} className="h-6 w-6 text-on-main" aria-hidden />
				)}
			</div>
			<>
				<div className="flex min-w-0 flex-1 flex-col">
					{!continued && (
						<div className="pb-1">
							<MessageMeta name="AO Agent" timestamp={message.timestamp} />
						</div>
					)}
					<div ref={answerRef} className="flex flex-col">
						{(showProse || showQueryResults || !answerParts) && (
							<div className="relative flex flex-col gap-4 rounded-[20px] rounded-tl-md bg-surface-default p-4 text-body">
								{showProse && (
									<FormattedContent content={proseText} className="text-sm" />
								)}
								{showQueryResults && (
									<QueryResultsSection
										sqlResponse={message.sqlResponse}
										parsedTable={parsedTable}
										singleCell={singleCellResult}
										timestamp={message.timestamp}
										title={message.content.trim() || question?.trim()}
									/>
								)}
								{!answerParts && hasSources && (
									<SourceLinks sources={sources} citations={citations} />
								)}
							</div>
						)}
						{answerParts && answerTable && (
							<div
								className={`flex flex-col gap-4 rounded-[20px] bg-surface-default p-4 text-body ${
									showProse ? 'mt-2' : 'rounded-tl-md'
								}`}
							>
								<div className="flex items-center justify-between gap-3">
									<span className="line-clamp-2 min-w-0 text-base leading-6 font-semibold text-heading">
										{question?.trim() || 'Answer table'}
									</span>
									<div
										className="flex shrink-0 items-center gap-2"
										data-chart-screen-only
									>
										<Hint text="Download the Answer as PDF">
											<Button
												theme={ButtonTheme.SecondaryClear}
												size={Size.REGULAR}
												iconPosition="left"
												onClick={() => {
													if (answerRef.current)
														printChartAsPdf(
															answerRef.current,
															'AO Agent answer',
														);
												}}
											>
												<Icon name={IconName.Pdf} className="h-6 w-6" />
												PDF
											</Button>
										</Hint>
										<Hint text="Download the Table as CSV">
											<Button
												theme={ButtonTheme.SecondaryClear}
												size={Size.REGULAR}
												iconPosition="left"
												onClick={() =>
													exportTable(answerTable, message.timestamp)
												}
											>
												<Icon
													name={IconName.Download}
													className="h-6 w-6"
												/>
												CSV
											</Button>
										</Hint>
									</div>
								</div>
								<FormattedContent content={answerParts.table} className="text-sm" />
								{hasSources && (
									<SourceLinks sources={sources} citations={citations} />
								)}
							</div>
						)}
					</div>
					{(showText || onRetry) && (
						<div className="mt-2 flex h-6 items-center gap-2">
							{onRetry && (
								<div className="-ml-2">
									<Button
										theme={ButtonTheme.Minimal}
										size={Size.SMALL}
										iconPosition="left"
										onClick={onRetry}
									>
										<Icon name={IconName.Refresh} className="h-6 w-6" />
										Retry
									</Button>
								</div>
							)}
							{showText && !onRetry && <CopyButton text={message.content} />}
						</div>
					)}
				</div>
			</>
		</div>
	);
};
