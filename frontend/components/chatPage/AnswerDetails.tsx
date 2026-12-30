// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useCallback, useMemo, useState } from 'react';
import { useRouter } from 'next/navigation';
import type { ChatMessage, DocumentCitation } from '@/types/chat';
import { Tag } from '@/common/Tag';
import { Button, CopyButton } from '@/common/Button';
import { Modal } from '@/common/modal';
import { ButtonTheme, Size } from '@/enums/button';
import { Icon, IconName } from '@/common/icons';
import { tokenizeSql } from '@/lib/sql';
import {
	findTableHref,
	sourcesOf,
	useResolvedSources,
	type ResolvedSource,
	type Source,
} from '@/lib/sqlSources';
import { Hint } from '@/common/Hint';
import { DocumentPassageModal } from './DocumentPassageModal';

type AnswerDetailsProps = {
	/** The answer whose query is shown: the latest assistant message that ran SQL. */
	message: ChatMessage;
	/** Which question this answers; with the arrows below it steps through the chat's questions. */
	questionNumber: number;
	onPrevious?: () => void;
	onNext?: () => void;
};

// Words that read as keywords in the design's code panel but not to the tokenizer.
const EXTRA_KEYWORDS = new Set(['date', 'timestamp']);

/** The code panel is dark in both themes, so its colours are fixed rather than theme tokens. */
const CodeText = ({ code }: { code: string }) => (
	<>
		{tokenizeSql(code).map((token, index) => (
			<span
				key={index}
				className={
					token.type === 'keyword' ||
					(token.type === 'word' && EXTRA_KEYWORDS.has(token.text.toLowerCase()))
						? 'text-[#8ad21a]'
						: undefined
				}
			>
				{token.text}
			</span>
		))}
	</>
);

/** The trail under a source's title: its database and schema, as the catalog names them. */
const crumbLabels = (resolved: ResolvedSource | undefined, source: Source): string[] =>
	resolved && resolved.crumbs.length > 0
		? resolved.crumbs.map((crumb) => crumb.label)
		: source.schema
			? [source.schema]
			: [];

const CardHeader = ({
	icon,
	title,
	children,
}: {
	icon: IconName;
	title: string;
	children?: React.ReactNode;
}) => (
	<header className="flex min-h-8 items-center justify-between gap-2 border-b border-divider bg-surface-default px-2 py-1">
		<div className="flex items-center gap-1.5">
			<Icon name={icon} className="h-6 w-6 text-body" aria-hidden />
			<h3 className="text-sm font-semibold text-body">{title}</h3>
		</div>
		{children}
	</header>
);

/**
 * "Answer Details" column of the Chat design: the tables the answer was read
 * from and the generated query as a dark read-only panel with its execution
 * status. Sources lists the tables the query itself reads, then the document
 * passages the answer cites.
 */
export const AnswerDetails = ({
	message,
	questionNumber,
	onPrevious,
	onNext,
}: AnswerDetailsProps) => {
	const sql = message.sql ?? '';
	const label = sql.trim().toUpperCase().startsWith('PREDICT') ? 'PQL' : 'SQL';
	const router = useRouter();
	const [opening, setOpening] = useState<string | null>(null);
	const [expanded, setExpanded] = useState(false);
	const [sourcesExpanded, setSourcesExpanded] = useState(false);
	const sources = useMemo(() => sourcesOf(sql), [sql]);
	const resolved = useResolvedSources(sources);
	const citations = message.documentCitations ?? [];
	const [passage, setPassage] = useState<DocumentCitation | null>(null);
	const openSource = useCallback(
		async (source: Source) => {
			setOpening(source.name);
			try {
				router.push(await findTableHref(source));
			} catch {
				router.push('/data');
			} finally {
				setOpening(null);
			}
		},
		[router],
	);
	const sourceRows = (
		<ul>
			{sources.map((source, index) => (
				<li
					key={source.name}
					className="flex min-h-[61px] items-center border-b border-divider p-2.5 last:border-b-0"
				>
					<div className="flex min-w-0 flex-1 items-center gap-[9px]">
						<div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-obj-table/20 bg-obj-table/20">
							<Icon
								name={IconName.Table}
								className="h-6 w-6 text-objv-table"
								aria-hidden
							/>
						</div>
						<div className="flex min-w-0 flex-1 flex-col gap-[3px]">
							<p className="truncate text-sm font-semibold text-body">
								[{index + 1}] {source.name.split('.').pop()}
							</p>
							<p className="truncate text-xs text-secondary">
								{crumbLabels(resolved.get(source.name), source).join(' » ')}
							</p>
						</div>
						<Hint text="Open in Data">
							<button
								type="button"
								onClick={() => void openSource(source)}
								disabled={opening === source.name}
								aria-label={`Open ${source.name} in Data`}
								className="flex size-6 shrink-0 cursor-pointer items-center justify-center rounded text-body transition-colors hover:bg-action-light-hover hover:text-action-text focus-visible:bg-action-light-hover focus-visible:text-action-text focus-visible:outline-2 focus-visible:outline-action disabled:cursor-wait disabled:text-disabled"
							>
								<Icon name={IconName.GoToLink} className="size-6" aria-hidden />
							</button>
						</Hint>
					</div>
				</li>
			))}
			{citations.map((citation, index) => (
				<li
					key={`${citation.document_key}-${citation.ordinal}-${citation.content_hash}`}
					className="flex min-h-[61px] items-center border-b border-divider p-2.5 last:border-b-0"
				>
					<div className="flex min-w-0 flex-1 items-center gap-[9px]">
						<div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-divider">
							<Icon name={IconName.File} className="h-6 w-6 text-body" aria-hidden />
						</div>
						<p className="min-w-0 flex-1 text-sm font-semibold wrap-anywhere text-body">
							[{sources.length + index + 1}] {citation.label}
						</p>
						<Hint text="Open passage">
							<button
								type="button"
								onClick={() => {
									setSourcesExpanded(false);
									setPassage(citation);
								}}
								aria-label={`Open ${citation.label}`}
								className="flex size-6 shrink-0 cursor-pointer items-center justify-center rounded text-body transition-colors hover:bg-action-light-hover hover:text-action-text focus-visible:bg-action-light-hover focus-visible:text-action-text focus-visible:outline-2 focus-visible:outline-action"
							>
								<Icon name={IconName.GoToLink} className="size-6" aria-hidden />
							</button>
						</Hint>
					</div>
				</li>
			))}
		</ul>
	);

	return (
		<aside
			aria-label="Answer details"
			className="flex w-[342px] shrink-0 flex-col gap-5 overflow-y-auto bg-surface-system p-5"
		>
			<div className="-mx-5 -mt-5 flex h-[60px] shrink-0 items-center gap-1.5 border-b border-divider bg-surface-default px-5">
				<Icon name={IconName.Description} className="h-6 w-6 text-body" aria-hidden />
				<h2 className="text-base font-semibold text-heading">Answer Details</h2>
				{/* With a single question there is nothing to step between. */}
				{(onPrevious || onNext) && (
					<div className="ml-auto flex items-center gap-1.5">
						<span className="flex">
							<Tag label={`Question ${questionNumber}`} muted small />
						</span>
						<Button
							theme={ButtonTheme.Secondary}
							size={Size.SMALL}
							iconOnly
							type="button"
							onClick={onPrevious}
							disabled={!onPrevious}
							aria-label="Previous question"
						>
							<Icon name={IconName.ChevronLeft} className="h-6 w-6" aria-hidden />
						</Button>
						<Button
							theme={ButtonTheme.Secondary}
							size={Size.SMALL}
							iconOnly
							type="button"
							onClick={onNext}
							disabled={!onNext}
							aria-label="Next question"
						>
							<Icon name={IconName.ChevronRight} className="h-6 w-6" aria-hidden />
						</Button>
					</div>
				)}
			</div>

			{sources.length + citations.length > 0 && (
				<section className="shrink-0 overflow-hidden rounded-lg border border-divider bg-surface-default">
					<CardHeader icon={IconName.Description} title="Sources">
						<Button
							theme={ButtonTheme.Icon}
							size={Size.SMALL}
							iconOnly
							type="button"
							onClick={() => setSourcesExpanded(true)}
							aria-label="Expand Sources"
						>
							<Icon name={IconName.Expand} className="h-6 w-6" aria-hidden />
						</Button>
					</CardHeader>
					{sourceRows}
				</section>
			)}

			<section className="shrink-0 overflow-hidden rounded-lg border border-divider">
				<CardHeader icon={IconName.CodeBracket} title={`Generated ${label}`}>
					<div className="flex items-center gap-1">
						<CopyButton
							className="flex h-[26px]! w-[26px]! items-center justify-center rounded-lg! border! border-transparent! p-0! opacity-100!"
							text={sql}
						/>
						<Button
							theme={ButtonTheme.Icon}
							size={Size.SMALL}
							iconOnly
							type="button"
							onClick={() => setExpanded(true)}
							aria-label={`Expand Generated ${label}`}
						>
							<Icon name={IconName.Expand} className="h-6 w-6" aria-hidden />
						</Button>
					</div>
				</CardHeader>
				<div className="flex flex-col gap-2 bg-surface-default px-3.5 py-3">
					<div className="flex flex-col gap-2 rounded-lg bg-surface-code p-3">
						<p className="text-xs font-semibold whitespace-pre text-[#b8b8c1]">
							{label}
							{'  /  '}READ ONLY
						</p>
						<pre className="font-mono text-[11px] leading-[19px] whitespace-pre-wrap wrap-anywhere text-[#f0f0f3]">
							<code>
								<CodeText code={sql} />
							</code>
						</pre>
					</div>
				</div>
			</section>
			<DocumentPassageModal citation={passage} onClose={() => setPassage(null)} />
			<Modal
				open={sourcesExpanded}
				dismissible
				onClose={() => setSourcesExpanded(false)}
				className="w-full max-w-[640px] overflow-hidden rounded-lg! shadow-[0_6px_12px_var(--color-shadow-key),0_8px_24px_var(--color-shadow-ambient)]!"
			>
				<header className="flex items-center justify-between border-b border-[var(--color-menu-divider)] bg-surface-default px-4 py-3">
					<h2 className="flex min-w-0 items-center gap-2 text-sm font-semibold text-heading">
						<Icon
							name={IconName.Description}
							className="h-6 w-6 shrink-0 text-body"
							aria-hidden
						/>
						<span className="truncate">Sources</span>
					</h2>
					<Button
						theme={ButtonTheme.Icon}
						size={Size.SMALL}
						iconOnly
						type="button"
						onClick={() => setSourcesExpanded(false)}
						aria-label="Close Sources"
					>
						<Icon name={IconName.CloseX} className="h-6 w-6" aria-hidden />
					</Button>
				</header>
				<div className="max-h-[70dvh] overflow-y-auto bg-surface-default">{sourceRows}</div>
			</Modal>
			<Modal
				open={expanded}
				dismissible
				onClose={() => setExpanded(false)}
				className="w-full max-w-[1100px] overflow-hidden rounded-lg! shadow-[0_6px_12px_var(--color-shadow-key),0_8px_24px_var(--color-shadow-ambient)]!"
			>
				<header className="flex items-center justify-between border-b border-[var(--color-menu-divider)] bg-surface-default px-4 py-3">
					<h2 className="flex min-w-0 items-center gap-2 text-sm font-semibold text-heading">
						<Icon
							name={IconName.CodeBracket}
							className="h-6 w-6 shrink-0 text-body"
							aria-hidden
						/>
						<span className="truncate">Generated {label}</span>
					</h2>
					<div className="flex items-center gap-2">
						<CopyButton
							className="flex h-[26px]! w-[26px]! items-center justify-center rounded-lg! border! border-transparent! p-0! opacity-100!"
							text={sql}
						/>
						<Button
							theme={ButtonTheme.Icon}
							size={Size.SMALL}
							iconOnly
							type="button"
							onClick={() => setExpanded(false)}
							aria-label={`Close Generated ${label}`}
						>
							<Icon name={IconName.CloseX} className="h-6 w-6" aria-hidden />
						</Button>
					</div>
				</header>
				<div className="max-h-[70dvh] overflow-y-auto bg-surface-system p-4">
					<pre className="rounded-lg bg-surface-code p-3 font-mono text-sm leading-5 whitespace-pre-wrap wrap-anywhere text-[#f0f0f3]">
						<code>
							<CodeText code={sql} />
						</code>
					</pre>
				</div>
			</Modal>
		</aside>
	);
};
