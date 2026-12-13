// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useState, type ReactNode } from 'react';

import { Button, CopyButton } from '@/common/Button';
import { Modal } from '@/common/modal';
import { ButtonTheme, Size } from '@/enums/button';
import { Icon, IconName } from '@/common/icons';
import { tokenizeSql, type SqlTokenType } from '@/lib/sql';

const TOKEN_CLASS: Record<SqlTokenType, string> = {
	// The error red lightened for the always-dark code block, where it is too dim as is.
	keyword: 'text-[color-mix(in_srgb,var(--color-error)_65%,white)]',
	word: 'text-on-main',
	string: 'text-action-text',
	number: 'text-link-hover',
	operator: 'text-link-hover',
	punctuation: 'text-disabled',
	comment: 'text-disabled italic',
	space: '',
};

// `font-mono` is spelled out: a `pre` defaults to monospace but a textarea inherits the page's
// sans-serif, and the editor's two layers only line up (caret, selection) when the fonts match.
const CODE_TEXT = 'p-3 font-mono text-xs whitespace-pre-wrap wrap-anywhere';

/** The code with its keywords, operators, strings and numbers coloured. */
const Highlighted = ({ code }: { code: string }) => (
	<>
		{tokenizeSql(code).map((token, index) => (
			<span key={index} className={TOKEN_CLASS[token.type]}>
				{token.text}
			</span>
		))}
	</>
);

/** The "SQL Code" card: an icon, a title and expand and copy buttons over a dark code block. */
const Card = ({
	title,
	copyText,
	className,
	expandable = true,
	children,
}: {
	title: string;
	copyText: string;
	className?: string;
	/** Offers the pop-up with the full code. Off where the code is being edited. */
	expandable?: boolean;
	children: ReactNode;
}) => {
	const [expanded, setExpanded] = useState(false);
	return (
		<section
			className={`overflow-hidden rounded-lg border border-divider bg-surface-default ${className ?? ''}`}
		>
			<div className="flex h-10 items-center justify-between gap-2 px-3">
				<h3 className="flex items-center gap-1 text-sm font-semibold text-heading">
					<Icon
						name={IconName.CodeBracket}
						className="h-6 w-6 shrink-0 text-body"
						aria-hidden
					/>
					{title}
				</h3>
				<div className="flex items-center gap-2">
					<CopyButton className="rounded! border-0! p-0! opacity-100!" text={copyText} />
					{expandable && (
						<Button
							theme={ButtonTheme.Icon}
							size={Size.SMALL}
							iconOnly
							type="button"
							onClick={() => setExpanded(true)}
							aria-label={`Expand ${title}`}
						>
							<Icon name={IconName.Expand} className="h-6 w-6" aria-hidden />
						</Button>
					)}
				</div>
			</div>
			<div className="px-3 pb-3">{children}</div>
			<Modal
				open={expandable && expanded}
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
						<span className="truncate">{title}</span>
					</h2>
					<div className="flex items-center gap-2">
						<CopyButton
							className="rounded! border-0! p-0! opacity-100!"
							text={copyText}
						/>
						<Button
							theme={ButtonTheme.Icon}
							size={Size.SMALL}
							iconOnly
							type="button"
							onClick={() => setExpanded(false)}
							aria-label={`Close ${title}`}
						>
							<Icon name={IconName.CloseX} className="h-6 w-6" aria-hidden />
						</Button>
					</div>
				</header>
				<div className="max-h-[70dvh] overflow-y-auto bg-surface-system p-4">
					<pre className={`rounded-lg bg-surface-code ${CODE_TEXT}`}>
						<code>
							<Highlighted code={copyText} />
						</code>
					</pre>
				</div>
			</Modal>
		</section>
	);
};

export const SqlCodeCard = ({
	code,
	title = 'SQL Code',
	className,
}: {
	code: string;
	title?: string;
	className?: string;
}) => (
	<Card title={title} copyText={code} className={className}>
		{/* The padding sits on the wrapper, not the scroller: padded, the scroller's own height would show part of a fifth row. Four rows exactly (16px each), the rest scrolls inside, and the bar is always drawn (the `-scroll` overflow and the WebKit pseudo-elements keep macOS from hiding it). */}
		<div className="rounded-lg bg-surface-code py-3">
			<pre className="max-h-16 overflow-y-scroll px-3 font-mono text-xs whitespace-pre-wrap wrap-anywhere [scrollbar-color:var(--color-disabled)_transparent] [scrollbar-width:thin] [&::-webkit-scrollbar]:w-2 [&::-webkit-scrollbar-thumb]:rounded-full [&::-webkit-scrollbar-thumb]:bg-disabled [&::-webkit-scrollbar-track]:bg-transparent">
				<code>
					<Highlighted code={code} />
				</code>
			</pre>
		</div>
	</Card>
);

/**
 * The same card, editable. The highlighted copy and the textarea share one grid cell, so
 * the cell grows with the code and the two always wrap at the same place; the textarea's
 * own text is transparent and only its caret shows.
 */
export const SqlCodeEditor = ({
	value,
	onChange,
	title = 'SQL Code',
	label = title,
	placeholder = 'SELECT ...',
	className,
}: {
	value: string;
	onChange: (value: string) => void;
	title?: string;
	label?: string;
	placeholder?: string;
	className?: string;
}) => (
	<Card title={title} copyText={value} className={className} expandable={false}>
		<div className="grid max-h-[50vh] min-h-48 overflow-y-auto rounded-lg bg-surface-code transition-colors focus-within:ring-2 focus-within:ring-action/30">
			<pre aria-hidden className={`pointer-events-none col-start-1 row-start-1 ${CODE_TEXT}`}>
				<code>
					<Highlighted code={value} />
				</code>
				{/* A trailing newline would collapse, so the last line keeps its height. */}
				{'\n'}
			</pre>
			<textarea
				value={value}
				onChange={(e) => onChange(e.target.value)}
				placeholder={placeholder}
				spellCheck={false}
				aria-label={label}
				className={`col-start-1 row-start-1 resize-none overflow-hidden bg-transparent text-transparent caret-white outline-none placeholder:text-disabled ${CODE_TEXT}`}
			/>
		</div>
	</Card>
);
