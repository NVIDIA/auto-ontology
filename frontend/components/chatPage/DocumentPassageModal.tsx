// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useQuery } from '@tanstack/react-query';
import { documentsApi } from '@/api/documents';
import { Button } from '@/common/Button';
import { Icon, IconName } from '@/common/icons';
import { Modal } from '@/common/modal';
import { ButtonTheme, Size } from '@/enums/button';
import { passageBlocks } from '@/lib/passageBlocks';
import type { DocumentCitation } from '@/types/chat';
import type { PassageTableContent } from '@/types/documents';

const CHANGED =
	'This document was updated after the answer was written, and the cited text is no longer in it.';
const UNAVAILABLE = 'This document is no longer available.';
const DISABLED = 'Sources cannot be opened while Documents in Chat is off.';
const NOT_SHOWN = { changed: CHANGED, unavailable: UNAVAILABLE, disabled: DISABLED };
const FAILED = 'The passage could not be opened. Please try again.';

const PassageTable = ({ header, rows }: PassageTableContent) => (
	<div className="overflow-x-auto rounded-lg border border-divider">
		{/* The columns run in the direction of the table's own text. */}
		<table dir="auto" className="w-full border-collapse text-start text-sm">
			<thead className="bg-surface-system">
				<tr>
					{header.map((cell, index) => (
						<th
							key={index}
							scope="col"
							className="px-3 py-2 text-start font-semibold text-heading"
						>
							{cell}
						</th>
					))}
				</tr>
			</thead>
			<tbody>
				{rows.map((row, rowIndex) => (
					<tr key={rowIndex} className="border-t border-divider">
						{row.map((cell, index) => (
							<td key={index} className="px-3 py-2 align-top text-body">
								{cell}
							</td>
						))}
					</tr>
				))}
			</tbody>
		</table>
	</div>
);

const PassageBody = ({ citation }: { citation: DocumentCitation }) => {
	// Never served from an earlier open: the document may have changed since.
	const { data, isPending } = useQuery({
		queryKey: ['document-passage', citation],
		queryFn: () => documentsApi.passage(citation),
		staleTime: 0,
		gcTime: 0,
	});
	if (isPending) return <p className="text-sm text-secondary">Opening…</p>;
	const passage = data?.data;
	if (!passage) return <p className="text-sm text-body">{FAILED}</p>;
	if (passage.status === 'current') {
		return (
			<div className="flex flex-col gap-3">
				{passageBlocks(passage.text ?? '').map((block, index) =>
					block.type === 'table' ? (
						<PassageTable key={index} header={block.header} rows={block.rows} />
					) : (
						// Each paragraph runs in its own direction, for Hebrew and Arabic text.
						<p
							key={index}
							className="text-start text-sm whitespace-pre-wrap wrap-anywhere text-body [unicode-bidi:plaintext]"
						>
							{block.text}
						</p>
					),
				)}
			</div>
		);
	}
	return <p className="text-sm text-body">{NOT_SHOWN[passage.status]}</p>;
};

/** The text behind one of an answer's document citations, or why it cannot be shown. */
export const DocumentPassageModal = ({
	citation,
	onClose,
}: {
	citation: DocumentCitation | null;
	onClose: () => void;
}) => (
	<Modal
		open={citation !== null}
		dismissible
		onClose={onClose}
		ariaLabel={citation?.label ?? 'Document passage'}
		className="w-full max-w-[640px] overflow-hidden rounded-lg! shadow-[0_6px_12px_var(--color-shadow-key),0_8px_24px_var(--color-shadow-ambient)]!"
	>
		<header className="flex items-center justify-between gap-2 border-b border-[var(--color-menu-divider)] bg-surface-default px-4 py-3">
			<h2 className="flex min-w-0 items-center gap-2 text-sm font-semibold text-heading">
				<Icon name={IconName.File} className="h-6 w-6 shrink-0 text-body" aria-hidden />
				<span className="wrap-anywhere">{citation?.label}</span>
			</h2>
			<Button
				theme={ButtonTheme.Icon}
				size={Size.SMALL}
				iconOnly
				type="button"
				onClick={onClose}
				aria-label="Close passage"
			>
				<Icon name={IconName.CloseX} className="h-6 w-6" aria-hidden />
			</Button>
		</header>
		<div className="max-h-[70dvh] overflow-y-auto bg-surface-default p-4">
			{citation && <PassageBody citation={citation} />}
		</div>
	</Modal>
);
