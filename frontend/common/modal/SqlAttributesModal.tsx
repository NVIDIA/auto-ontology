// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { HighlightedSql } from '@/common/HighlightedSql';
import { useEffect, useState } from 'react';

import { termsApi } from '@/api/terms';
import { Icon, IconName } from '@/common/icons';
import { Button, CopyButton } from '@/common/Button';
import { EmptyState } from '@/common/EmptyState';
import { TablePager } from '@/common/Table';
import { usePagination } from '@/hooks/usePagination';
import type { SqlAttribute } from '@/types/terms';
import { Size, ButtonTheme } from '@/enums/button';
import { EmptyStateVariant } from '@/enums/emptyState';
import { SkeletonSqlBlocks } from '@/common/Skeleton';
import { Text } from '@/common/Text';
import { TextVariant } from '@/enums/text';
import { Modal } from './Modal';

/** Minimal Term reference — decoupled from any specific page's node/row shape. */
export type SqlAttributesModalTerm = {
	id: string;
	name: string;
};

type SqlAttributesModalProps = {
	term: SqlAttributesModalTerm | null;
	onClose: () => void;
};

// The caller constrains the width; `Text` clips to one line and
// reveals the full text in a popover on hover.
const TruncatedDescription = ({ text }: { text: string | null }) => {
	const value = text?.trim() ?? '';

	if (value === '') {
		return <span className="italic text-secondary">No Description</span>;
	}

	return <Text text={value} />;
};

/** Generic modal listing a Term's SQL Attributes. Reusable from any page that has a term id. */
export const SqlAttributesModal = ({ term, onClose }: SqlAttributesModalProps) => {
	const termId = term?.id ?? null;
	const [attributes, setAttributes] = useState<SqlAttribute[]>([]);
	// The total belongs to the term it was read for; another term never inherits it.
	const [totalFor, setTotalFor] = useState<{ termId: string | null; total: number }>({
		termId: null,
		total: 0,
	});
	const total = totalFor.termId === termId ? totalFor.total : 0;
	const [loading, setLoading] = useState(false);
	const [error, setError] = useState<string | null>(null);
	// Bumped by Retry to read the failed page again.
	const [retryCount, setRetryCount] = useState(0);
	// One SQL attribute per page.
	const { skip, pageSize, pagination } = usePagination({
		totalItems: total,
		pageSize: 1,
		resetKey: termId,
	});

	useEffect(() => {
		if (termId == null) return undefined;
		let cancelled = false;

		const load = async () => {
			setLoading(true);
			setError(null);
			const response = await termsApi.getSqlAttributes(termId, { skip, limit: pageSize });
			if (cancelled) return;
			if (response.error) {
				setError(response.message ?? 'Failed to load SQL attributes');
			} else {
				setAttributes(response.data ?? []);
				setTotalFor({ termId, total: response.total ?? 0 });
			}
			setLoading(false);
		};

		void load();
		return () => {
			cancelled = true;
		};
	}, [termId, skip, pageSize, retryCount]);

	return (
		<Modal
			docked
			open={term != null}
			onClose={onClose}
			className="w-full max-w-2xl overflow-hidden rounded-lg! shadow-[0_6px_12px_var(--color-shadow-key),0_8px_24px_var(--color-shadow-ambient)]!"
		>
			<header className="flex items-center justify-between border-b border-[var(--color-menu-divider)] bg-surface-default px-4 py-3">
				<div className="flex min-w-0 items-center gap-2">
					<Icon name={IconName.CodeBracket} className="h-6 w-6 shrink-0 text-body" />
					<h2 className="truncate text-sm font-semibold text-heading">
						SQL Attributes - {term?.name} ({total})
					</h2>
				</div>
				<Button
					theme={ButtonTheme.Icon}
					size={Size.SMALL}
					iconOnly
					type="button"
					onClick={onClose}
					aria-label="Close SQL attributes"
				>
					<Icon name={IconName.CloseX} className="h-6 w-6" aria-hidden />
				</Button>
			</header>
			<div className="max-h-[45dvh] overflow-y-auto bg-surface-system p-4">
				{loading ? (
					<div role="status" aria-label="Loading SQL attributes">
						<SkeletonSqlBlocks withHeading />
					</div>
				) : error != null ? (
					<div className="flex items-center gap-3">
						<p className="text-sm text-error-text">{error}</p>
						<Button
							theme={ButtonTheme.Secondary}
							size={Size.SMALL}
							type="button"
							onClick={() => setRetryCount((count) => count + 1)}
						>
							Retry
						</Button>
					</div>
				) : attributes.length === 0 ? (
					<EmptyState variant={EmptyStateVariant.Inline} title="No SQL Attributes" />
				) : (
					<ul className="space-y-4">
						{attributes.map((attr) => (
							<li
								key={attr.id}
								className="rounded-lg border border-divider bg-surface-default p-3"
							>
								<div className="flex items-center justify-between gap-2">
									<Text
										as="h3"
										text={attr.name}
										variant={TextVariant.Heading}
										fill
									/>
									<CopyButton
										className="rounded! border-0! p-0! opacity-100!"
										text={attr.expression || attr.sql || ''}
									/>
								</div>
								<div className="mt-1 max-w-md text-xs text-secondary">
									<TruncatedDescription text={attr.description} />
								</div>
								<pre className="mt-2 rounded-lg bg-surface-code p-3 text-sm whitespace-pre-wrap wrap-anywhere text-action-text">
									<code>
										<HighlightedSql code={attr.expression || attr.sql || ''} />
									</code>
								</pre>
							</li>
						))}
					</ul>
				)}
			</div>
			{!loading && (error == null ? attributes.length > 0 : total > 0) && (
				<footer className="border-t border-[var(--color-menu-divider)] bg-surface-default px-4 py-3">
					<TablePager pagination={pagination} />
				</footer>
			)}
		</Modal>
	);
};
