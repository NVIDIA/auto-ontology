// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useCallback } from 'react';

import { termsApi } from '@/api/terms';
import { Icon, IconName } from '@/common/icons';
import { Button, CopyButton } from '@/common/Button';
import { EmptyState } from '@/common/EmptyState';
import { InfiniteScroll } from '@/common/InfiniteScroll';
import { Size, ButtonTheme } from '@/enums/button';
import { EmptyStateVariant } from '@/enums/emptyState';
import { useInfiniteList } from '@/hooks/useInfiniteList';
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

	const fetchPage = useCallback(
		async (skip: number, limit: number) => {
			if (termId == null) return { items: [], total: 0 };
			const response = await termsApi.getSqlAttributes(termId, { skip, limit });
			if (response.error) {
				return { error: response.message ?? 'Failed to load SQL attributes' };
			}
			return { items: response.data ?? [], total: response.total ?? 0 };
		},
		[termId],
	);

	const {
		items: attributes,
		total,
		isLoading: loading,
		isLoadingMore,
		error,
		hasMore,
		loadMore,
	} = useInfiniteList(fetchPage, {
		enabled: termId != null,
		itemKey: (attribute) => attribute.id,
	});

	return (
		<Modal
			open={term != null}
			onClose={onClose}
			className="w-full max-w-2xl overflow-hidden rounded-lg! shadow-[0_6px_12px_var(--color-shadow-key),0_8px_24px_var(--color-shadow-ambient)]!"
		>
			<header className="flex items-center justify-between border-b border-[var(--color-menu-divider)] bg-surface-default px-4 py-3">
				<div className="flex min-w-0 items-center gap-2">
					<Icon name={IconName.SystemQuery} className="h-6 w-6 shrink-0 text-body" />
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
			<InfiniteScroll
				className="max-h-[70dvh] bg-surface-system p-4"
				onLoadMore={loadMore}
				isLoading={isLoadingMore}
				hasMore={hasMore}
				// Only a failed *first* page is shown here — a failed later page
				// keeps the list below and gets its own retry control instead (see
				// `error` on `InfiniteScroll`).
				error={attributes.length > 0 ? error : null}
			>
				{loading ? (
					<div role="status" aria-label="Loading SQL attributes">
						<SkeletonSqlBlocks withHeading />
					</div>
				) : error != null && attributes.length === 0 ? (
					<p className="text-sm text-error-text">{error}</p>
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
								<pre className="mt-2 rounded-lg bg-surface-code p-3 text-xs whitespace-pre-wrap wrap-anywhere text-action-text">
									<code>{attr.expression || attr.sql || ''}</code>
								</pre>
							</li>
						))}
					</ul>
				)}
			</InfiniteScroll>
		</Modal>
	);
};
