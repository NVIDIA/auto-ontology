// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useRouter } from 'next/navigation';
import type { MouseEvent } from 'react';
import {
	PaginationArrowButton,
	PaginationItemRangeText,
	PaginationNavigationGroup,
	PaginationPageList,
	PaginationRoot,
} from '@nvidia/foundations-react-core';

import { EmptyState } from '@/common/EmptyState';
import { Text } from '@/common/Text';
import { EmptyStateVariant } from '@/enums/emptyState';
import type { TableProps } from '@/types/table';

/** The card around every table; also used by the settings pages for non-table cards. */
export const TABLE_CARD_CONTAINER_CLASSNAME =
	'overflow-hidden rounded-lg border border-divider bg-surface-default';

// "AO-IL Table Headers": 32px tall, 20px side padding, Semi 14 in Text/Heading, on Grey 200 - Divider,
// with a 1px "Drop Shadow - Right" in Grey 200 - Divider that separates one header cell from the next.
// It is drawn inset: the next cell's fill would paint over a shadow cast outside the cell. The last
// cell has none, as the card's own border is its edge.
const HEADER_CELL =
	'sticky top-0 z-10 h-8 bg-surface-header px-5 dark:bg-divider py-1 text-left align-middle font-semibold whitespace-nowrap text-heading shadow-[inset_-1px_0_0_var(--color-divider)] last:shadow-none';

// "AO-IL Table Cells": 36px tall, 20px side padding, a 1px divider underneath.
const BODY_CELL = 'h-9 px-5 py-0 align-middle [&>*]:align-middle [&>svg]:block';

const ROW = 'border-b border-divider text-body last:border-b-0';

// "Hover" state of a clickable row: Action light hover fill, and every cell's text in the action
// colour (a cell's own text colour is overridden so no cell stays behind).
const CLICKABLE_ROW =
	'cursor-pointer hover:bg-action-light-hover hover:text-action-text hover:[&>td]:text-action-text';

const cx = (...classes: (string | false | undefined)[]) => classes.filter(Boolean).join(' ');

const defaultRangeText = ({
	firstItemIndex,
	lastItemIndex,
	totalItems,
}: {
	firstItemIndex: number;
	lastItemIndex: number;
	totalItems: number;
}) => `${firstItemIndex}-${lastItemIndex} out of ${totalItems}`;

/** The pager under a table (or, in a pop-up, in the footer): the Kaizen pager with the range text. */
export const TablePager = ({
	pagination,
	className,
}: {
	pagination: NonNullable<TableProps<unknown>['pagination']>;
	className?: string;
}) => (
	<PaginationRoot
		totalItems={pagination.totalItems}
		pageSize={pagination.pageSize}
		page={pagination.page}
		onPageChange={pagination.onPageChange}
		className={className}
	>
		<PaginationNavigationGroup withTabs>
			<PaginationArrowButton direction="previous" />
			<PaginationPageList />
			<PaginationArrowButton direction="next" />
		</PaginationNavigationGroup>
		<PaginationItemRangeText
			rangeTextFormatFn={pagination.rangeTextFormatFn ?? defaultRangeText}
		/>
	</PaginationRoot>
);

/** The one table of the app: same header, row height, hover and alignment everywhere. */
export const Table = <T,>({
	columns,
	rows,
	rowKey,
	pagination,
	layout = 'fixed',
	scrollClassName,
	className,
	embedded = false,
	onRowClick,
	rowHref,
	rowClickIsPointerShortcut = false,
	emptyMessage,
	emptyIcon,
}: TableProps<T>) => {
	const router = useRouter();
	// A row answers the keyboard only when it is the sole way into its target.
	const rowIsButton = onRowClick != null && !rowClickIsPointerShortcut;

	if (rows.length === 0) {
		return (
			// Inside a card of its own (`embedded`) the empty state takes no frame: a second
			// border would sit inside the card's.
			<div
				className={cx(
					embedded ? 'overflow-hidden' : TABLE_CARD_CONTAINER_CLASSNAME,
					className,
				)}
			>
				<EmptyState
					variant={EmptyStateVariant.Inline}
					icon={emptyIcon}
					title={emptyMessage ?? '—'}
				/>
			</div>
		);
	}

	const openHref = (event: MouseEvent<HTMLTableRowElement>, href: string) => {
		if (event.defaultPrevented || event.button !== 0) return;
		// A link, button or field inside the row acts on its own.
		if (
			event.target instanceof Element &&
			event.target.closest('a,button,select,input,textarea')
		) {
			return;
		}
		if (event.metaKey || event.ctrlKey) {
			window.open(href, '_blank');
			return;
		}
		router.push(href);
	};

	return (
		<div
			className={cx(embedded ? 'overflow-hidden' : TABLE_CARD_CONTAINER_CLASSNAME, className)}
		>
			<div className={cx('overflow-x-auto', scrollClassName)}>
				<table
					className={cx(
						'w-full border-collapse text-sm',
						layout === 'fixed' && 'table-fixed',
					)}
				>
					<thead>
						<tr>
							{columns.map((column) => (
								<th
									key={column.key}
									className={cx(
										HEADER_CELL,
										column.width,
										column.headerClassName,
									)}
								>
									{column.header}
								</th>
							))}
						</tr>
					</thead>
					<tbody>
						{rows.map((row, index) => {
							const href = rowHref?.(row);
							return (
								<tr
									key={rowKey(row, index)}
									className={cx(
										ROW,
										(onRowClick != null || href != null) && CLICKABLE_ROW,
									)}
									onClick={
										href != null
											? (e) => openHref(e, href)
											: onRowClick
												? (e) => {
														// A modified click asks for another tab or
														// window, which a scripted navigation cannot
														// give, so it is left to a link in the row.
														if (e.metaKey || e.ctrlKey || e.shiftKey)
															return;
														onRowClick(row, index);
													}
												: undefined
									}
									onKeyDown={
										rowIsButton
											? (e) => {
													// Only the row's own keystrokes: Enter and Space
													// belong to whatever is focused inside it.
													if (e.target !== e.currentTarget) return;
													if (e.key === 'Enter' || e.key === ' ') {
														e.preventDefault();
														onRowClick(row, index);
													}
												}
											: undefined
									}
									role={rowIsButton ? 'button' : undefined}
									tabIndex={rowIsButton ? 0 : undefined}
								>
									{columns.map((column) => (
										<td
											key={column.key}
											className={cx(
												BODY_CELL,
												column.nowrap && 'whitespace-nowrap',
												column.truncate &&
													(column.maxWidthClass ?? 'max-w-0'),
												column.className,
											)}
										>
											{column.truncate ? (
												<Text text={column.title?.(row)} focusable>
													{column.cell(row)}
												</Text>
											) : (
												column.cell(row)
											)}
										</td>
									))}
								</tr>
							);
						})}
					</tbody>
				</table>
			</div>
			{pagination && (
				<TablePager pagination={pagination} className="border-t border-divider px-4 py-3" />
			)}
		</div>
	);
};
