// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import {
	PaginationArrowButton,
	PaginationItemRangeText,
	PaginationNavigationGroup,
	PaginationPageList,
	PaginationRoot,
} from '@nvidia/foundations-react-core';

import { TABLE_HEADER_CELL, TABLE_ROW } from '@/components/dataPage/CatalogListParts';
import { EmptyState } from '@/common/EmptyState';
import { Text } from '@/common/Text';
import { EmptyStateVariant } from '@/enums/emptyState';
import type { TableColumn, TableProps } from '@/types/table';

const DEFAULT_CONTAINER =
	'overflow-hidden rounded-2xl border border-zinc-200 bg-surface-default shadow-sm dark:border-zinc-800 dark:bg-zinc-900';

/** The settings pages' card: same corners and border as the Data page cards, no shadow. */
export const TABLE_CARD_CONTAINER_CLASSNAME =
	'overflow-hidden rounded-lg border border-[#e9eaea] bg-white dark:border-[#2e2e33] dark:bg-[#18181b]';

export const TABLE_THEAD_CLASSNAME =
	'border-b border-zinc-200 bg-zinc-100 text-left text-xs font-semibold text-body dark:border-zinc-800 dark:bg-zinc-800 dark:text-secondary';

const DEFAULT_TBODY = '';

// The Data and Glossary tables' row and header, so every table in the app is the same one.
const DEFAULT_ROW = TABLE_ROW;

const cx = (...classes: (string | false | undefined)[]) => classes.filter(Boolean).join(' ');

// Rows without a click handler shouldn't get a hover affordance, even when
// `rowClassName` (or the default) bakes in `hover:`/`dark:hover:` utilities.
const stripHoverClasses = (classes: string): string =>
	classes
		.split(/\s+/)
		.filter((token) => token !== '' && !token.includes('hover:'))
		.join(' ');

// Every table has the design's row heights — 32px headers over 36px rows — so a
// caller's vertical padding and height are dropped and a cell's content is
// centred in the row, whatever it holds.
const withoutVertical = (classes: string): string =>
	classes
		.split(/\s+/)
		.filter((token) => token !== '' && !/^(py|pt|pb|h)-/.test(token))
		.join(' ');

const bodyCellClasses = <T,>(column: TableColumn<T>, cellClassName: string): string =>
	cx(
		withoutVertical(cellClassName),
		'h-9 py-1.5 align-middle',
		column.nowrap && 'whitespace-nowrap',
		column.truncate && (column.maxWidthClass ?? 'max-w-0'),
		column.className,
	);

const defaultRangeText = ({
	firstItemIndex,
	lastItemIndex,
	totalItems,
}: {
	firstItemIndex: number;
	lastItemIndex: number;
	totalItems: number;
}) => `${firstItemIndex}-${lastItemIndex} out of ${totalItems}`;

export const Table = <T,>({
	columns,
	rows,
	rowKey,
	pagination,
	layout = 'fixed',
	textClassName = 'text-sm',
	cellClassName = 'px-5 py-1.5',
	headerCellClassName,
	minWidthClass,
	containerClassName,
	theadClassName,
	bodyClassName,
	rowClassName,
	scrollClassName,
	className,
	onRowClick,
	rowClickIsPointerShortcut = false,
	emptyMessage,
	emptyIcon,
}: TableProps<T>) => {
	const baseRowClassName = rowClassName ?? DEFAULT_ROW;
	const interactiveRowClassName = onRowClick
		? cx(baseRowClassName, 'cursor-pointer')
		: stripHoverClasses(baseRowClassName);
	// A row answers the keyboard only when it is the sole way into its target.
	const rowIsButton = onRowClick != null && !rowClickIsPointerShortcut;

	if (rows.length === 0) {
		return (
			<div className={cx(containerClassName ?? DEFAULT_CONTAINER, className)}>
				<EmptyState
					variant={EmptyStateVariant.Inline}
					icon={emptyIcon}
					title={emptyMessage ?? '—'}
				/>
			</div>
		);
	}

	const tableElement = (
		<table
			className={cx(
				'w-full border-collapse',
				layout === 'fixed' && 'table-fixed',
				minWidthClass,
				textClassName,
			)}
		>
			<thead>
				<tr className={theadClassName}>
					{columns.map((column) => (
						<th
							key={column.key}
							className={cx(
								theadClassName == null
									? TABLE_HEADER_CELL
									: cx(
											withoutVertical(headerCellClassName ?? cellClassName),
											'h-8 py-1 align-middle',
										),
								column.width,
								column.headerClassName,
							)}
						>
							{column.header}
						</th>
					))}
				</tr>
			</thead>
			<tbody className={bodyClassName ?? DEFAULT_TBODY}>
				{rows.map((row, index) => (
					<tr
						key={rowKey(row, index)}
						className={interactiveRowClassName}
						onClick={
							onRowClick
								? (e) => {
										// A modified click asks for another tab or
										// window, which a scripted navigation cannot
										// give — so it is left to a link in the row
										// rather than answered in this one.
										if (e.metaKey || e.ctrlKey || e.shiftKey) return;
										onRowClick(row, index);
									}
								: undefined
						}
						onKeyDown={
							rowIsButton
								? (e) => {
										// Only the row's own keystrokes. Enter and Space
										// belong to whatever is focused, so a nested
										// control — an action menu, a link in a cell —
										// would otherwise have its activation swallowed
										// by `preventDefault` and navigate the row
										// instead.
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
							<td key={column.key} className={bodyCellClasses(column, cellClassName)}>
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
				))}
			</tbody>
		</table>
	);

	return (
		<div className={cx(containerClassName ?? DEFAULT_CONTAINER, className)}>
			{scrollClassName ? <div className={scrollClassName}>{tableElement}</div> : tableElement}
			{pagination && (
				<PaginationRoot
					totalItems={pagination.totalItems}
					pageSize={pagination.pageSize}
					page={pagination.page}
					onPageChange={pagination.onPageChange}
					className="border-t border-zinc-200 px-4 py-3 dark:border-zinc-800"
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
			)}
		</div>
	);
};
