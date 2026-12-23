// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import {
	useCallback,
	useEffect,
	useRef,
	useState,
	type KeyboardEvent,
	type PointerEvent,
} from 'react';
import type { SidePanelLayoutProps } from '@/types/sidePanelLayout';
import { Icon, IconName } from '@/common/icons';

// The design system's side panel colors: page background and the divider the
// panel draws against the page and under its header.
const PANEL_BG = 'bg-white dark:bg-[#202026]';
const DIVIDER_BORDER = 'border-[#e9eaea] dark:border-[#3a3a43]';

// The drag bar's two states. Hovered — and held while dragging, so it does not
// flicker when the pointer outruns the bar — it takes the system background and
// its grips darken to the secondary text color.
const DRAG_BAR_BG =
	'bg-white hover:bg-[#f5f7f9] data-dragging:bg-[#f5f7f9] dark:bg-[#202026] dark:hover:bg-[#121214] dark:data-dragging:bg-[#121214]';
const GRIP =
	'bg-[#d3d4d6] group-hover:bg-[#5a5e64] group-data-dragging:bg-[#5a5e64] dark:bg-[#3f3f46] dark:group-hover:bg-[#b8b8c1] dark:group-data-dragging:bg-[#b8b8c1]';

const RESIZE_STEP = 16;

// The design system's Collapse Left / Right. Both draw in the current text
// color, and the hover state turns the icon green on the light-green fill.
const TOGGLE_CLASS =
	'flex size-6 shrink-0 cursor-pointer items-center justify-center rounded text-[#2b3036] transition-colors hover:bg-action-light-hover hover:text-action-text focus-visible:bg-action-light-hover focus-visible:text-action-text focus-visible:outline-2 focus-visible:outline-action dark:text-[#f0f0f3]';

const CollapseButton = ({ onClick, ariaLabel }: { onClick: () => void; ariaLabel: string }) => (
	<button
		type="button"
		onClick={onClick}
		aria-label={ariaLabel}
		data-side-panel-toggle
		className={TOGGLE_CLASS}
	>
		<Icon name={IconName.CollapseLeft} className="size-6" aria-hidden />
	</button>
);

const ExpandButton = ({ onClick, ariaLabel }: { onClick: () => void; ariaLabel: string }) => (
	<button
		type="button"
		onClick={onClick}
		aria-label={ariaLabel}
		data-side-panel-toggle
		className={TOGGLE_CLASS}
	>
		<Icon name={IconName.CollapseRight} className="size-6" aria-hidden />
	</button>
);

/** The design system's drag bar: a 12px strip with two grip lines at its middle. */
const DragBar = ({
	width,
	minWidth,
	maxWidth,
	onResize,
	getStartWidth,
}: {
	width: number | null;
	minWidth: number;
	maxWidth: number;
	onResize: (width: number) => void;
	getStartWidth: () => number;
}) => {
	const drag = useRef<{ pointerId: number; startX: number; startWidth: number } | null>(null);
	const [dragging, setDragging] = useState(false);
	const clamp = (w: number) => Math.min(maxWidth, Math.max(minWidth, w));

	const onPointerDown = (e: PointerEvent<HTMLDivElement>) => {
		e.preventDefault();
		// A second finger must not take over a drag that is under way.
		if (drag.current != null) return;
		e.currentTarget.setPointerCapture(e.pointerId);
		drag.current = { pointerId: e.pointerId, startX: e.clientX, startWidth: getStartWidth() };
		setDragging(true);
	};
	const onPointerMove = (e: PointerEvent<HTMLDivElement>) => {
		if (drag.current == null || drag.current.pointerId !== e.pointerId) return;
		onResize(clamp(drag.current.startWidth + e.clientX - drag.current.startX));
	};
	const onPointerUp = (e: PointerEvent<HTMLDivElement>) => {
		if (drag.current != null && drag.current.pointerId !== e.pointerId) return;
		drag.current = null;
		setDragging(false);
		if (e.currentTarget.hasPointerCapture(e.pointerId)) {
			e.currentTarget.releasePointerCapture(e.pointerId);
		}
	};
	const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
		if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
		e.preventDefault();
		const delta = e.key === 'ArrowLeft' ? -RESIZE_STEP : RESIZE_STEP;
		onResize(clamp(getStartWidth() + delta));
	};

	return (
		<div
			role="separator"
			aria-orientation="vertical"
			aria-label="Resize panel"
			aria-valuemin={minWidth}
			aria-valuemax={maxWidth}
			aria-valuenow={width ?? undefined}
			tabIndex={0}
			data-dragging={dragging || undefined}
			onPointerDown={onPointerDown}
			onPointerMove={onPointerMove}
			onPointerUp={onPointerUp}
			onPointerCancel={onPointerUp}
			onKeyDown={onKeyDown}
			className={`group relative h-full w-3 shrink-0 cursor-col-resize touch-none border-l focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-action ${DIVIDER_BORDER} ${DRAG_BAR_BG}`}
		>
			<span
				aria-hidden
				className={`absolute top-1/2 left-1 h-[19px] w-px -translate-y-1/2 rounded-[2px] ${GRIP}`}
			/>
			<span
				aria-hidden
				className={`absolute top-1/2 left-[7px] h-[19px] w-px -translate-y-1/2 rounded-[2px] ${GRIP}`}
			/>
		</div>
	);
};

export const SidePanelLayout = ({
	panel,
	collapsedPanel,
	children,
	panelAriaLabel,
	expandAriaLabel = 'Expand panel',
	collapseAriaLabel = 'Collapse panel',
	className = '',
	defaultCollapsed = false,
	expandedWidthClass = 'w-[296px]',
	collapsedWidthClass = 'w-8',
	resizable = false,
	minWidth = 200,
	maxWidth = 480,
}: SidePanelLayoutProps) => {
	const [collapsed, setCollapsed] = useState(defaultCollapsed);
	// Activating a toggle unmounts it for the opposite one, so focus follows it.
	const focusToggleRef = useRef(false);
	const toggleCollapsed = useCallback(() => {
		focusToggleRef.current = true;
		setCollapsed((c) => !c);
	}, []);
	// Null until the user drags, so the panel keeps its class width until then.
	const [width, setWidth] = useState<number | null>(null);
	const asideRef = useRef<HTMLElement>(null);
	// The panel's rendered width, for the separator before anything has been dragged.
	const [measuredWidth, setMeasuredWidth] = useState<number | null>(null);
	useEffect(() => {
		const aside = asideRef.current;
		if (aside == null || !resizable || collapsed) return undefined;
		const observer = new ResizeObserver(() => setMeasuredWidth(aside.offsetWidth));
		observer.observe(aside);
		return () => observer.disconnect();
	}, [resizable, collapsed]);
	useEffect(() => {
		if (!focusToggleRef.current) return;
		focusToggleRef.current = false;
		asideRef.current?.querySelector<HTMLButtonElement>('[data-side-panel-toggle]')?.focus();
	}, [collapsed]);
	const getStartWidth = useCallback(() => asideRef.current?.offsetWidth ?? minWidth, [minWidth]);

	const expandedWidth = width == null ? expandedWidthClass : '';

	return (
		// The page behind the panel takes the design's System background.
		<div className={`flex h-full w-full bg-white dark:bg-[#0b0b0d] ${className}`}>
			<aside
				ref={asideRef}
				// The dragged width is a runtime value, so it cannot be a class.
				style={!collapsed && width != null ? { width } : undefined}
				className={`flex h-full shrink-0 border-r ${DIVIDER_BORDER} ${PANEL_BG} ${collapsed ? collapsedWidthClass : expandedWidth}`}
			>
				{collapsed ? (
					<div className="flex h-full w-8 min-w-8 flex-col items-center py-1">
						<ExpandButton onClick={toggleCollapsed} ariaLabel={expandAriaLabel} />
						{collapsedPanel}
					</div>
				) : (
					<>
						<div className="flex h-full min-h-0 min-w-0 flex-1 flex-col overflow-hidden">
							<div
								className={`flex h-8 shrink-0 items-center justify-end border-b pr-3 pl-4 ${DIVIDER_BORDER}`}
							>
								<CollapseButton
									onClick={toggleCollapsed}
									ariaLabel={collapseAriaLabel}
								/>
							</div>
							<div
								className="flex min-h-0 flex-1 flex-col overflow-hidden"
								aria-label={panelAriaLabel}
							>
								{panel}
							</div>
						</div>
						{resizable ? (
							<DragBar
								width={width ?? measuredWidth}
								minWidth={minWidth}
								maxWidth={maxWidth}
								onResize={setWidth}
								getStartWidth={getStartWidth}
							/>
						) : null}
					</>
				)}
			</aside>
			<div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden">{children}</div>
		</div>
	);
};
