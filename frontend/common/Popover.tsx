// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { PopoverAlign } from '@/enums/popover';

const DEFAULT_SURFACE = 'rounded-lg border border-divider bg-[var(--color-menu-surface)] shadow-lg';

/**
 * Open popovers, oldest first. Escape closes only the last one, so a popover
 * opened from another's panel is dismissed before the one it belongs to.
 */
const openPopovers: symbol[] = [];

/** Distance between the trigger and the panel, in pixels. */
const GAP = 4;
// The least space a panel keeps from the window's left and right edges.
const EDGE_MARGIN = 8;
// The least height worth scrolling a panel in when it is squeezed beside its anchor.
const MIN_SCROLL_HEIGHT = 120;

type PanelPosition = {
	top?: number;
	bottom?: number;
	left?: number;
	right?: number;
	width?: number;
	maxHeight?: number;
	overflowY?: 'auto';
};

type PopoverProps = {
	trigger: (props: { open: boolean; toggle: (e: React.MouseEvent) => void }) => ReactNode;
	/** Panel content. `close` is for a choice that ends the interaction. */
	children: (props: { close: () => void }) => ReactNode;
	align?: PopoverAlign;
	/** The panel's own width and padding — its surface and position are set here. */
	panelClassName?: string;
	/** The panel's border, fill and shadow, for a panel that is not the default card. */
	surfaceClassName?: string;
	className?: string;
	/**
	 * Treats the panel as an ARIA menu: focus moves to the checked item (or the
	 * first) when it opens, the arrow keys, Home and End move between the items
	 * (`role` starting with `menuitem`), and focus returns to the trigger when it
	 * closes from the keyboard or by choosing an item. Off for a panel with
	 * controls of its own, such as a search field.
	 */
	menu?: boolean;
	/**
	 * Puts focus back on the control that opened the panel when it is dismissed from the
	 * keyboard, without the arrow-key navigation of `menu`. Defaults to `menu`.
	 */
	restoreFocus?: boolean;
	/** Keeps the panel closed, and closes it if it is open. */
	disabled?: boolean;
	/**
	 * Where the panel opens relative to its trigger. Defaults to below it; `auto`
	 * opens below unless the panel does not fit there and there is more room above.
	 */
	placement?: 'below' | 'above' | 'auto' | 'side';
	/**
	 * For `side`: the element the panel opens beside, found from the trigger. The panel
	 * sits at its right edge when it is in the left half of the window, and at its left
	 * edge otherwise, so it never covers it. Defaults to the trigger itself.
	 */
	sideAnchor?: (trigger: HTMLElement) => HTMLElement | null;
	/**
	 * Whether a press on *target* is on something that manages the panel itself —
	 * a second surface that opens it on click — and so should not count as a press
	 * outside, which would close the panel just before that click opened it again.
	 */
	ignorePress?: (target: Node) => boolean;
	/**
	 * Told whether the panel is showing, for a caller that has to react to it —
	 * dimming what the panel covers, say. Reported for every way the panel
	 * closes: the trigger, an outside click, Escape, anything that moves the
	 * trigger, and the popover itself being unmounted with the panel up.
	 */
	onOpenChange?: (open: boolean) => void;
};

/**
 * Panel anchored under its trigger, dismissed on an outside click, on Escape,
 * and on anything that moves the trigger.
 *
 * The panel is rendered via a portal into `document.body` and positioned with
 * `fixed` coordinates rather than as an `absolute` child of the trigger: an
 * absolutely positioned panel is clipped by any `overflow-hidden`/`overflow-auto`
 * ancestor, which hid it entirely when the trigger lived inside a scrolling
 * table (see the certification column in `SinglePageComposer`'s data table).
 * `Text` portals its tooltip for the same reason.
 */
export const Popover = ({
	trigger,
	children,
	align = PopoverAlign.Right,
	panelClassName = '',
	surfaceClassName = DEFAULT_SURFACE,
	className = '',
	menu = false,
	restoreFocus = menu,
	disabled = false,
	placement = 'below',
	sideAnchor,
	ignorePress,
	onOpenChange,
}: PopoverProps) => {
	// Coordinates are captured together with the open state so the panel never
	// paints a frame at a previous trigger's position.
	const [position, setPosition] = useState<PanelPosition | null>(null);
	const anchorRef = useRef<HTMLDivElement>(null);
	const panelRef = useRef<HTMLDivElement>(null);
	const open = position != null;

	// Held in a ref so an inline callback does not re-subscribe the listeners on every render.
	const ignorePressRef = useRef(ignorePress);
	useEffect(() => {
		ignorePressRef.current = ignorePress;
	}, [ignorePress]);

	// Held in a ref so an inline callback does not re-report on every render.
	const onOpenChangeRef = useRef(onOpenChange);
	useEffect(() => {
		onOpenChangeRef.current = onOpenChange;
	}, [onOpenChange]);

	// `true` on the way in and `false` from the cleanup, rather than reporting
	// `open` itself. The cleanup also runs when this component goes away, which
	// is the close a caller would otherwise never hear about: reporting `open`
	// covers every dismissal the panel performs and none of the ones performed
	// *on* it, leaving a caller that dims what the panel covers dimmed for good.
	// `RuleTagPopover` is rendered only while the search has results, so an
	// emptying result list is exactly that case.
	useEffect(() => {
		if (!open) return;

		onOpenChangeRef.current?.(true);
		return () => {
			onOpenChangeRef.current?.(false);
		};
	}, [open]);

	// Closing from the keyboard puts focus back on the control that opened the panel.
	const [openedBy, setTrigger] = useState<HTMLElement | null>(null);
	const closeToTrigger = () => {
		setPosition(null);
		if (restoreFocus) openedBy?.focus();
	};
	const closeToTriggerRef = useRef(closeToTrigger);
	useEffect(() => {
		closeToTriggerRef.current = closeToTrigger;
	});

	// On open, focus the checked item or the first. `preventScroll`, since a scroll
	// would dismiss the panel.
	useEffect(() => {
		if (!open || !menu) return;
		const items = panelRef.current?.querySelectorAll<HTMLElement>(
			'[role^="menuitem"]:not([disabled])',
		);
		const first = items?.[0];
		const checked = panelRef.current?.querySelector<HTMLElement>('[aria-checked="true"]');
		(checked ?? first)?.focus({ preventScroll: true });
	}, [open, menu]);

	useEffect(() => {
		if (!open) return;

		const id = Symbol('popover');
		openPopovers.push(id);
		const close = () => setPosition(null);
		const handleMouseDown = (e: MouseEvent) => {
			const target = e.target as Node;
			if (anchorRef.current?.contains(target)) return;
			if (panelRef.current?.contains(target)) return;
			if (ignorePressRef.current?.(target)) return;
			close();
		};
		// Escape is taken on the way down and stopped there, so a panel opened
		// inside a modal is all it closes — the modal listens on the way back up.
		const handleKeyDown = (e: KeyboardEvent) => {
			if (e.key !== 'Escape') return;
			if (openPopovers[openPopovers.length - 1] !== id) return;
			e.stopPropagation();
			closeToTriggerRef.current();
		};
		// Fixed coordinates don't follow the trigger, so dismiss instead of
		// letting the panel drift away from it. Capture phase catches scrolling
		// in nested containers rather than only the window — including the
		// panel's own scroll, which has to be left alone.
		const handleScroll = (e: Event) => {
			if (panelRef.current?.contains(e.target as Node)) return;
			// A panel opened from this one (a dropdown inside a pop-up) scrolls on its own.
			if ((e.target as Element).closest?.('[data-popover-panel]')) return;
			close();
		};
		document.addEventListener('mousedown', handleMouseDown);
		document.addEventListener('keydown', handleKeyDown, true);
		window.addEventListener('scroll', handleScroll, true);
		window.addEventListener('resize', close);
		return () => {
			openPopovers.splice(openPopovers.indexOf(id), 1);
			document.removeEventListener('mousedown', handleMouseDown);
			document.removeEventListener('keydown', handleKeyDown, true);
			window.removeEventListener('scroll', handleScroll, true);
			window.removeEventListener('resize', close);
		};
	}, [open]);

	const handleMenuKeyDown = (e: React.KeyboardEvent) => {
		if (e.key === 'Tab') {
			// Tab leaves the menu, so it closes rather than hold the focus.
			closeToTrigger();
			return;
		}
		if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(e.key)) return;
		const items = [
			...(panelRef.current?.querySelectorAll<HTMLElement>(
				'[role^="menuitem"]:not([disabled])',
			) ?? []),
		];
		if (items.length === 0) return;
		e.preventDefault();
		const at = items.indexOf(document.activeElement as HTMLElement);
		const next =
			e.key === 'Home'
				? 0
				: e.key === 'End'
					? items.length - 1
					: e.key === 'ArrowDown'
						? (at + 1) % items.length
						: (at - 1 + items.length) % items.length;
		items[next].focus({ preventScroll: true });
	};

	// The trigger's box, read when the panel opens.
	const [triggerRect, setTriggerRect] = useState<DOMRect | null>(null);
	// The page can move the trigger while the panel is open (a banner appearing above it): the
	// panel follows by the same distance instead of being left covering what moved.
	useEffect(() => {
		if (!open || placement === 'side' || openedBy == null) return;
		let frame = 0;
		let lastTop = openedBy.getBoundingClientRect().top;
		const follow = () => {
			const rect = openedBy.getBoundingClientRect();
			const delta = rect.top - lastTop;
			if (Math.abs(delta) > 0.5) {
				lastTop = rect.top;
				// The sizing effect works from the trigger's current box, and from a height limit
				// measured again at the new spot.
				setTriggerRect(rect);
				setPosition((current) => {
					if (current == null) return current;
					const rest = { ...current, maxHeight: undefined, overflowY: undefined };
					if (rest.top != null) return { ...rest, top: rest.top + delta };
					if (rest.bottom != null) return { ...rest, bottom: rest.bottom - delta };
					return current;
				});
			}
			frame = window.requestAnimationFrame(follow);
		};
		frame = window.requestAnimationFrame(follow);
		return () => window.cancelAnimationFrame(frame);
	}, [open, placement, openedBy]);
	// For `side`: the anchor's box, read when the panel opens.
	const [sideBox, setSideBox] = useState<DOMRect | null>(null);
	// Keeps the panel inside the window's bottom edge, whatever opened it. One that does not fit
	// where it was put hangs the other side of its trigger when that has more room (`auto` and
	// `below`), and one that fits on neither side takes the room it has and scrolls.
	const sideSettled = useRef(false);
	useLayoutEffect(() => {
		if (position == null) sideSettled.current = false;
		const rect = triggerRect;
		const panel = panelRef.current;
		if (placement === 'side' || position == null || rect == null || panel == null) return;
		if (position.maxHeight != null) return;
		const natural = Math.max(panel.offsetHeight, panel.scrollHeight);
		if (position.top != null) {
			const room = window.innerHeight - EDGE_MARGIN - position.top;
			if (natural <= room) {
				sideSettled.current = true;
				return;
			}
			const above = rect.top - GAP - EDGE_MARGIN;
			// Which side it hangs on is settled once, as it opens: a panel that grows afterwards
			// (a tree row expanding) scrolls in the room it has rather than flipping over its trigger.
			if (sideSettled.current) {
				setPosition({ ...position, maxHeight: room, overflowY: 'auto' });
			} else if (above > room) {
				sideSettled.current = true;
				setPosition({
					...position,
					top: undefined,
					bottom: window.innerHeight - rect.top + GAP,
					...(natural > above ? { maxHeight: above, overflowY: 'auto' as const } : {}),
				});
			} else {
				setPosition({ ...position, maxHeight: room, overflowY: 'auto' });
			}
		} else if (position.bottom != null) {
			const room = window.innerHeight - EDGE_MARGIN - position.bottom;
			if (natural > room) setPosition({ ...position, maxHeight: room, overflowY: 'auto' });
		}
	}, [placement, position, triggerRect]);

	// A panel wider than the room beside its trigger would run off the window: slide it
	// back in, to the window's edge. A panel that spans its trigger (Stretch) is left as is.
	useLayoutEffect(() => {
		const panel = panelRef.current;
		if (position == null || position.width != null || panel == null) return;
		const rect = panel.getBoundingClientRect();
		// One that is wider than the window has nowhere better to go; moving it would only flip it.
		if (rect.width > window.innerWidth - 2 * EDGE_MARGIN) return;
		if (rect.left < EDGE_MARGIN && position.left == null) {
			setPosition({ ...position, right: undefined, left: EDGE_MARGIN });
		} else if (rect.right > window.innerWidth - EDGE_MARGIN && position.right == null) {
			setPosition({ ...position, left: undefined, right: EDGE_MARGIN });
		}
	}, [position]);

	// For `side`: the panel goes on the side of its anchor that has room for it; with room on
	// neither, it hangs below the trigger like any other popover, so it never covers its anchor.
	// It is placed again whenever its size changes (a search that narrows or widens its list),
	// and kept inside the window's bottom edge.
	const isOpen = position != null;
	useLayoutEffect(() => {
		const panel = panelRef.current;
		if (placement !== 'side' || !isOpen || panel == null) return;
		const place = () => {
			const box = sideBox;
			const trigger = triggerRect;
			if (box == null || trigger == null) return;
			const { width, height } = panel.getBoundingClientRect();
			const roomRight = window.innerWidth - box.right - GAP - EDGE_MARGIN;
			const roomLeft = box.left - GAP - EDGE_MARGIN;
			const preferRight = box.left + box.width / 2 < window.innerWidth / 2;
			// A panel taller than the window takes the whole height and scrolls, so its lower
			// rows stay reachable when it sits beside the anchor.
			const limit = window.innerHeight - 2 * EDGE_MARGIN;
			// scrollHeight leaves the border out and the measured height does not, so add it
			// back; otherwise a panel at the limit would flip its own constraint on and off.
			const natural = Math.max(
				height,
				panel.scrollHeight + (panel.offsetHeight - panel.clientHeight),
			);
			const fit: Pick<PanelPosition, 'maxHeight' | 'overflowY'> =
				natural > limit ? { maxHeight: limit, overflowY: 'auto' } : {};
			const top = Math.max(
				EDGE_MARGIN,
				Math.min(box.top, window.innerHeight - EDGE_MARGIN - Math.min(natural, limit)),
			);
			let next: PanelPosition;
			if (preferRight ? roomRight >= width : roomLeft >= width) {
				next = preferRight
					? { top, left: box.right + GAP, ...fit }
					: { top, right: window.innerWidth - box.left + GAP, ...fit };
			} else if (preferRight ? roomLeft >= width : roomRight >= width) {
				next = preferRight
					? { top, right: window.innerWidth - box.left + GAP, ...fit }
					: { top, left: box.right + GAP, ...fit };
			} else {
				// Neither side fits: below the anchor, else above it. When the panel is taller than
				// either gap it takes the larger one and scrolls. With no usable gap at all it is
				// pinned inside the window and may cover the anchor, which cannot be avoided.
				const below = window.innerHeight - EDGE_MARGIN - (box.bottom + GAP);
				const above = box.top - GAP - EDGE_MARGIN;
				const right = window.innerWidth - trigger.right;
				if (natural <= below) {
					next = { top: box.bottom + GAP, right };
				} else if (natural <= above) {
					next = { top: box.top - GAP - natural, right };
				} else if (Math.max(below, above) >= MIN_SCROLL_HEIGHT) {
					next =
						below >= above
							? { top: box.bottom + GAP, right, maxHeight: below, overflowY: 'auto' }
							: { top: EDGE_MARGIN, right, maxHeight: above, overflowY: 'auto' };
				} else {
					next = {
						top: EDGE_MARGIN,
						right,
						maxHeight: window.innerHeight - 2 * EDGE_MARGIN,
						overflowY: 'auto',
					};
				}
			}
			setPosition((current) =>
				current != null &&
				current.top === next.top &&
				current.left === next.left &&
				current.right === next.right &&
				current.maxHeight === next.maxHeight
					? current
					: next,
			);
		};
		const observer = new ResizeObserver(place);
		observer.observe(panel);
		return () => observer.disconnect();
	}, [placement, isOpen, sideBox, triggerRect]);

	// A panel that is open when the popover is disabled closes.
	const [wasDisabled, setWasDisabled] = useState(disabled);
	if (disabled !== wasDisabled) {
		setWasDisabled(disabled);
		if (disabled && position != null) setPosition(null);
	}

	const toggle = (e: React.MouseEvent) => {
		e.stopPropagation();
		if (disabled) return;
		setTrigger(e.currentTarget as HTMLElement);
		const target = e.currentTarget as HTMLElement;
		const rect = target.getBoundingClientRect();
		// Read now: the event's `currentTarget` is cleared by the time the updater below runs.
		const box = (sideAnchor?.(target) ?? target).getBoundingClientRect();
		setTriggerRect(rect);
		setSideBox(placement === 'side' ? box : null);
		setPosition((prev) => {
			if (prev != null) return null;
			if (placement === 'side') {
				return box.left + box.width / 2 < window.innerWidth / 2
					? { top: box.top, left: box.right + GAP }
					: { top: box.top, right: window.innerWidth - box.left + GAP };
			}
			// Above the trigger the panel hangs from its bottom edge, so it grows upward.
			const vertical =
				placement === 'above'
					? { bottom: window.innerHeight - rect.top + GAP }
					: { top: rect.bottom + GAP };
			if (align === PopoverAlign.Stretch) {
				return { ...vertical, left: rect.left, width: rect.width };
			}
			if (align === PopoverAlign.Left) return { ...vertical, left: rect.left };
			return { ...vertical, right: window.innerWidth - rect.right };
		});
	};

	return (
		<div ref={anchorRef} className={className}>
			{trigger({ open, toggle })}
			{position != null &&
				createPortal(
					<div
						ref={panelRef}
						data-popover-panel
						// `--popover-room` is the room the panel has on the side it settled: from its top
						// edge to the window's bottom, or, hung above its trigger, from its bottom edge up
						// to the window's top. For content that sizes itself to it: calc(var(--popover-room) - 40px).
						style={{
							...position,
							...(position.top != null
								? ({
										'--popover-room': `${window.innerHeight - position.top}px`,
									} as React.CSSProperties)
								: position.bottom != null
									? ({
											'--popover-room': `${window.innerHeight - EDGE_MARGIN - position.bottom}px`,
										} as React.CSSProperties)
									: {}),
						}}
						onKeyDown={menu ? handleMenuKeyDown : undefined}
						className={`fixed z-[1000] ${surfaceClassName} ${panelClassName}`}
					>
						{children({ close: closeToTrigger })}
					</div>,
					document.body,
				)}
		</div>
	);
};
