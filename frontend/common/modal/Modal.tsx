// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useLayoutEffect, useRef, type ReactNode } from 'react';
import { createPortal } from 'react-dom';

type ModalProps = {
	open: boolean;
	inert?: boolean;
	onClose: () => void;
	children: ReactNode;
	className?: string;
	overlayClassName?: string;
	align?: 'center' | 'top';
	/** When false, only the dialog's own controls close it: neither a click on the backdrop nor Escape does. */
	dismissible?: boolean;
};

const lastFocused = new WeakMap<Element, HTMLElement>();
let openDialogs = 0;
let previousOverflow = '';

export const Modal = ({
	open,
	inert = false,
	onClose,
	children,
	className = '',
	overlayClassName,
	align = 'center',
	dismissible = false,
}: ModalProps) => {
	const dialogRef = useRef<HTMLDivElement>(null);
	const closeRef = useRef<(() => void) | undefined>(dismissible ? onClose : undefined);
	useLayoutEffect(() => {
		closeRef.current = dismissible ? onClose : undefined;
	}, [dismissible, onClose]);

	useLayoutEffect(() => {
		if (!open) return;
		const dialog = dialogRef.current!;
		const parent = Array.from(document.querySelectorAll('[aria-modal="true"]'))
			.filter((el) => el !== dialog)
			.at(-1);
		const opener =
			document.activeElement instanceof HTMLElement &&
			document.activeElement !== document.body
				? document.activeElement
				: parent && lastFocused.get(parent);
		const isTopDialog = () =>
			Array.from(document.querySelectorAll('[aria-modal="true"]'))
				.filter((el) => !el.closest('[inert]'))
				.at(-1) === dialog;
		const controls = () =>
			Array.from(
				dialog.querySelectorAll<HTMLElement>(
					'button, a[href], input, select, textarea, [tabindex], [contenteditable="true"]',
				),
			).filter(
				(el) =>
					el.tabIndex >= 0 &&
					!el.matches(':disabled') &&
					!el.closest('[inert]') &&
					el.getClientRects().length &&
					getComputedStyle(el).visibility !== 'hidden',
			);
		const focusFirst = () => (controls()[0] ?? dialog).focus();
		const contain = (event: FocusEvent) => {
			if (event.target instanceof HTMLElement && dialog.contains(event.target))
				lastFocused.set(dialog, event.target);
			else if (isTopDialog()) focusFirst();
		};
		const keydown = (event: KeyboardEvent) => {
			if (event.defaultPrevented || !isTopDialog()) return;
			if (event.key === 'Escape' && closeRef.current) {
				event.preventDefault();
				closeRef.current();
			} else if (event.key === 'Tab') {
				const items = controls();
				const first = items[0] ?? dialog;
				const last = items.at(-1) ?? dialog;
				const active = document.activeElement;
				if (
					!items.length ||
					!items.includes(active as HTMLElement) ||
					(event.shiftKey ? active === first : active === last)
				) {
					event.preventDefault();
					(event.shiftKey ? last : first).focus();
				}
			}
		};
		if (isTopDialog() && !dialog.contains(document.activeElement)) focusFirst();
		document.addEventListener('focusin', contain);
		document.addEventListener('keydown', keydown);
		return () => {
			document.removeEventListener('focusin', contain);
			document.removeEventListener('keydown', keydown);
			queueMicrotask(() => {
				if (opener?.isConnected && !opener.closest('[inert]')) opener.focus();
			});
		};
	}, [open]);

	useEffect(() => {
		if (!open) return;
		if (openDialogs++ === 0) {
			previousOverflow = document.body.style.overflow;
			document.body.style.overflow = 'hidden';
		}
		return () => {
			if (--openDialogs === 0) document.body.style.overflow = previousOverflow;
		};
	}, [open]);

	if (!open) return null;

	return createPortal(
		<div
			inert={inert}
			className={`fixed inset-0 z-50 flex justify-center ${
				align === 'top' ? 'items-start' : 'items-center'
			} ${overlayClassName ?? (align === 'top' ? 'p-4 pt-16' : 'p-4')}`}
		>
			<div
				className="absolute inset-0 bg-black/40 transition-opacity"
				onClick={dismissible ? onClose : undefined}
				aria-hidden
			/>
			<div
				className={`relative rounded-xl border border-zinc-200 bg-surface-default shadow-xl dark:border-zinc-700 dark:bg-zinc-800 ${className}`}
				ref={dialogRef}
				tabIndex={-1}
				role="dialog"
				aria-modal="true"
			>
				{children}
			</div>
		</div>,
		document.body,
	);
};
