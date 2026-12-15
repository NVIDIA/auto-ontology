// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';

type ModalProps = {
	open: boolean;
	onClose: () => void;
	children: ReactNode;
	className?: string;
	overlayClassName?: string;
	align?: 'center' | 'top';
	/** When false, only the dialog's own controls close it: neither a click on the backdrop nor Escape does. */
	dismissible?: boolean;
	/** Accessible name of the dialog. */
	ariaLabel?: string;
};

export const Modal = ({
	open,
	onClose,
	children,
	className = '',
	overlayClassName,
	align = 'center',
	dismissible = false,
	ariaLabel,
}: ModalProps) => {
	const dialogRef = useRef<HTMLDivElement>(null);
	// Moves focus into the dialog so keyboard input does not reach the page behind it.
	// The control that had focus when the dialog opened. It is read while rendering, before
	// the dialog's children mount, because a child with `autoFocus` takes focus on commit.
	const focusedNow = () =>
		typeof document !== 'undefined' && document.activeElement instanceof HTMLElement
			? document.activeElement
			: null;
	const [wasOpen, setWasOpen] = useState(open);
	const [opener, setOpener] = useState<HTMLElement | null>(() => (open ? focusedNow() : null));
	if (wasOpen !== open) {
		setWasOpen(open);
		setOpener(open ? focusedNow() : null);
	}
	useEffect(() => {
		if (!open) return;
		const dialog = dialogRef.current;
		// A field inside may already have taken focus (autoFocus): leave it there.
		if (dialog != null && !dialog.contains(document.activeElement)) dialog.focus();
		// Tab and Shift+Tab stay inside the dialog while it is open.
		const handleTab = (event: KeyboardEvent) => {
			if (event.key !== 'Tab' || dialog == null) return;
			const focusable = Array.from(
				dialog.querySelectorAll<HTMLElement>(
					'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
				),
			);
			if (focusable.length === 0) {
				event.preventDefault();
				return;
			}
			const first = focusable[0];
			const last = focusable[focusable.length - 1];
			const active = document.activeElement;
			if (event.shiftKey && (active === first || active === dialog)) {
				event.preventDefault();
				last.focus();
			} else if (!event.shiftKey && active === last) {
				event.preventDefault();
				first.focus();
			} else if (active != null && !dialog.contains(active)) {
				event.preventDefault();
				first.focus();
			}
		};
		document.addEventListener('keydown', handleTab);
		return () => {
			document.removeEventListener('keydown', handleTab);
			// Focus goes back to what opened the dialog.
			if (opener?.isConnected) opener.focus();
		};
	}, [open, opener]);

	useEffect(() => {
		if (!open) return;
		const prev = document.body.style.overflow;
		document.body.style.overflow = 'hidden';
		return () => {
			document.body.style.overflow = prev;
		};
	}, [open]);

	useEffect(() => {
		if (!open || !dismissible) return;
		const handleKey = (e: KeyboardEvent) => {
			if (e.key === 'Escape') onClose();
		};
		document.addEventListener('keydown', handleKey);
		return () => document.removeEventListener('keydown', handleKey);
	}, [open, onClose, dismissible]);

	if (!open) return null;

	return createPortal(
		<div
			className={`fixed inset-0 z-50 flex justify-center ${
				align === 'top' ? 'items-start' : 'items-center'
			} ${overlayClassName ?? (align === 'top' ? 'p-4 pt-16' : 'p-4')}`}
		>
			<div
				className="absolute inset-0 bg-overlay-popup transition-opacity"
				onClick={dismissible ? onClose : undefined}
				aria-hidden
			/>
			<div
				className={`relative rounded-xl border border-divider bg-surface-default shadow-xl ${className}`}
				ref={dialogRef}
				tabIndex={-1}
				role="dialog"
				aria-modal="true"
				aria-label={ariaLabel}
			>
				{children}
			</div>
		</div>,
		document.body,
	);
};
