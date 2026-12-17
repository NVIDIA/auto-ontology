// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useRef, useSyncExternalStore } from 'react';
import Link from 'next/link';
import { createPortal } from 'react-dom';
import { Button } from '@/common/Button';
import { Spinner } from '@/common/Spinner';
import { Size, ButtonTheme } from '@/enums/button';
import { ToastVariant } from '@/enums/toast';
import { Icon, IconName } from '@/common/icons';

type ToastProps = {
	open: boolean;
	message: string;
	title?: string;
	variant?: ToastVariant;
	onClose: () => void;
	/** A link shown after the message, e.g. "View Rule". */
	action?: { label: string; href: string };
};

// Mirror the Omnichat AlertInline visual language: round coloured icon,
// optional bold title, message with capitalised first letter, and a close
// button on the right — all inside a white card pinned to the bottom of
// the viewport (matches `Snackbar` from omnichat's Alert/styled.tsx).

const iconColorClass: Record<ToastVariant, string> = {
	[ToastVariant.Error]: 'text-error-text',
	[ToastVariant.Success]: 'text-success dark:text-success',
	[ToastVariant.Info]: 'text-link dark:text-link',
	[ToastVariant.Loading]: 'text-action-text',
};

const VariantIcon = ({ variant }: { variant: ToastVariant }) => {
	const className = `h-5 w-5 shrink-0 ${iconColorClass[variant]}`;
	if (variant === ToastVariant.Loading) {
		return <Spinner className={className} />;
	}
	if (variant === ToastVariant.Success) {
		return <Icon name={IconName.StatusSuccess} className="h-6 w-6 shrink-0" aria-hidden />;
	}
	if (variant === ToastVariant.Error) {
		return <Icon name={IconName.StatusError} className="h-6 w-6 shrink-0" aria-hidden />;
	}
	return <Icon name={IconName.Info} className={className} aria-hidden />;
};

const defaultTitle: Record<ToastVariant, string | undefined> = {
	[ToastVariant.Error]: 'Error',
	[ToastVariant.Success]: undefined,
	[ToastVariant.Info]: undefined,
	[ToastVariant.Loading]: undefined,
};

const capitalizeFirst = (value: string): string =>
	value.length === 0 ? value : value.charAt(0).toUpperCase() + value.slice(1);

/** A toast closes itself after this long. A loading, error or long toast stays until closed. */
const AUTO_DISMISS_MS = 4000;

/** A toast with more text than this stays until it is closed, so there is time to read it. */
const LONG_MESSAGE_CHARS = 80;

// Track hydration via useSyncExternalStore so the snapshot differs between
// server (false) and client (true) without a setState-in-effect.
const subscribeHydration = () => () => {};
const getHydratedSnapshot = () => true;
const getHydratedServerSnapshot = () => false;

export const Toast = ({
	open,
	message,
	title,
	variant = ToastVariant.Error,
	onClose,
	action,
}: ToastProps) => {
	const mounted = useSyncExternalStore(
		subscribeHydration,
		getHydratedSnapshot,
		getHydratedServerSnapshot,
	);

	// The latest `onClose`, so a parent re-rendering with a new callback does not restart the timer.
	const onCloseRef = useRef(onClose);
	useEffect(() => {
		onCloseRef.current = onClose;
	}, [onClose]);

	const isLong = (title ?? '').length + message.length > LONG_MESSAGE_CHARS;

	// Restarts when a new message replaces the one shown.
	useEffect(() => {
		if (!open || variant === ToastVariant.Loading || variant === ToastVariant.Error || isLong)
			return;
		const timer = window.setTimeout(() => onCloseRef.current(), AUTO_DISMISS_MS);
		return () => window.clearTimeout(timer);
	}, [open, message, isLong, variant]);

	if (!mounted || !open) return null;

	const resolvedTitle = title ?? defaultTitle[variant];

	return createPortal(
		<div
			role="status"
			aria-live="polite"
			className="pointer-events-none fixed inset-x-0 bottom-[3%] z-[100] flex justify-center px-4"
		>
			<div className="pointer-events-auto flex w-max max-w-full items-center gap-5 rounded-lg bg-surface-default px-2 py-1.5 shadow-[0_6px_12px_0_var(--color-shadow-key),0_8px_24px_0_var(--color-shadow-ambient)]">
				<div className="flex items-center gap-1">
					<VariantIcon variant={variant} />
					{resolvedTitle ? (
						<span className="text-sm font-semibold text-heading">{resolvedTitle}</span>
					) : null}
					<span className="text-sm text-body">{capitalizeFirst(message)}</span>
					{action ? (
						<Link
							href={action.href}
							onClick={onClose}
							className="text-sm text-link no-underline transition-colors hover:text-link-hover"
						>
							{action.label}
						</Link>
					) : null}
				</div>
				<Button
					theme={ButtonTheme.Icon}
					size={Size.SMALL}
					iconOnly
					type="button"
					onClick={onClose}
					aria-label="Dismiss notification"
				>
					<Icon name={IconName.CloseX} className="h-6 w-6" aria-hidden />
				</Button>
			</div>
		</div>,
		document.body,
	);
};
