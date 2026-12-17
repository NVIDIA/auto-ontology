// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useRef, type ReactNode } from 'react';
import { Button } from '@/common/Button';
import { Size, ButtonTheme } from '@/enums/button';
import { Modal } from './Modal';
import { Icon, IconName } from '@/common/icons';

type Tone = 'danger' | 'default';

export type ConfirmModalProps = {
	open: boolean;
	title: string;
	message: ReactNode;
	confirmLabel?: string;
	cancelLabel?: string;
	onConfirm: () => void | Promise<void>;
	onCancel: () => void;
	confirming?: boolean;
	error?: string | null;
	tone?: Tone;
	/** Overrides the default trash icon shown in the header and confirm button. */
	icon?: IconName;
	className?: string;
};

export const ConfirmModal = ({
	open,
	title,
	message,
	confirmLabel = 'Delete',
	cancelLabel = 'Cancel',
	onConfirm,
	onCancel,
	confirming = false,
	error = null,
	tone = 'danger',
	icon: iconProp,
	className = 'w-[413px] max-w-full overflow-hidden rounded-lg! shadow-[0_6px_12px_var(--color-shadow-key),0_8px_24px_var(--color-shadow-ambient)]!',
}: ConfirmModalProps) => {
	const cancelRef = useRef<HTMLButtonElement>(null);

	useEffect(() => {
		if (open) cancelRef.current?.focus();
	}, [open]);

	// A delete shows the trash; any other confirmation shows an icon only when it is given one.
	const icon = iconProp ?? IconName.Trash;
	const showTrash = tone === 'danger' || iconProp !== undefined;

	return (
		<Modal open={open} onClose={onCancel} className={className}>
			<div className="flex items-center gap-2 rounded-t-lg border-b border-[var(--color-menu-divider)] bg-surface-default px-4 py-3">
				{showTrash && (
					<Icon name={icon} className="h-6 w-6 shrink-0 text-heading" aria-hidden />
				)}
				<h3 className="flex h-6 min-w-0 flex-1 items-center text-sm font-semibold text-heading">
					{title}
				</h3>
				<Button
					onClick={onCancel}
					disabled={confirming}
					theme={ButtonTheme.Icon}
					size={Size.SMALL}
					iconOnly
					aria-label="Close"
				>
					<Icon name={IconName.CloseX} className="h-6 w-6" aria-hidden />
				</Button>
			</div>
			<div className="p-4">
				<div className="wrap-anywhere text-sm text-heading">{message}</div>
				{error != null && (
					<p className="mt-4 rounded-lg border border-error-bg bg-error-bg px-3 py-2 text-sm text-error-text dark:border-error-bg dark:bg-error-bg">
						{error}
					</p>
				)}
			</div>
			<div className="flex items-center justify-end gap-2 rounded-b-lg border-t border-divider px-4 py-3">
				<Button
					ref={cancelRef}
					onClick={onCancel}
					disabled={confirming}
					theme={ButtonTheme.Outline}
					size={Size.REGULAR}
				>
					{cancelLabel}
				</Button>
				<Button
					onClick={() => {
						void onConfirm();
					}}
					loading={confirming}
					theme={tone === 'danger' ? ButtonTheme.DangerOutline : ButtonTheme.Primary}
					size={Size.REGULAR}
					iconPosition={showTrash && !confirming ? 'left' : undefined}
				>
					{showTrash && !confirming && (
						<Icon name={icon} className="h-6 w-6" aria-hidden />
					)}
					{confirming ? `${confirmLabel}…` : confirmLabel}
				</Button>
			</div>
		</Modal>
	);
};
