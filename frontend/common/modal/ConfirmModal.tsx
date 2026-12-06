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
	confirmDisabled?: boolean;
	error?: string | null;
	tone?: Tone;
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
	confirmDisabled = false,
	error = null,
	tone = 'danger',
	className = 'w-full max-w-sm',
}: ConfirmModalProps) => {
	const cancelRef = useRef<HTMLButtonElement>(null);

	useEffect(() => {
		if (open) cancelRef.current?.focus();
	}, [open]);

	return (
		<Modal open={open} onClose={onCancel} className={className}>
			<div className="flex items-center justify-between border-b border-zinc-200 px-6 py-4 dark:border-zinc-700">
				<h3 className="text-base font-semibold text-heading">{title}</h3>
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
			<div className="space-y-4 p-6">
				<div className="wrap-anywhere text-sm text-body">{message}</div>
				{error != null && (
					<p className="rounded-lg border border-error-bg bg-error-bg px-3 py-2 text-sm text-error-text dark:border-error-bg dark:bg-error-bg">
						{error}
					</p>
				)}
				<div className="flex justify-end gap-2">
					<Button
						ref={cancelRef}
						onClick={onCancel}
						disabled={confirming}
						theme={ButtonTheme.Secondary}
						size={Size.REGULAR}
					>
						{cancelLabel}
					</Button>
					<Button
						onClick={() => {
							void onConfirm();
						}}
						loading={confirming}
						disabled={confirmDisabled || confirming}
						theme={tone === 'danger' ? ButtonTheme.Danger : ButtonTheme.Primary}
						size={Size.REGULAR}
					>
						{confirming ? `${confirmLabel}…` : confirmLabel}
					</Button>
				</div>
			</div>
		</Modal>
	);
};
