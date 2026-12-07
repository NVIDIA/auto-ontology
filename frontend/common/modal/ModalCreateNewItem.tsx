// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import type { ReactNode } from 'react';
import { Button } from '@/common/Button';
import { Size, ButtonTheme } from '@/enums/button';
import { Modal } from './Modal';
import { Icon, IconName } from '@/common/icons';

export type ModalSecondaryAction = {
	label: string;
	onClick: () => void | Promise<void>;
	disabled?: boolean;
};

export type ModalCreateNewItemProps = {
	open: boolean;
	onClose: () => void;
	title: string;
	submitLabel: string;
	onSubmit: () => void | Promise<void>;
	canSubmit: boolean;
	children: ReactNode;
	className?: string;
	/** Optional secondary button rendered left of the submit button, e.g. "Validate SQL". */
	secondaryAction?: ModalSecondaryAction;
};

export const ModalCreateNewItem = ({
	open,
	onClose,
	title,
	submitLabel,
	onSubmit,
	canSubmit,
	children,
	className = 'min-h-[400px] w-[800px] max-w-full',
	secondaryAction,
}: ModalCreateNewItemProps) => (
	<Modal open={open} onClose={onClose} className={className}>
		<div className="flex items-center justify-between border-b border-zinc-200 px-6 py-4 dark:border-zinc-700">
			<h3 className="text-base font-semibold text-heading">{title}</h3>
			<Button
				onClick={onClose}
				theme={ButtonTheme.Icon}
				size={Size.SMALL}
				iconOnly
				aria-label="Close"
			>
				<Icon name={IconName.CloseX} className="h-6 w-6" aria-hidden />
			</Button>
		</div>
		<div className="space-y-4 p-6">
			{children}
			<div className="flex justify-end gap-3">
				{secondaryAction && (
					<Button
						onClick={() => {
							void secondaryAction.onClick();
						}}
						disabled={secondaryAction.disabled}
						theme={ButtonTheme.Outline}
						size={Size.REGULAR}
					>
						{secondaryAction.label}
					</Button>
				)}
				<Button
					onClick={() => {
						void onSubmit();
					}}
					disabled={!canSubmit}
					theme={ButtonTheme.Primary}
					size={Size.REGULAR}
				>
					{submitLabel}
				</Button>
			</div>
		</div>
	</Modal>
);
