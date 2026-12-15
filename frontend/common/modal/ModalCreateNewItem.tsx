// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import type { ReactNode } from 'react';
import { Button } from '@/common/Button';
import { Size, ButtonTheme } from '@/enums/button';
import { Modal } from './Modal';
import { Icon, IconName } from '@/common/icons';
import { Text } from '@/common/Text';
import { Spinner } from '@/common/Spinner';
import { TextVariant } from '@/enums/text';

export type ModalSecondaryAction = {
	label: string;
	onClick: () => void | Promise<void>;
	disabled?: boolean;
};

/** A footer message: plain text, or a semibold label followed by its detail ("SQL Invalid: ..."). */
export type ModalMessage = string | { label: string; text?: string };

const FooterMessage = ({ message }: { message: ModalMessage }) =>
	typeof message === 'string' ? (
		<Text variant={TextVariant.Body} text={message} focusable />
	) : (
		<Text
			variant={TextVariant.Body}
			text={message.text ? `${message.label} ${message.text}` : message.label}
			focusable
		>
			<span className="font-semibold">{message.label}</span>
			{message.text ? ` ${message.text}` : null}
		</Text>
	);

export type ModalCreateNewItemProps = {
	open: boolean;
	onClose: () => void;
	title: string;
	/** Icon drawn before the title in the header. */
	icon?: IconName;
	submitLabel: string;
	onSubmit: () => void | Promise<void>;
	canSubmit: boolean;
	/** Shows the submit button's spinner while the request is in flight. */
	submitting?: boolean;
	children: ReactNode;
	className?: string;
	/** Optional secondary button rendered left of the submit button, e.g. "Validate SQL". */
	secondaryAction?: ModalSecondaryAction;
	/** Told in the footer, left of the buttons, as the file upload pop-up tells a failed upload. */
	error?: ModalMessage | null;
	/** Told in the same place, with the success icon. An `error` takes its place. */
	success?: ModalMessage | null;
};

/**
 * The icon on the submit button: Save keeps the save icon, and a create button (Create, Add, Invite)
 * shows the icon of what it creates, the pop-up's own `icon`.
 */
const submitIconFor = (label: string, icon?: IconName): IconName | undefined => {
	if (label.startsWith('Save')) return IconName.Save;
	return /^(Creat|Add|Invit)/.test(label) ? icon : undefined;
};

/**
 * The settings pop-up: a header (icon, title, close), a body on the grey
 * system background, and a footer with Cancel and the primary action.
 */
export const ModalCreateNewItem = ({
	open,
	onClose,
	title,
	icon,
	submitLabel,
	onSubmit,
	canSubmit,
	submitting = false,
	children,
	className = 'w-[760px] max-w-full',
	secondaryAction,
	error,
	success,
}: ModalCreateNewItemProps) => (
	<Modal
		open={open}
		onClose={onClose}
		className={`flex max-h-[calc(100vh-2rem)] flex-col overflow-hidden ${className}`}
	>
		<div className="flex items-center justify-between border-b border-[var(--color-menu-divider)] bg-surface-default px-4 py-3">
			<div className="flex min-w-0 items-center gap-2">
				{icon ? (
					<Icon name={icon} className="h-6 w-6 shrink-0 text-body" aria-hidden />
				) : null}
				<Text as="h2" variant={TextVariant.Heading} text={title} />
			</div>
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
		<div className="min-h-0 flex-1 space-y-4 overflow-y-auto bg-surface-system p-5">
			{children}
		</div>
		<div className="flex items-center justify-between gap-4 border-t border-divider bg-surface-default px-4 py-3">
			{error ? (
				<div role="alert" className="flex min-w-0 items-center gap-1">
					<Icon name={IconName.StatusError} className="h-6 w-6 shrink-0" aria-hidden />
					<FooterMessage message={error} />
				</div>
			) : success ? (
				<div role="status" className="flex min-w-0 items-center gap-1">
					<Icon name={IconName.StatusSuccess} className="h-6 w-6 shrink-0" aria-hidden />
					<FooterMessage message={success} />
				</div>
			) : (
				<span />
			)}
			<div className="flex shrink-0 items-center gap-2">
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
				<Button theme={ButtonTheme.Outline} size={Size.REGULAR} onClick={onClose}>
					Cancel
				</Button>
				<Button
					onClick={() => {
						void onSubmit();
					}}
					disabled={!canSubmit}
					loading={submitting}
					theme={ButtonTheme.Primary}
					size={Size.REGULAR}
					iconPosition={
						submitIconFor(submitLabel, icon) || submitting ? 'left' : undefined
					}
				>
					{submitting ? (
						<Spinner />
					) : submitIconFor(submitLabel, icon) ? (
						<Icon
							name={submitIconFor(submitLabel, icon)!}
							className="h-6 w-6"
							aria-hidden
						/>
					) : null}
					{submitLabel}
				</Button>
			</div>
		</div>
	</Modal>
);
