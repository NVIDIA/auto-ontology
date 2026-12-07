// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useRef, type ReactElement, type ReactNode } from 'react';
import { Button } from '@/common/Button';
import { Size, ButtonTheme } from '@/enums/button';
import { Icon, IconName } from '@/common/icons';
import { Text } from '@/common/Text';
import { TextVariant } from '@/enums/text';
import { Modal } from './Modal';

export type StepperFooterAction = {
	label: string;
	onClick: () => void;
	disabled?: boolean;
	loading?: boolean;
	variant?: 'primary' | 'outline';
	/** Drawn at the left of the label. */
	icon?: IconName;
};

export type ModalWithStepsProps = {
	open: boolean;
	inert?: boolean;
	dismissible?: boolean;
	contentClassName?: string;
	onClose: () => void;
	title: string;
	titleIcon?: IconName | ReactElement;
	steps: readonly string[];
	activeStep: number;
	onActiveStepChange?: (step: number) => void;
	disabledSteps?: number[];
	children: ReactNode;
	footerActions: StepperFooterAction[];
	alert?: ReactNode;
	className?: string;
};

enum StepStatus {
	DISABLED = 'disabled',
	ACTIVE = 'active',
	COMPLETED = 'completed',
	INACTIVE = 'inactive',
}

const stepStatusClass: Record<StepStatus, string> = {
	[StepStatus.DISABLED]: 'pointer-events-none text-secondary dark:text-disabled',
	[StepStatus.ACTIVE]: 'pointer-events-none font-semibold text-heading',
	[StepStatus.COMPLETED]:
		'cursor-pointer text-body hover:rounded-lg hover:bg-[var(--color-menu-header)] hover:text-action-text',
	[StepStatus.INACTIVE]: 'pointer-events-none text-secondary',
};

const getStepStatus = (index: number, activeStep: number, disabledSteps: number[]): StepStatus => {
	if (disabledSteps.includes(index)) return StepStatus.DISABLED;
	if (activeStep === index) return StepStatus.ACTIVE;
	if (activeStep > index) return StepStatus.COMPLETED;
	return StepStatus.INACTIVE;
};

export const ModalWithSteps = ({
	open,
	inert,
	dismissible,
	contentClassName = '',
	onClose,
	title,
	titleIcon = IconName.Database,
	steps,
	activeStep,
	onActiveStepChange,
	disabledSteps = [],
	children,
	footerActions,
	alert = null,
	className = 'flex max-h-[calc(100dvh-2rem)] w-[760px] max-w-full flex-col overflow-hidden',
}: ModalWithStepsProps) => {
	const contentRef = useRef<HTMLDivElement>(null);

	useEffect(() => {
		contentRef.current?.scrollTo(0, 0);
	}, [activeStep]);

	return (
		<Modal
			open={open}
			inert={inert}
			dismissible={dismissible}
			onClose={onClose}
			className={className}
		>
			<div className="flex shrink-0 items-center justify-between rounded-t-xl border-b border-[var(--color-menu-divider)] bg-surface-default px-4 py-3">
				<div className="flex items-center gap-2">
					{typeof titleIcon === 'string' ? (
						<Icon name={titleIcon} className="h-6 w-6 text-body" />
					) : (
						titleIcon
					)}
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

			<nav
				className="flex min-h-[42px] shrink-0 flex-wrap items-center gap-1 border-b border-[var(--color-menu-divider)] bg-surface-default px-5 py-2"
				aria-label="Connection wizard steps"
			>
				{steps.map((label, index) => {
					const status = getStepStatus(index, activeStep, disabledSteps);
					return (
						<div key={label} className="flex items-center gap-1">
							<button
								type="button"
								disabled={status !== StepStatus.COMPLETED}
								onClick={() => {
									if (status === StepStatus.COMPLETED) {
										onActiveStepChange?.(index);
									}
								}}
								className={`rounded-lg px-2 py-1 text-sm capitalize transition-colors ${stepStatusClass[status]}`}
							>
								{label}
							</button>
							{index < steps.length - 1 && (
								<Icon
									name={IconName.ChevronRight}
									className="h-6 w-6 shrink-0 text-disabled"
									aria-hidden
								/>
							)}
						</div>
					);
				})}
			</nav>

			<div
				ref={contentRef}
				className={`flex max-h-[min(70vh,520px)] min-h-0 flex-col overflow-y-auto bg-surface-system p-5 ${contentClassName}`}
			>
				{children}
			</div>

			<div className="flex min-h-[60px] shrink-0 flex-col items-stretch gap-2 rounded-b-xl bg-surface-default px-4 py-3 sm:flex-row sm:items-center sm:gap-3">
				{alert != null && (
					<div className="max-h-[24dvh] min-w-0 flex-1 overflow-y-auto rounded-lg border border-error-bg bg-error-bg px-3 py-2 text-sm wrap-anywhere text-error-text">
						{alert}
					</div>
				)}
				<div
					className={`flex flex-1 flex-wrap justify-end gap-2 ${alert == null ? '' : 'shrink-0'}`}
				>
					{footerActions.map((action) => {
						const isPrimary = action.variant !== 'outline';
						const icon =
							action.icon ??
							(isPrimary && action.label.startsWith('Save')
								? IconName.Save
								: undefined);
						return (
							<Button
								key={action.label}
								onClick={action.onClick}
								loading={action.loading}
								disabled={action.disabled}
								theme={isPrimary ? ButtonTheme.Primary : ButtonTheme.Outline}
								size={Size.REGULAR}
								iconPosition={icon ? 'left' : undefined}
							>
								{icon && !action.loading && (
									<Icon name={icon} className="h-6 w-6" aria-hidden />
								)}
								{action.loading ? `${action.label}…` : action.label}
							</Button>
						);
					})}
				</div>
			</div>
		</Modal>
	);
};
