// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Hint } from '@/common/Hint';
import { Icon, IconName } from '@/common/icons';

type UndoRedoControlsProps = {
	canUndo: boolean;
	canRedo: boolean;
	onUndo: () => void;
	onRedo: () => void;
};

const BUTTON_CLASS =
	'flex h-6 w-6 items-center justify-center rounded border border-transparent text-body transition-colors enabled:hover:border-action-selected enabled:hover:bg-action-light-hover enabled:hover:text-action-text disabled:cursor-not-allowed disabled:text-divider-strong';

export const UndoRedoControls = ({ canUndo, canRedo, onUndo, onRedo }: UndoRedoControlsProps) => (
	<div className="flex h-10 items-center gap-1 rounded-lg bg-surface-default px-2 shadow-menu">
		<Hint text="Undo">
			<button
				type="button"
				aria-label="Undo"
				disabled={!canUndo}
				onClick={onUndo}
				className={BUTTON_CLASS}
			>
				<Icon name={IconName.Undo} className="h-6 w-6" />
			</button>
		</Hint>
		<div className="h-5 w-px bg-divider" />
		<Hint text="Redo">
			<button
				type="button"
				aria-label="Redo"
				disabled={!canRedo}
				onClick={onRedo}
				className={BUTTON_CLASS}
			>
				<Icon name={IconName.Redo} className="h-6 w-6" />
			</button>
		</Hint>
	</div>
);
