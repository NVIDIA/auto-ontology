// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Button } from '@/common/Button';
import { Icon, IconName } from '@/common/icons';
import { PopoverMenu } from '@/common/PopoverMenu';
import { ButtonTheme, Size } from '@/enums/button';

/** The Edit / Delete menu of one analysis, on its card and on its table row. */
export const AnalysisActionsMenu = ({
	name,
	onEdit,
	onDelete,
}: {
	name: string;
	onEdit: () => void;
	onDelete: () => void;
}) => (
	<PopoverMenu
		// A flex box: as a block, the wrapper adds a line box that pushes the button up.
		className="flex shrink-0 items-center"
		items={[
			{
				label: 'Edit',
				icon: <Icon name={IconName.Pencil} className="h-6 w-6" />,
				onClick: onEdit,
			},
			{
				label: 'Delete',
				icon: <Icon name={IconName.Trash} className="h-6 w-6" />,
				onClick: onDelete,
				danger: true,
			},
		]}
		trigger={({ toggle }) => (
			<Button
				theme={ButtonTheme.IconNeutral}
				size={Size.SMALL}
				iconOnly
				type="button"
				onClick={toggle}
				aria-label={`Actions for ${name}`}
			>
				<Icon name={IconName.DotsVertical} className="h-6 w-6" />
			</Button>
		)}
	/>
);
