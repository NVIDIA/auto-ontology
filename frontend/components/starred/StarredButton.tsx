// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useState } from 'react';
import { Button } from '@/common/Button';
import { Hint } from '@/common/Hint';
import { Icon, IconName } from '@/common/icons';
import { Toast } from '@/common/Toast';
import { StarredPanel } from '@/components/starred/StarredPanel';
import { ButtonTheme, Size } from '@/enums/button';
import { ToastVariant } from '@/enums/toast';
import { useStarredEvent } from '@/lib/starred';

/** The top bar's star: opens the Starred panel, and confirms a new star with a toast. */
export const StarredButton = () => {
	const [open, setOpen] = useState(false);
	const event = useStarredEvent();
	const [dismissed, setDismissed] = useState(0);
	const toastOpen = event?.kind === 'added' && event.nonce !== dismissed;

	// A click outside the panel and its button closes it.
	useEffect(() => {
		if (!open) return;
		const onPointerDown = (e: PointerEvent) => {
			const target = e.target as Element | null;
			if (target?.closest('[data-starred-root]') == null) setOpen(false);
		};
		document.addEventListener('pointerdown', onPointerDown);
		return () => document.removeEventListener('pointerdown', onPointerDown);
	}, [open]);

	return (
		<div data-starred-root className="contents">
			<Hint text="Starred">
				<Button
					theme={ButtonTheme.Icon}
					size={Size.REGULAR}
					iconOnly
					onClick={() => setOpen(!open)}
					aria-label="Starred"
					aria-expanded={open}
				>
					<Icon
						name={open ? IconName.StarFilled : IconName.Star}
						className={`h-6 w-6 ${open ? 'text-action-text' : ''}`}
						aria-hidden
					/>
				</Button>
			</Hint>
			{open ? <StarredPanel onClose={() => setOpen(false)} /> : null}
			<Toast
				open={toastOpen}
				variant={ToastVariant.Success}
				message="Successfully added to your Starred!"
				onClose={() => setDismissed(event?.nonce ?? 0)}
			/>
		</div>
	);
};
