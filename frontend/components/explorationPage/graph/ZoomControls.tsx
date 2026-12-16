// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Hint } from '@/common/Hint';
import { useEffect, useState } from 'react';
import type { GraphController } from '@/components/explorationPage/graph/GraphCanvas';
import { Icon, IconName } from '@/common/icons';

type ZoomControlsProps = {
	controller: GraphController | null;
};

export const ZoomControls = ({ controller }: ZoomControlsProps) => {
	const [zoom, setZoom] = useState(1);

	useEffect(() => {
		if (controller == null) return undefined;

		const camera = controller.getCamera();
		const updateZoom = () => setZoom(1 / camera.ratio);
		updateZoom();
		camera.on('updated', updateZoom);
		return () => {
			camera.off('updated', updateZoom);
		};
	}, [controller]);

	// Each click moves the zoom by 10 percentage points (100% -> 110% / 90%),
	// snapping to the nearest 10 first so repeated clicks land on round values.
	const ZOOM_STEP_PERCENT = 10;
	const stepZoom = (direction: 1 | -1) => {
		if (controller == null) return;
		const camera = controller.getCamera();
		const percent = Math.round((1 / camera.ratio) * 100);
		const nextPercent = Math.max(
			ZOOM_STEP_PERCENT,
			Math.round(percent / ZOOM_STEP_PERCENT) * ZOOM_STEP_PERCENT +
				direction * ZOOM_STEP_PERCENT,
		);
		void camera.animate({ ratio: 100 / nextPercent }, { duration: 200 });
	};

	const zoomIn = () => stepZoom(1);
	const zoomOut = () => stepZoom(-1);

	const resetView = () => {
		if (controller == null) return;
		// Re-derives the graph's frozen extent from every node's current
		// position (see `resetExtent`'s own comment in `GraphCanvas.tsx`)
		// before fitting, so a node dragged past the last-frozen box —
		// which `refresh()` alone can't recover — comes back into frame too.
		controller.resetExtent();
		void controller.getCamera().animatedReset({ duration: 200 });
	};

	// Figma "(IX) Exploration / Panel / Navigation": white 8px-padded panel, 24px icons.
	const panelClass =
		'flex h-10 items-center justify-center rounded-lg bg-surface-default text-body shadow-menu';
	const stepClass =
		'relative flex h-6 w-6 items-center justify-center rounded border border-transparent transition-colors hover:border-action-selected hover:bg-action-light-hover hover:text-action-text';

	return (
		<div className="flex items-center gap-2">
			<div className={`${panelClass} gap-1 px-2`}>
				<button type="button" onClick={zoomOut} aria-label="Zoom out" className={stepClass}>
					<span className="h-px w-[13px] rounded-[1px] bg-current" aria-hidden />
				</button>
				<span className="w-8 text-center text-xs">{Math.round(zoom * 100)}%</span>
				<button type="button" onClick={zoomIn} aria-label="Zoom in" className={stepClass}>
					<span className="h-px w-[13px] rounded-[1px] bg-current" aria-hidden />
					<span className="absolute h-[13px] w-px rounded-[1px] bg-current" aria-hidden />
				</button>
			</div>
			<Hint text="Reset View to Initial Position">
				<button
					type="button"
					onClick={resetView}
					aria-label="Reset View to Initial Position"
					className={`${panelClass} w-10 border border-transparent transition-colors hover:border-action-selected hover:bg-action-light-hover hover:text-action-text`}
				>
					{/* Zoomed out there is more to take in, so the icon says "maximize"; zoomed in, "minimize". */}
					<Icon
						name={zoom < 1 ? IconName.MaximizeView : IconName.MinimizeView}
						className="h-6 w-6"
						aria-hidden
					/>
				</button>
			</Hint>
		</div>
	);
};
