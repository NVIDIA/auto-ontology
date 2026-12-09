// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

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

	// Sigma's default zoom factor (1.5x per click) feels too subtle for this
	// graph — use a steeper factor so a single click noticeably changes scale.
	const ZOOM_FACTOR = 2.5;

	const zoomIn = () => {
		if (controller == null) return;
		void controller.getCamera().animatedZoom({ duration: 200, factor: ZOOM_FACTOR });
	};

	const zoomOut = () => {
		if (controller == null) return;
		void controller.getCamera().animatedUnzoom({ duration: 200, factor: ZOOM_FACTOR });
	};

	const resetView = () => {
		if (controller == null) return;
		// Re-derives the graph's frozen extent from every node's current
		// position (see `resetExtent`'s own comment in `GraphCanvas.tsx`)
		// before fitting, so a node dragged past the last-frozen box —
		// which `refresh()` alone can't recover — comes back into frame too.
		controller.resetExtent();
		void controller.getCamera().animatedReset({ duration: 200 });
	};

	const buttonClass =
		'flex h-9 items-center justify-center rounded-lg bg-surface-default text-heading shadow-menu hover:bg-action-light-hover';

	return (
		<div className="flex items-center gap-2">
			<div className={`${buttonClass} gap-1 px-1`}>
				<button
					type="button"
					onClick={zoomOut}
					aria-label="Zoom out"
					className="flex h-6 w-6 items-center justify-center rounded text-base"
				>
					−
				</button>
				<span className="w-10 text-center text-xs font-semibold">
					{Math.round(zoom * 100)}%
				</span>
				<button
					type="button"
					onClick={zoomIn}
					aria-label="Zoom in"
					className="flex h-6 w-6 items-center justify-center rounded text-base"
				>
					+
				</button>
			</div>
			<button
				type="button"
				onClick={resetView}
				aria-label="Reset View to Initial Position"
				title="Reset View to Initial Position"
				className={`${buttonClass} w-9`}
			>
				<Icon name={IconName.MaximizeView} className="h-4 w-4" aria-hidden />
			</button>
		</div>
	);
};
