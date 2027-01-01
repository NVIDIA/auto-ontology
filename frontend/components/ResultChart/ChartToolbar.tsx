// SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Hint } from '@/common/Hint';
import type { FC } from 'react';
import { Button } from '@/common/Button';
import { PopoverMenu } from '@/common/PopoverMenu';
import { ButtonTheme, Size } from '@/enums/button';
import { downloadCsv } from './export-csv';
import { printChartAsPdf } from './export-pdf';
import type { ChartSpec } from './types';
import { Icon, IconName } from '@/common/icons';

/** One Export button on the title row that offers the chart as a PDF or its rows as CSV. */
export const ExportMenu: FC<{ spec: ChartSpec; getFigure: () => HTMLElement | null }> = ({
	spec,
	getFigure,
}) => (
	<PopoverMenu
		items={[
			{
				label: 'PDF',
				icon: <Icon name={IconName.Pdf} className="h-5 w-5" />,
				// The PDF is the browser's print dialog on the chart card.
				onClick: () => {
					const figure = getFigure();
					if (figure) printChartAsPdf(figure, spec.title);
				},
			},
			{
				label: 'CSV',
				icon: <Icon name={IconName.Download} className="h-5 w-5" />,
				onClick: () => downloadCsv(spec),
			},
		]}
		trigger={({ open, toggle }) => (
			<Hint text="Download the chart as PDF or CSV">
				<Button
					theme={ButtonTheme.SecondaryClear}
					size={Size.REGULAR}
					iconPosition="right"
					aria-haspopup="menu"
					aria-expanded={open}
					onClick={toggle}
				>
					Export
					<Icon name={IconName.ChevronDown} className="h-6 w-6" />
				</Button>
			</Hint>
		)}
	/>
);

/** Zoom the value axis in on the data, or put the whole chart back after zooming. */
export const ZoomControls: FC<{
	zoomed: boolean;
	onFit: () => void;
	onReset: () => void;
}> = ({ zoomed, onFit, onReset }) =>
	zoomed ? (
		<Button theme={ButtonTheme.SecondaryClear} size={Size.REGULAR} onClick={onReset}>
			Reset zoom
		</Button>
	) : (
		<Hint text="Close in on the values. Or drag across the chart to zoom into a range.">
			<Button theme={ButtonTheme.SecondaryClear} size={Size.REGULAR} onClick={onFit}>
				Fit to data
			</Button>
		</Hint>
	);

/** Reveal or hide the underlying rows under the chart. */
export const ChartToolbar: FC<{
	dataOpen: boolean;
	dataId: string;
	onToggleData: () => void;
}> = ({ dataOpen, dataId, onToggleData }) => (
	<div className="result-chart-toolbar" data-chart-screen-only>
		<Button
			theme={ButtonTheme.Minimal}
			size={Size.SMALL}
			iconPosition="right"
			aria-expanded={dataOpen}
			aria-controls={dataOpen ? dataId : undefined}
			onClick={onToggleData}
		>
			{dataOpen ? 'Hide Data' : 'Show Data'}
			<Icon
				name={dataOpen ? IconName.ChevronDown : IconName.ChevronRight}
				className="h-6 w-6"
			/>
		</Button>
	</div>
);
