// SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Hint } from '@/common/Hint';
import type { FC } from 'react';
import { Button } from '@/common/Button';
import { ButtonTheme, Size } from '@/enums/button';
import { downloadCsv } from './export-csv';
import { printChartAsPdf } from './export-pdf';
import type { ChartSpec } from './types';
import { Icon, IconName } from '@/common/icons';

/** Export the chart's rows as CSV; sits on the title row. */
export const CsvButton: FC<{ spec: ChartSpec }> = ({ spec }) => (
	<Hint text="Download the Chart Data as CSV">
		<Button
			theme={ButtonTheme.SecondaryClear}
			size={Size.REGULAR}
			iconPosition="left"
			onClick={() => downloadCsv(spec)}
		>
			<Icon name={IconName.Download} className="h-6 w-6" />
			CSV
		</Button>
	</Hint>
);

/** Save the chart as a PDF through the print dialog. */
export const PdfButton: FC<{ spec: ChartSpec; getFigure: () => HTMLElement | null }> = ({
	spec,
	getFigure,
}) => (
	<Hint text="Download the Chart as PDF">
		<Button
			theme={ButtonTheme.SecondaryClear}
			size={Size.REGULAR}
			iconPosition="left"
			onClick={() => {
				const figure = getFigure();
				if (figure) printChartAsPdf(figure, spec.title);
			}}
		>
			<Icon name={IconName.Pdf} className="h-6 w-6" />
			PDF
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
