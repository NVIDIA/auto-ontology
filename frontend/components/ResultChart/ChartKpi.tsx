// SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { FC } from 'react';
import { kpiHeadline } from './scale';
import type { ChartKpi } from './types';

/** "Invoice_count" -> "invoice count": a column name read as words. */
const humanize = (label: string): string => label.replace(/_/g, ' ').trim().toLowerCase();

/** "fullname: Archer Lamble" -> "Archer Lamble": the value half of a "column: value" caption. */
const captionValue = (caption: string): string => caption.replace(/^[^:]{1,40}:\s+/, '');

/** Headline KPI tiles, shared by the full chart (above the plot) and the standalone card. */
export const KpiTiles: FC<{ kpis: ChartKpi[]; titledBy?: string; lead?: string }> = ({
	kpis,
	titledBy,
	lead,
}) =>
	kpis.length === 0 ? null : (
		<div className="result-chart-kpis">
			{kpis.map((kpi, i) => {
				// A long number reads as a short headline, with the exact figure kept beneath it.
				const headline = kpiHeadline(kpi.value, kpi.format);
				const sub = [headline.exact && `${headline.exact} exact`, kpi.sub]
					.filter(Boolean)
					.join(' · ');
				return (
					<div key={i} className={`result-chart-kpi tone-${kpi.tone ?? 'default'}`}>
						{i === 0 && lead && <span className="result-chart-kpi-lead">{lead}</span>}
						{lead ? (
							<>
								<span className="result-chart-kpi-v">{headline.text}</span>
								<span className="result-chart-kpi-k">{humanize(kpi.label)}</span>
							</>
						) : (
							<>
								{kpi.label !== titledBy && (
									<span className="result-chart-kpi-k">{kpi.label}</span>
								)}
								<span className="result-chart-kpi-v">{headline.text}</span>
							</>
						)}
						{sub && <span className="result-chart-kpi-s">{sub}</span>}
					</div>
				);
			})}
		</div>
	);

/**
 * A KPI-only card (tiles + caption, no plot) for a result that is not worth a
 * chart: a single value or a one-entity result. Keeps the headline visual
 * without a misleading bar.
 */
export const ChartKpiCard: FC<{ kpis: ChartKpi[]; title?: string; subtitle?: string }> = ({
	kpis,
	title: givenTitle,
	subtitle,
}) => {
	// The sentence that names the result is the card's title, top left like a chart's, and is
	// not repeated as a tile label.
	const title = givenTitle ?? (kpis.length === 1 ? kpis[0].label : undefined);
	// One value for one named thing reads top to bottom: the name, the number, what it counts.
	const lead = kpis.length === 1 && subtitle ? captionValue(subtitle) : undefined;
	return (
		<figure className="result-chart result-chart--kpi-only" aria-label={title ?? 'Result'}>
			{title && (
				<figcaption className="result-chart-head">
					<span className="result-chart-title">{title}</span>
					{subtitle && !lead && <span className="result-chart-sub">{subtitle}</span>}
				</figcaption>
			)}
			<KpiTiles kpis={kpis} titledBy={title} lead={lead} />
		</figure>
	);
};
