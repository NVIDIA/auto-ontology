// SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * ResultChart renders an agent-authored {@link ChartSpec} as an interactive SVG.
 * The agent chooses the type, encodings, data and formatting; this component owns
 * the look, the scaling and the safe axis defaults, plus the show-data/export
 * toolbar and hover tooltips. Per-type geometry lives in `renderers/`; this shell
 * only maps the emitted primitive marks to SVG and wires interaction.
 */

'use client';

import {
	type FC,
	type MouseEvent,
	type ReactNode,
	useEffect,
	useId,
	useMemo,
	useRef,
	useState,
} from 'react';
import { CHART_WIDTH, PAD, PAD_B_HORIZONTAL, chartHeight, plotBox } from './geometry';
import { GAIN, LOSS, seriesColor } from './palette';
import { toNumber } from './parse';
import { computeDomain, formatValue } from './scale';
import { RENDERERS, type Mark } from './renderers';
import { formatCategories } from './renderers/axis';
import { ChartToolbar, CsvButton, PdfButton } from './ChartToolbar';
import { ChartDataTable } from './ChartDataTable';
import { KpiTiles } from './ChartKpi';
import type { ChartSpec } from './types';

/**
 * CSS class per text-mark variant. Typed as a full record so a new variant
 * fails to compile until it has a styled class: an unstyled SVG label falls
 * back to a black fill and disappears in dark mode.
 */
const TEXT_CLASS: Record<Extract<Mark, { kind: 'text' }>['variant'], string> = {
	tick: 'result-chart-tick',
	cat: 'result-chart-catlabel',
	value: 'result-chart-vallabel',
	unit: 'result-chart-unit',
};

interface Tooltip {
	text: string;
	x: number;
	y: number;
}

export const ResultChart: FC<{ spec: ChartSpec }> = ({ spec }) => {
	// The drawing is as wide as its card, so it fills the widget without magnifying text or bars.
	const wrapRef = useRef<HTMLDivElement>(null);
	const [width, setWidth] = useState(CHART_WIDTH);
	useEffect(() => {
		const el = wrapRef.current;
		if (!el) return;
		// The card's content box (its padding and border excluded) is what the drawing fills.
		const measure = () => {
			const style = getComputedStyle(el);
			const inner =
				el.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
			if (inner >= 280) setWidth(Math.round(inner));
		};
		measure();
		const ro = new ResizeObserver(measure);
		ro.observe(el);
		return () => ro.disconnect();
	}, []);

	const layout = useMemo(() => {
		const fmt = spec.y?.format ?? 'number';
		const colors = spec.series.map((s, i) => seriesColor(s.color, i));
		const values = spec.series.flatMap((s) =>
			spec.data.map((row) => toNumber(row[s.key])).filter((v): v is number => v != null),
		);
		const { min, max } = computeDomain(
			values,
			fmt === 'percent',
			spec.type === 'line' || spec.type === 'area',
		);
		const height = chartHeight(spec);
		const horizontal = spec.type === 'hbar' || spec.type === 'delta';
		const rawCategories = spec.data.map((row) => String(row[spec.x.key] ?? ''));

		let box = plotBox(height, PAD.l, PAD.r, PAD.b, width);
		if (spec.type === 'bar') {
			// Category names are drawn slanted (-50 degrees) and cut to 16 characters, or 10
			// when there are more than 6 bars; dates are never cut. Leave the room they hang
			// down into, so they don't run over the "Show Data" link below the chart.
			const limit = spec.data.length <= 6 ? 16 : 10;
			const longest = Math.max(
				0,
				...formatCategories(rawCategories, true).map((cat, i) =>
					cat === rawCategories[i] ? Math.min(limit, cat.length) : cat.length,
				),
			);
			box = plotBox(
				height,
				PAD.l,
				PAD.r,
				Math.max(PAD.b, Math.round(28 + longest * 4.9)),
				width,
			);
		}
		if (horizontal) {
			const firstValues = spec.data
				.map((row) => toNumber(row[spec.series[0].key]))
				.filter((v): v is number => v != null);
			const labelChars = Math.max(0, ...firstValues.map((v) => formatValue(v, fmt).length));
			// Category names are cut to 22 characters in the middle: leave room for the longest.
			const longestCat = Math.min(
				22,
				Math.max(0, ...formatCategories(rawCategories).map((cat) => cat.length)),
			);
			box = plotBox(
				height,
				Math.max(132, Math.round(longestCat * 7 + 20)),
				Math.min(96, Math.max(40, labelChars * 7 + 16)),
				PAD_B_HORIZONTAL,
				width,
			);
		}

		const marks = RENDERERS[spec.type]({ spec, box, min, max, colors, fmt });
		return { colors, height, marks };
	}, [spec, width]);

	// The series under the pointer (a legend entry or a point on its line): the rest fade back.
	const [activeSeries, setActiveSeries] = useState<number | null>(null);
	const [tooltip, setTooltip] = useState<Tooltip | null>(null);
	const [dataOpen, setDataOpen] = useState(false);
	const dataId = useId();
	const gradPrefix = `rc${dataId.replace(/:/g, '')}`;

	const tipHandlers = (text: string) => ({
		onMouseMove: (e: MouseEvent) => {
			const rect = wrapRef.current?.getBoundingClientRect();
			setTooltip({ text, x: e.clientX - (rect?.left ?? 0), y: e.clientY - (rect?.top ?? 0) });
		},
		onMouseLeave: () => setTooltip(null),
	});

	const actions = (
		<div className="flex shrink-0 items-center gap-2" data-chart-screen-only>
			<PdfButton spec={spec} getFigure={() => wrapRef.current} />
			<CsvButton spec={spec} />
		</div>
	);

	const showYLabel =
		Boolean(spec.y?.label) &&
		(spec.type === 'bar' || spec.type === 'line' || spec.type === 'area');
	const showLegend = spec.series.length > 1 && spec.type !== 'delta';

	return (
		<figure
			ref={wrapRef}
			className="result-chart"
			aria-label={`${spec.type} chart: ${spec.title}`}
		>
			<figcaption className="result-chart-head">
				<div className="result-chart-heading">
					<span className="result-chart-title">{spec.title}</span>
					{spec.subtitle && <span className="result-chart-sub">{spec.subtitle}</span>}
				</div>
				{showYLabel && <span className="result-chart-yunit">({spec.y?.label})</span>}
				{actions}
			</figcaption>
			{spec.kpis && <KpiTiles kpis={spec.kpis} />}
			<svg
				viewBox={`0 0 ${width} ${layout.height}`}
				preserveAspectRatio="xMidYMid meet"
				role="img"
				aria-label={`${spec.type} chart: ${spec.title}`}
				data-multi={spec.series.length > 2 ? '' : undefined}
				className="result-chart-svg block w-full max-w-none"
			>
				<defs>
					{layout.marks.map((mark, i) => {
						if (mark.kind !== 'path') return null;
						const { split } = mark;
						if (split && mark.variant === 'line') {
							// A hard color change at zero: green above it, red below.
							return (
								<linearGradient
									key={i}
									id={`${gradPrefix}-line-${i}`}
									gradientUnits="userSpaceOnUse"
									x1="0"
									y1={split.zeroY}
									x2="0"
									y2={split.zeroY + 0.01}
								>
									<stop offset="0" stopColor={GAIN} />
									<stop offset="1" stopColor={LOSS} />
								</linearGradient>
							);
						}
						if (split) {
							// The fill is strongest at the data's highest and lowest points and fades to
							// nothing at zero, green above it and red below. The stops sit along the area's
							// own height, where zero falls.
							const zero =
								split.bottom > split.top
									? (split.zeroY - split.top) / (split.bottom - split.top)
									: 0.5;
							return (
								<linearGradient
									key={i}
									id={`${gradPrefix}-area-${i}`}
									// The series' own top and bottom, shared by every path of it, so a gap
									// that splits the area never moves zero within a path.
									gradientUnits="userSpaceOnUse"
									x1="0"
									y1={split.top}
									x2="0"
									y2={split.bottom}
								>
									<stop offset="0" stopColor={GAIN} stopOpacity={0.6} />
									<stop offset={zero} stopColor={GAIN} stopOpacity={0} />
									<stop offset={zero} stopColor={LOSS} stopOpacity={0} />
									<stop offset="1" stopColor={LOSS} stopOpacity={0.6} />
								</linearGradient>
							);
						}
						return mark.variant === 'area' ? (
							<linearGradient
								key={i}
								id={`${gradPrefix}-area-${i}`}
								x1="0"
								y1="0"
								x2="0"
								y2="1"
							>
								<stop offset="0%" stopColor={mark.color} stopOpacity={0.6} />
								<stop offset="100%" stopColor={mark.color} stopOpacity={0} />
							</linearGradient>
						) : null;
					})}
				</defs>
				{layout.marks.map((mark, i) =>
					renderMark(mark, i, tipHandlers, gradPrefix, activeSeries, setActiveSeries),
				)}
			</svg>
			{showLegend && (
				<div className="result-chart-legend">
					{spec.series.map((series, i) => (
						<span
							key={i}
							onMouseEnter={() => setActiveSeries(i)}
							onMouseLeave={() => setActiveSeries(null)}
							className={`transition-opacity ${
								activeSeries !== null && activeSeries !== i ? 'opacity-30' : ''
							}`}
						>
							<i style={{ background: layout.colors[i] }} />
							{series.label ?? series.key}
						</span>
					))}
				</div>
			)}
			<ChartToolbar
				dataOpen={dataOpen}
				dataId={dataId}
				onToggleData={() => setDataOpen((open) => !open)}
			/>
			{dataOpen && <ChartDataTable spec={spec} id={dataId} />}
			{tooltip && (
				<div
					role="tooltip"
					className="result-chart-tooltip pointer-events-none absolute z-10"
					style={{
						left: tooltip.x,
						top: tooltip.y,
						transform: 'translate(-50%, calc(-100% - 12px))',
					}}
				>
					{tooltip.text}
				</div>
			)}
		</figure>
	);
};

function renderMark(
	mark: Mark,
	key: number,
	tipHandlers: (text: string) => {
		onMouseMove: (e: MouseEvent) => void;
		onMouseLeave: () => void;
	},
	gradPrefix: string,
	activeSeries: number | null,
	setActiveSeries: (series: number | null) => void,
): ReactNode {
	const faded =
		activeSeries !== null &&
		'series' in mark &&
		mark.series !== undefined &&
		mark.series !== activeSeries
			? ' opacity-30'
			: '';
	const focus = (series?: number) => ({
		onMouseEnter: () => setActiveSeries(series ?? null),
		onMouseLeave: () => setActiveSeries(null),
	});
	switch (mark.kind) {
		case 'gridline':
			return (
				<line
					key={key}
					x1={mark.x1}
					y1={mark.y1}
					x2={mark.x2}
					y2={mark.y2}
					className="result-chart-gridline"
				/>
			);
		case 'rect':
			return (
				<rect
					key={key}
					x={mark.x}
					y={mark.y}
					width={mark.width}
					height={mark.height}
					rx={0}
					fill={mark.color}
					className={`result-chart-bar transition-opacity${faded}`}
					{...tipHandlers(mark.tip)}
				>
					<title>{mark.tip}</title>
				</rect>
			);
		case 'path': {
			const { split } = mark;
			if (mark.variant === 'area') {
				return (
					<path
						key={key}
						d={mark.d}
						fill={`url(#${gradPrefix}-area-${key})`}
						className={`result-chart-area transition-opacity${faded}`}
					/>
				);
			}
			return (
				<path
					key={key}
					d={mark.d}
					fill="none"
					stroke={split ? `url(#${gradPrefix}-line-${key})` : mark.color}
					strokeWidth={2}
					strokeLinejoin="round"
					strokeLinecap="round"
					className={`result-chart-line transition-opacity${faded}`}
				/>
			);
		}
		case 'dot':
			return (
				<circle
					key={key}
					cx={mark.cx}
					cy={mark.cy}
					r={3}
					fill={mark.color}
					className="result-chart-dot"
					{...tipHandlers(mark.tip)}
					{...focus(mark.series)}
				>
					<title>{mark.tip}</title>
				</circle>
			);
		case 'text':
			return (
				<text
					key={key}
					x={mark.x}
					y={mark.y}
					textAnchor={mark.anchor}
					transform={
						mark.rotate ? `rotate(${mark.rotate} ${mark.x} ${mark.y})` : undefined
					}
					className={TEXT_CLASS[mark.variant]}
				>
					{mark.text}
				</text>
			);
	}
}
