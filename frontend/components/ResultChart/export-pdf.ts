// SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** Controls that belong on screen only: the title-row actions and the data toggle. */
const SCREEN_ONLY = '[data-chart-screen-only]';

/**
 * Save one chart as a PDF through the browser's print dialog ("Save as PDF").
 * The chart is cloned into a hidden frame that carries the page's styles and
 * theme, so the theme colours and fonts it uses resolve there exactly as on
 * screen; the frame prints just the chart, with its buttons removed.
 */
export function printChartAsPdf(figure: HTMLElement, title: string): void {
	const frame = document.createElement('iframe');
	frame.setAttribute('aria-hidden', 'true');
	frame.style.cssText = 'position:fixed;right:0;bottom:0;width:0;height:0;border:0;';
	document.body.appendChild(frame);

	const doc = frame.contentDocument;
	const win = frame.contentWindow;
	if (!doc || !win) {
		frame.remove();
		return;
	}

	const clone = figure.cloneNode(true) as HTMLElement;
	clone.querySelectorAll(SCREEN_ONLY).forEach((node) => node.remove());
	clone.querySelectorAll('[role="tooltip"]').forEach((node) => node.remove());

	const head = [...document.head.querySelectorAll('link[rel="stylesheet"], style')]
		.map((node) => node.outerHTML)
		.join('');
	const root = document.documentElement;
	doc.open();
	doc.write(
		`<!DOCTYPE html><html class="${root.className}" ${[...root.attributes]
			.filter((a) => a.name.startsWith('data-'))
			.map((a) => `${a.name}="${a.value.replace(/"/g, '&quot;')}"`)
			.join(' ')}><head><meta charset="utf-8"><title></title>${head}` +
			`<style>@page{margin:16mm}body{margin:0;background:#fff}` +
			`.result-chart{box-shadow:none;margin:0}</style></head><body></body></html>`,
	);
	doc.close();
	doc.title = title;
	doc.body.appendChild(doc.importNode(clone, true));

	let printed = false;
	const print = () => {
		if (printed) return;
		printed = true;
		win.focus();
		win.print();
	};
	win.addEventListener('afterprint', () => frame.remove());
	// Stylesheets must be applied before the frame is printed.
	const pending = [...doc.querySelectorAll('link[rel="stylesheet"]')].filter(
		(link) => !(link as HTMLLinkElement).sheet,
	);
	if (pending.length === 0) {
		print();
	} else {
		let left = pending.length;
		const done = () => {
			left -= 1;
			if (left === 0) print();
		};
		pending.forEach((link) => {
			link.addEventListener('load', done);
			link.addEventListener('error', done);
		});
		window.setTimeout(print, 3000);
	}
}
