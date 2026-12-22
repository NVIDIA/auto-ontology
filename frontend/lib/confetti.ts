// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ConfettiParticle } from '@/types/confetti';

const DEFAULT_DURATION_MS = 7000;
const FADE_MS = 500;
const DEFAULT_PARTICLE_COUNT = 500;
// AO colors, read from the theme tokens at launch so the burst follows the chosen theme and mode.
const COLOR_TOKENS = [
	'--color-action',
	'--color-action-dark-hover',
	'--color-warning',
	'--color-error',
	'--color-obj-database',
	'--color-obj-dashboard',
	'--color-light',
];
const readColors = (): string[] => {
	const style = getComputedStyle(document.documentElement);
	return COLOR_TOKENS.map((token) => style.getPropertyValue(token).trim()).filter(
		(value) => value !== '',
	);
};

let active = false;

/**
 * Covers the whole screen with a layer of confetti (seven seconds by default), then
 * removes itself. Ignores clicks, so the page underneath stays usable, and does
 * nothing under `prefers-reduced-motion` or while a burst is already playing.
 */
export const launchConfetti = ({
	durationMs = DEFAULT_DURATION_MS,
	particleCount = DEFAULT_PARTICLE_COUNT,
}: { durationMs?: number; particleCount?: number } = {}): void => {
	if (typeof window === 'undefined' || active) return;
	if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
	active = true;

	const canvas = document.createElement('canvas');
	canvas.setAttribute('aria-hidden', 'true');
	canvas.className = 'pointer-events-none fixed inset-0 z-[9999] h-full w-full';
	const dpr = window.devicePixelRatio || 1;
	const width = window.innerWidth;
	const height = window.innerHeight;
	canvas.width = width * dpr;
	canvas.height = height * dpr;
	document.body.appendChild(canvas);

	const ctx = canvas.getContext('2d');
	if (!ctx) {
		canvas.remove();
		active = false;
		return;
	}
	ctx.scale(dpr, dpr);

	// Every piece has to be off the bottom before the burst ends: the slowest one
	// starts at the latest delay and still covers the screen in what is left.
	const colors = readColors();
	const seconds = durationMs / 1000;
	const maxDelay = seconds * 0.3;
	const minFallSpeed = (height + 60) / (seconds - maxDelay - FADE_MS / 1000);

	const particles: ConfettiParticle[] = Array.from({ length: particleCount }, () => ({
		x: Math.random() * width,
		y: -20 - Math.random() * 40,
		vx: (Math.random() - 0.5) * 120,
		vy: Math.max(120, minFallSpeed) + Math.random() * 220,
		size: 6 + Math.random() * 6,
		color: colors[Math.floor(Math.random() * colors.length)],
		rotation: Math.random() * Math.PI * 2,
		spin: (Math.random() - 0.5) * 10,
		wobble: Math.random() * Math.PI * 2,
		wobbleSpeed: 3 + Math.random() * 5,
		delay: Math.random() * maxDelay,
	}));

	const start = performance.now();
	let last = start;

	const frame = (now: number) => {
		const elapsed = now - start;
		const dt = Math.min((now - last) / 1000, 0.05);
		last = now;

		if (elapsed >= durationMs) {
			canvas.remove();
			active = false;
			return;
		}

		ctx.clearRect(0, 0, width, height);
		ctx.globalAlpha = elapsed > durationMs - FADE_MS ? (durationMs - elapsed) / FADE_MS : 1;

		for (const p of particles) {
			if (elapsed / 1000 < p.delay) continue;
			p.wobble += p.wobbleSpeed * dt;
			p.x += (p.vx + Math.sin(p.wobble) * 60) * dt;
			p.y += p.vy * dt;
			p.rotation += p.spin * dt;

			ctx.save();
			ctx.translate(p.x, p.y);
			ctx.rotate(p.rotation);
			ctx.fillStyle = p.color;
			// Squash on one axis so each piece flutters like paper.
			ctx.scale(1, Math.abs(Math.cos(p.wobble)) * 0.8 + 0.2);
			ctx.fillRect(-p.size / 2, -p.size / 4, p.size, p.size / 2);
			ctx.restore();
		}

		requestAnimationFrame(frame);
	};

	requestAnimationFrame(frame);
};
