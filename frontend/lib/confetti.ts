// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const DURATION_MS = 6000;
const FADE_MS = 500;
const PARTICLE_COUNT = 220;
const COLORS = ['#76b900', '#8ad21a', '#f9c846', '#ff6b6b', '#4dabf7', '#b197fc', '#ffffff'];

type Particle = {
	x: number;
	y: number;
	vx: number;
	vy: number;
	size: number;
	color: string;
	rotation: number;
	spin: number;
	wobble: number;
	wobbleSpeed: number;
	/** Seconds after launch before this piece enters, so the rain is staggered. */
	delay: number;
};

let active = false;

/**
 * Covers the whole screen with a layer of confetti for six seconds, then
 * removes itself. Ignores clicks, so the page underneath stays usable, and does
 * nothing under `prefers-reduced-motion` or while a burst is already playing.
 */
export const launchConfetti = (): void => {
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

	const particles: Particle[] = Array.from({ length: PARTICLE_COUNT }, () => ({
		x: Math.random() * width,
		y: -20 - Math.random() * 40,
		vx: (Math.random() - 0.5) * 120,
		vy: 120 + Math.random() * 220,
		size: 6 + Math.random() * 6,
		color: COLORS[Math.floor(Math.random() * COLORS.length)],
		rotation: Math.random() * Math.PI * 2,
		spin: (Math.random() - 0.5) * 10,
		wobble: Math.random() * Math.PI * 2,
		wobbleSpeed: 3 + Math.random() * 5,
		delay: Math.random() * 2.5,
	}));

	const start = performance.now();
	let last = start;

	const frame = (now: number) => {
		const elapsed = now - start;
		const dt = Math.min((now - last) / 1000, 0.05);
		last = now;

		if (elapsed >= DURATION_MS) {
			canvas.remove();
			active = false;
			return;
		}

		ctx.clearRect(0, 0, width, height);
		ctx.globalAlpha = elapsed > DURATION_MS - FADE_MS ? (DURATION_MS - elapsed) / FADE_MS : 1;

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
