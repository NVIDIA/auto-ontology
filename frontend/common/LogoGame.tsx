// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useCallback, useEffect, useRef } from 'react';
import { createPortal } from 'react-dom';
import type { LogoGameProps, TowerBlock, TowerDebris } from '@/types/logoGame';

/** Largest pixels per unit (smaller screens scale down), and the isometric projection of one unit along each floor axis. */
const MAX_UNIT = 44;
/** The play area the X is anchored to (it shrinks on small screens). */
const AREA_WIDTH = 400;
const AREA_HEIGHT = 520;
/** The close button's size and the gap kept between it and the score. */
const CLOSE_SIZE = 48;
const CLOSE_GAP = 8;
const ISO_X = 0.866;
const ISO_Y = 0.5;
const START_SIZE = 3;
/** How far either side of the tower the sliding block travels. */
const TRAVEL = 4.5;
/** A drop this close to the block below snaps into place and keeps the full size. */
const PERFECT_TOLERANCE = 0.15;
const GRAVITY = 24;
const DEBRIS_LIFE_S = 1.4;

/** Reads a theme color token, so the tower follows light, dark and the accent themes. */
const token = (name: string) =>
	getComputedStyle(document.documentElement).getPropertyValue(name).trim();

const newGame = (palette: string[]) => {
	const base: TowerBlock = {
		x: 0,
		z: 0,
		w: START_SIZE,
		d: START_SIZE,
		level: 0,
		color: palette[0],
	};
	return {
		stack: [base],
		debris: [] as TowerDebris[],
		// Position of the sliding block along its axis, relative to the block below.
		offset: -TRAVEL,
		direction: 1,
		cameraY: 0,
		over: false,
	};
};

/** Colors ping-pong through the action palette so neighbouring levels shade into each other. */
const levelColor = (palette: string[], level: number) => {
	const cycle = (palette.length - 1) * 2;
	const i = level % cycle;
	return palette[i < palette.length ? i : cycle - i];
};

/**
 * A hidden Tower Blocks game, opened by clicking the logo repeatedly: a block
 * slides over the tower, and each click drops it. Whatever overhangs is sliced
 * off, so the tower narrows until a drop misses. It is a layer on top of the
 * whole app, drawn in the theme's action colors, and Esc closes it.
 */
export const LogoGame = ({ onClose, returnFocusRef }: LogoGameProps) => {
	const canvasRef = useRef<HTMLCanvasElement>(null);
	const paletteRef = useRef<string[]>([]);
	const game = useRef<ReturnType<typeof newGame> | null>(null);
	const dropRef = useRef<() => void>(() => {});
	const dialogRef = useRef<HTMLDivElement>(null);
	const closeRef = useRef<HTMLButtonElement>(null);

	const restart = useCallback(() => {
		game.current = newGame(paletteRef.current);
	}, []);

	useEffect(() => {
		// Take focus into the dialog, and hand it back on close. Some browsers
		// (Safari) don't focus a button on click, so the opener is passed in.
		const opener = returnFocusRef?.current ?? document.activeElement;
		dialogRef.current?.focus();
		return () => {
			if (opener instanceof HTMLElement) opener.focus();
		};
	}, [returnFocusRef]);

	useEffect(() => {
		const onKeyDown = (event: KeyboardEvent) => {
			if (event.key === 'Escape') {
				event.preventDefault();
				event.stopPropagation();
				onClose();
				return;
			}
			// The only control is the close button: keep Tab inside the dialog.
			if (event.key === 'Tab') {
				event.preventDefault();
				closeRef.current?.focus();
				return;
			}
			// Let the close button keep its own Enter and Space activation.
			if (event.target === closeRef.current && event.key !== 'ArrowDown') return;
			if (event.key === ' ' || event.key === 'Enter' || event.key === 'ArrowDown') {
				event.preventDefault();
				// A held key would otherwise restart and drop in one go.
				if (!event.repeat) dropRef.current();
			}
		};
		// Capture, so Esc closes the game before anything underneath handles it.
		window.addEventListener('keydown', onKeyDown, true);
		return () => window.removeEventListener('keydown', onKeyDown, true);
	}, [onClose]);

	useEffect(() => {
		const canvas = canvasRef.current;
		const ctx = canvas?.getContext('2d');
		if (!canvas || !ctx) return;
		// The canvas covers the whole screen, so the sliding block is never clipped.
		let width = 0;
		let height = 0;
		let unit = MAX_UNIT;
		const resize = () => {
			const dpr = window.devicePixelRatio || 1;
			width = window.innerWidth;
			height = window.innerHeight;
			// Wide enough that the block, at either end of its slide, stays on screen.
			unit = Math.max(16, Math.min(MAX_UNIT, width / 14, height / 12));
			canvas.width = width * dpr;
			canvas.height = height * dpr;
			ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
		};
		resize();
		window.addEventListener('resize', resize);

		const palette = [
			token('--color-action'),
			token('--color-action-dark-hover'),
			token('--color-action-fill'),
			token('--color-action-fill-hover'),
		];
		paletteRef.current = palette;
		game.current = newGame(palette);

		const textColor = token('--color-light');

		const project = (x: number, z: number, elevation: number, cameraY: number) => ({
			x: width / 2 + (x - z) * ISO_X * unit,
			y: height * 0.68 + (x + z) * ISO_Y * unit - elevation * unit + cameraY * unit,
		});

		const drawBox = (block: TowerBlock, base: number, cameraY: number, alpha = 1) => {
			const { x, z, w, d, color } = block;
			const x0 = x - w / 2;
			const x1 = x + w / 2;
			const z0 = z - d / 2;
			const z1 = z + d / 2;
			const top = base + 1;
			const quad = (points: [number, number, number][], shade: number) => {
				ctx.beginPath();
				points.forEach(([px, pz, ph], index) => {
					const p = project(px, pz, ph, cameraY);
					if (index === 0) ctx.moveTo(p.x, p.y);
					else ctx.lineTo(p.x, p.y);
				});
				ctx.closePath();
				ctx.globalAlpha = alpha;
				ctx.fillStyle = color;
				ctx.fill();
				if (shade > 0) {
					ctx.fillStyle = `rgba(0, 0, 0, ${shade})`;
					ctx.fill();
				}
			};
			// Left face (nearest z), right face (nearest x), then the top.
			quad(
				[
					[x0, z1, top],
					[x1, z1, top],
					[x1, z1, base],
					[x0, z1, base],
				],
				0.18,
			);
			quad(
				[
					[x1, z0, top],
					[x1, z1, top],
					[x1, z1, base],
					[x1, z0, base],
				],
				0.34,
			);
			quad(
				[
					[x0, z0, top],
					[x1, z0, top],
					[x1, z1, top],
					[x0, z1, top],
				],
				0,
			);
			ctx.globalAlpha = 1;
		};

		/** The sliding block moves along x on even levels and along z on odd ones. */
		const sliding = (state: NonNullable<typeof game.current>): TowerBlock => {
			const below = state.stack[state.stack.length - 1];
			const alongX = below.level % 2 === 0;
			return {
				x: alongX ? below.x + state.offset : below.x,
				z: alongX ? below.z : below.z + state.offset,
				w: below.w,
				d: below.d,
				level: below.level + 1,
				color: levelColor(palette, below.level + 1),
			};
		};

		dropRef.current = () => {
			const state = game.current;
			if (!state) return;
			if (state.over) {
				restart();
				return;
			}
			const below = state.stack[state.stack.length - 1];
			const alongX = below.level % 2 === 0;
			const size = alongX ? below.w : below.d;
			const offset = state.offset;
			const block = sliding(state);

			if (Math.abs(offset) >= size) {
				// A complete miss: the whole block falls away and the game ends.
				state.debris.push({ ...block, height: block.level, velocity: 0, age: 0 });
				state.over = true;
				return;
			}

			if (Math.abs(offset) <= PERFECT_TOLERANCE) {
				state.stack.push({
					...block,
					x: below.x,
					z: below.z,
				});
			} else {
				const kept = size - Math.abs(offset);
				const keptCentre = offset / 2;
				const cutCentre = Math.sign(offset) * (size / 2 + Math.abs(offset) / 2);
				const place = (centre: number, length: number): TowerBlock => ({
					...block,
					x: alongX ? below.x + centre : below.x,
					z: alongX ? below.z : below.z + centre,
					w: alongX ? length : below.w,
					d: alongX ? below.d : length,
				});
				state.stack.push(place(keptCentre, kept));
				state.debris.push({
					...place(cutCentre, Math.abs(offset)),
					height: block.level,
					velocity: 0,
					age: 0,
				});
			}
			// Restart the slide from the far side, a touch faster each level.
			state.offset = -TRAVEL;
			state.direction = 1;
		};

		let frame = 0;
		let last = performance.now();
		const loop = (now: number) => {
			const state = game.current;
			const dt = Math.min((now - last) / 1000, 0.05);
			last = now;
			if (state) {
				if (!state.over) {
					const speed = Math.min(3 + state.stack.length * 0.12, 8);
					state.offset += state.direction * speed * dt;
					if (state.offset > TRAVEL) {
						state.offset = TRAVEL;
						state.direction = -1;
					} else if (state.offset < -TRAVEL) {
						state.offset = -TRAVEL;
						state.direction = 1;
					}
				}
				// Ease the camera up as the tower grows.
				const targetY = Math.max(0, state.stack.length - 5);
				state.cameraY += (targetY - state.cameraY) * Math.min(1, dt * 4);
				for (const piece of state.debris) {
					piece.velocity += GRAVITY * dt;
					piece.height -= piece.velocity * dt;
					piece.age += dt;
				}
				state.debris = state.debris.filter((piece) => piece.age < DEBRIS_LIFE_S);

				// No backdrop of its own: the tower floats over the dimmed app.
				ctx.clearRect(0, 0, width, height);
				for (const block of state.stack) {
					drawBox(block, block.level - 1, state.cameraY);
				}
				if (!state.over) {
					const block = sliding(state);
					drawBox(block, block.level - 1, state.cameraY);
				}
				for (const piece of state.debris) {
					drawBox(piece, piece.height - 1, state.cameraY, 1 - piece.age / DEBRIS_LIFE_S);
				}
				// Text only exists once the game has ended, and is drawn from the same
				// state the game runs on, so it can never linger into a new round.
				if (state.over) {
					// On the X's row, just to its left.
					const right =
						(width + Math.min(AREA_WIDTH, width)) / 2 - CLOSE_SIZE - CLOSE_GAP;
					const middle = (height - Math.min(AREA_HEIGHT, height)) / 2 + CLOSE_SIZE / 2;
					ctx.fillStyle = textColor;
					ctx.textAlign = 'right';
					ctx.textBaseline = 'middle';
					ctx.font = '600 20px system-ui, sans-serif';
					ctx.fillText(`Game over · ${state.stack.length - 1}`, right, middle);
				}
			}
			frame = requestAnimationFrame(loop);
		};
		frame = requestAnimationFrame(loop);
		return () => {
			cancelAnimationFrame(frame);
			window.removeEventListener('resize', resize);
		};
	}, [restart]);

	return createPortal(
		<div
			ref={dialogRef}
			role="dialog"
			aria-modal="true"
			aria-label="Tower Blocks"
			tabIndex={-1}
			className="fixed inset-0 z-[10000] bg-surface-popup outline-none"
		>
			{/* A canvas has no keyboard role of its own: Space and Enter drive the game from the window. */}
			<canvas
				ref={canvasRef}
				onPointerDown={() => dropRef.current()}
				className="absolute inset-0 block h-full w-full cursor-pointer touch-none"
			/>
			{/* The X sits at the top-right of the play area, not the screen corner. */}
			<div className="pointer-events-none absolute top-1/2 left-1/2 h-[min(520px,100%)] w-[min(400px,100%)] -translate-x-1/2 -translate-y-1/2">
				<button
					ref={closeRef}
					type="button"
					onClick={onClose}
					aria-label="Close game"
					className="pointer-events-auto absolute top-0 right-0 flex size-12 cursor-pointer items-center justify-center rounded-full text-light transition-colors hover:bg-action-light-hover hover:text-action-text"
				>
					<svg
						viewBox="0 0 24 24"
						className="size-6"
						fill="none"
						stroke="currentColor"
						strokeWidth={4}
						strokeLinecap="round"
						aria-hidden
					>
						<path d="M2 2 22 22M22 2 2 22" />
					</svg>
				</button>
			</div>
		</div>,
		document.body,
	);
};
