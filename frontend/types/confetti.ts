// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** One piece of confetti in the full-screen burst. */
export type ConfettiParticle = {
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
