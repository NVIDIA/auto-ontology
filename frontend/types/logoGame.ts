// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export type LogoGameProps = {
	/** Called when the player presses Esc or the close button. */
	onClose: () => void;
};

/** A block in the tower: centre on the floor plane, footprint, and the level it sits on. */
export type TowerBlock = {
	x: number;
	z: number;
	w: number;
	d: number;
	level: number;
	color: string;
};

/** A sliced-off piece falling away from the tower. */
export type TowerDebris = TowerBlock & {
	/** Height above the floor in levels; falls below `level` as it drops. */
	height: number;
	velocity: number;
	age: number;
};
