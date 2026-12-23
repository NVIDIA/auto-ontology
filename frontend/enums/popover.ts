// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export enum PopoverAlign {
	/** Right edge of the panel meets the right edge of the trigger. */
	Right = 'right',
	/** Left edge of the panel meets the left edge of the trigger, and the panel keeps its own width. */
	Left = 'left',
	/** Panel spans the trigger's width, the way a select field's options do. */
	Stretch = 'stretch',
}
