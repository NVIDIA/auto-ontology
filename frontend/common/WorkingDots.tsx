// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** Four dots orbiting a square (the pen's 60px loader scaled to 18px): the chat is still looking for its answer. */
export const WorkingDots = () => (
	<span
		role="status"
		aria-label="Still working on an answer"
		className="relative block h-[18px] w-[18px] shrink-0"
	>
		<span className="absolute top-0 left-0 block h-[60px] w-[60px] origin-top-left scale-[0.3]">
			<span className="absolute top-2.5 left-2.5 h-4 w-4 origin-[20px_20px] animate-dots-a rounded-full bg-action motion-reduce:animate-none" />
			<span className="absolute top-2.5 right-2.5 h-4 w-4 origin-[-4px_20px] animate-dots-b rounded-full bg-action motion-reduce:animate-none" />
			<span className="absolute right-2.5 bottom-2.5 h-4 w-4 origin-[-4px_-4px] animate-dots-c rounded-full bg-action motion-reduce:animate-none" />
			<span className="absolute bottom-2.5 left-2.5 h-4 w-4 origin-[20px_-4px] animate-dots-d rounded-full bg-action motion-reduce:animate-none" />
		</span>
	</span>
);
