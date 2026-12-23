// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

type SpinnerProps = {
	className?: string;
	/** Accessible name. When omitted the spinner is decorative and hidden from assistive tech. */
	'aria-label'?: string;
};

/**
 * Design system "AO-IL Spinner / Small" (Spinners, Loaders). A 24px inline loading cue: a grey
 * track ring with an accent arc ending in a round cap. The arc is `--color-action`, which for the default theme is
 * #76b900 in light and #8ad21a in dark, the same values the design system uses; the track is
 * #d3d4d6 in light and #52525c (zinc-600) in dark. Size it with `h-* w-*`; it is 24px by default.
 */
export const Spinner = ({ className = 'h-6 w-6', 'aria-label': ariaLabel }: SpinnerProps) => (
	<svg
		viewBox="0 0 24 24"
		role={ariaLabel ? 'status' : undefined}
		aria-label={ariaLabel}
		aria-hidden={ariaLabel ? undefined : true}
		className={`animate-spin ${className}`}
	>
		{/* Track: 18px ring, 2px stroke, centred in the 24px box. */}
		<path
			transform="translate(3 3)"
			fillRule="evenodd"
			clipRule="evenodd"
			d="M9 16C12.866 16 16 12.866 16 9C16 5.13401 12.866 2 9 2C5.13401 2 2 5.13401 2 9C2 12.866 5.13401 16 9 16ZM9 18C13.9706 18 18 13.9706 18 9C18 4.02944 13.9706 0 9 0C4.02944 0 0 4.02944 0 9C0 13.9706 4.02944 18 9 18Z"
			className="fill-[#d3d4d6] dark:fill-zinc-600"
		/>
		{/* Arc: three quarters of the ring, open at the bottom left. */}
		<path
			transform="translate(4.52 3)"
			fillRule="evenodd"
			clipRule="evenodd"
			d="M0 14C1.61452 16.412 4.36403 18 7.48445 18C12.455 18 16.4845 13.9706 16.4845 9C16.4845 4.02944 12.455 0 7.48445 0V2C11.3504 2 14.4845 5.13401 14.4845 9C14.4845 12.866 11.3504 16 7.48445 16C5.57715 16 3.84801 15.2372 2.58547 14H0Z"
			className="fill-action"
		/>
		{/* Round cap where the arc starts. */}
		<circle cx="6.34" cy="17.66" r="2" className="fill-action" />
	</svg>
);

type ProductSpinnerProps = {
	className?: string;
	'aria-label'?: string;
};

/**
 * Design system "AO-IL Spinner / Main" (Product Spinner). The 55px full-area loader, an arc in
 * the accent color that fades out clockwise from a round cap. Drawn in CSS from `--color-action`
 * rather than shipped as a picture, so it follows the theme and dark mode. Use it centred in a
 * region that is loading as a whole; use `Spinner` for anything inline.
 */
export const ProductSpinner = ({
	className = 'h-[55px] w-[55px]',
	'aria-label': ariaLabel = 'Loading',
}: ProductSpinnerProps) => (
	<span role="status" aria-label={ariaLabel} className={`inline-flex ${className}`}>
		<span aria-hidden className="relative block h-full w-full animate-spin">
			{/* The ring: a conic fade from nothing (3 o'clock) to full color at the cap (11 o'clock). */}
			<span className="absolute inset-0 rounded-full bg-[conic-gradient(transparent_0deg,transparent_90deg,var(--color-action)_330deg,transparent_330deg)] [mask-image:radial-gradient(farthest-side,transparent_calc(100%-18.2%),#000_calc(100%-18.2%))]" />
			{/* Round cap where the arc ends. */}
			<span className="absolute top-[5.4%] left-[20.4%] size-[18.2%] rounded-full bg-action" />
		</span>
	</span>
);
