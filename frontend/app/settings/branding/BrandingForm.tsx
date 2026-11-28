// SPDX-License-Identifier: Apache-2.0

'use client';

import Image from 'next/image';
import { startTransition, useActionState, useRef, useState, type CSSProperties } from 'react';
import { automaticForeground, contrastRatio } from '@/lib/branding-colors';
import type { Branding, BrandingImageMode, BrandingSaveState } from '@/types/branding';
import { saveBranding } from './actions';

const fieldBase =
	'mt-1 block w-full rounded-md border border-zinc-300 bg-white text-sm dark:border-zinc-700 dark:bg-zinc-900';
const field = `${fieldBase} px-3 py-2`;
const colorField = `${fieldBase} brand-color-picker h-9 px-1.5 py-1.5 enabled:cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-control-focus disabled:opacity-60`;

const AssetField = ({
	asset,
	label,
	branding,
	disabled,
}: {
	asset: 'logo' | 'favicon';
	label: string;
	branding: Branding;
	disabled: boolean;
}) => {
	const [mode, setMode] = useState<BrandingImageMode>(branding[`${asset}Mode`]);
	return (
		<fieldset
			disabled={disabled}
			className="space-y-3 rounded-lg border border-zinc-200 p-4 dark:border-zinc-800"
		>
			<legend className="px-1 text-sm font-medium">{label}</legend>
			<Image
				src={branding[asset]}
				width={40}
				height={40}
				unoptimized
				alt={`Current ${label.toLowerCase()}`}
				className="h-10 w-10 rounded bg-zinc-100 object-contain p-1 dark:bg-zinc-800"
			/>
			<label className="block text-sm">
				Image source
				<select
					className={field}
					name={`${asset}Mode`}
					value={mode}
					onChange={(event) => setMode(event.target.value as BrandingImageMode)}
				>
					<option value="default">Deployment default</option>
					<option value="url">Image URL</option>
					<option value="upload">Upload an image</option>
				</select>
			</label>
			{mode === 'url' && (
				<label className="block text-sm">
					Image URL
					<input
						className={field}
						name={`${asset}Url`}
						type="url"
						defaultValue={branding[`${asset}Url`]}
						required
					/>
				</label>
			)}
			{mode === 'upload' && (
				<label className="block text-sm">
					Image file
					<input
						className={field}
						name={`${asset}File`}
						type="file"
						accept=".png,.jpg,.jpeg,.webp,.svg,.ico"
						required={branding[`${asset}Mode`] !== 'upload'}
					/>
					<span className="mt-1 block text-xs text-body">
						PNG, JPEG, WebP, SVG or ICO, up to 384 KB.
					</span>
				</label>
			)}
		</fieldset>
	);
};

const ButtonColors = ({
	tone,
	label,
	branding,
}: {
	tone: 'primary' | 'secondary';
	label: string;
	branding: Branding;
}) => {
	const foregroundName = `${tone}Foreground` as const;
	const [background, setBackground] = useState(branding[tone]);
	const [automatic, setAutomatic] = useState(!branding[foregroundName]);
	const [custom, setCustom] = useState(
		branding[foregroundName] ?? automaticForeground(background),
	);
	const foreground = automatic ? automaticForeground(background) : custom;
	const ratio = contrastRatio(background, foreground);
	const meetsContrast = ratio >= 4.5;
	return (
		<fieldset className="space-y-3 rounded-lg border border-zinc-200 p-4 dark:border-zinc-800">
			<legend className="px-1 text-sm font-medium">{label} button</legend>
			<div className="grid grid-cols-2 gap-3">
				<label className="block text-sm">
					Background
					<input
						className={colorField}
						name={tone}
						type="color"
						value={background}
						onChange={(event) => setBackground(event.target.value)}
					/>
				</label>
				<label className="block text-sm">
					Text color
					<input
						className={colorField}
						name={foregroundName}
						type="color"
						disabled={automatic}
						value={foreground}
						onChange={(event) => setCustom(event.target.value)}
					/>
				</label>
			</div>
			<label className="flex items-center gap-2 text-sm">
				<input
					type="checkbox"
					className="accent-brand"
					checked={automatic}
					onChange={(event) => setAutomatic(event.target.checked)}
				/>
				Choose text color automatically
			</label>
			<div className="space-y-3 border-t border-zinc-200 pt-3 dark:border-zinc-800">
				<span
					className="inline-flex rounded-lg bg-(--preview-background) px-3 py-2 text-sm font-medium text-(--preview-foreground)"
					// Unsaved colors are runtime values. Tailwind supplies the preview styling.
					style={
						{
							'--preview-background': background,
							'--preview-foreground': foreground,
						} as CSSProperties
					}
				>
					{label} button
				</span>
				<div aria-live="polite" className="space-y-1 text-xs">
					<div className="flex items-center justify-between gap-2">
						<span className="font-medium">Text contrast</span>
						<span
							className={`rounded-full px-2 py-0.5 font-medium tabular-nums ${
								meetsContrast
									? 'bg-zinc-100 dark:bg-zinc-800'
									: 'bg-amber-100 text-amber-900 dark:bg-amber-950 dark:text-amber-200'
							}`}
						>
							{ratio.toFixed(2)}:1
						</span>
					</div>
					<p
						className={
							meetsContrast
								? 'text-body dark:text-zinc-400'
								: 'text-amber-900 dark:text-amber-200'
						}
					>
						{meetsContrast
							? 'Meets 4.5:1 for normal text'
							: 'Below 4.5:1 for normal text'}
					</p>
				</div>
			</div>
		</fieldset>
	);
};

export const BrandingForm = ({ branding }: { branding: Branding }) => {
	const formRef = useRef<HTMLFormElement>(null);
	const [result, action, pending] = useActionState(
		async (previous: BrandingSaveState, data: FormData) => {
			const result = await saveBranding(previous, data);
			if (result.saved) {
				formRef.current
					?.querySelectorAll<HTMLInputElement>('input[type="file"]')
					.forEach((input) => {
						input.value = '';
					});
			}
			return result;
		},
		{},
	);
	return (
		<form
			ref={formRef}
			onSubmit={(event) => {
				event.preventDefault();
				const data = new FormData(event.currentTarget);
				startTransition(() => action(data));
			}}
			className="max-w-2xl space-y-5"
		>
			<label className="block text-sm font-medium">
				Application name
				<input
					className={field}
					name="name"
					defaultValue={branding.name}
					maxLength={80}
					required
				/>
			</label>
			<div className="grid gap-4 sm:grid-cols-2">
				<AssetField asset="logo" label="Logo" branding={branding} disabled={pending} />
				<AssetField
					asset="favicon"
					label="Favicon"
					branding={branding}
					disabled={pending}
				/>
			</div>
			<div className="grid gap-4 sm:grid-cols-2">
				<ButtonColors
					key={`primary:${branding.primary}:${branding.primaryForeground}`}
					tone="primary"
					label="Primary"
					branding={branding}
				/>
				<ButtonColors
					key={`secondary:${branding.secondary}:${branding.secondaryForeground}`}
					tone="secondary"
					label="Secondary"
					branding={branding}
				/>
			</div>
			<div className="flex items-center gap-3">
				<button
					type="submit"
					disabled={pending}
					className="rounded-md bg-brand px-4 py-2 text-sm font-medium text-brand-foreground disabled:opacity-50"
				>
					{pending ? 'Saving…' : 'Save branding'}
				</button>
				{result.error && (
					<p role="alert" className="text-sm text-red-600">
						{result.error}
					</p>
				)}
				{result.saved && (
					<p role="status" className="text-sm text-body">
						Branding saved.
					</p>
				)}
			</div>
		</form>
	);
};
