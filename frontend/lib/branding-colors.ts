// SPDX-License-Identifier: Apache-2.0

export const hexColor = (value?: string | null) =>
	value && /^#[0-9a-f]{6}$/i.test(value) ? value : null;

const luminance = (color: string) => {
	const channels = [1, 3, 5].map((offset) => {
		const channel = parseInt(color.slice(offset, offset + 2), 16) / 255;
		return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
	});
	return channels[0] * 0.2126 + channels[1] * 0.7152 + channels[2] * 0.0722;
};

export const contrastRatio = (background: string, foreground: string) => {
	const a = luminance(background);
	const b = luminance(foreground);
	return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
};

export const automaticForeground = (background: string) =>
	contrastRatio(background, '#ffffff') >= contrastRatio(background, '#000000')
		? '#ffffff'
		: '#000000';
