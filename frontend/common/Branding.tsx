// SPDX-License-Identifier: Apache-2.0

'use client';

import { createContext, useContext, type ReactNode } from 'react';
import Image from 'next/image';

const BrandingContext = createContext({
	name: 'Auto Ontology — NVIDIA',
	logo: '/favicon.svg',
});
export const BrandingProvider = ({
	brand,
	children,
}: {
	brand: { name: string; logo: string };
	children: ReactNode;
}) => <BrandingContext.Provider value={brand}>{children}</BrandingContext.Provider>;

export const useBranding = () => useContext(BrandingContext);
export const BrandName = () => useBranding().name;

export const BrandLogo = ({
	className,
	bundledSrc,
}: {
	className?: string;
	bundledSrc?: string;
}) => {
	const { name, logo } = useBranding();
	return (
		<Image
			src={logo === '/favicon.svg' && bundledSrc ? bundledSrc : logo}
			alt={name}
			width={32}
			height={32}
			unoptimized
			className={`object-contain ${className ?? ''}`}
		/>
	);
};
