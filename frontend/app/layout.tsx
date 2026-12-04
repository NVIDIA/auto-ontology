// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { Metadata } from 'next';
import { headers } from 'next/headers';
import { Geist_Mono } from 'next/font/google';
import { TooltipProvider } from '@nvidia/foundations-react-core';
import {
	HydrationBoundary,
	QueryClient,
	defaultShouldDehydrateQuery,
	dehydrate,
	type DehydratedState,
} from '@tanstack/react-query';
import { BrandingProvider } from '@/common/Branding';
import { automaticForeground } from '@/lib/branding-colors';
import { DEFAULT_BRAND_NAME, getBranding } from '@/lib/branding';
import { NavRail } from '@/common/NavRail';
import { AppTopBar } from '@/common/AppTopBar';
import { BreadcrumbProvider } from '@/contexts/BreadcrumbContext';
import { QueryProvider } from '@/contexts/QueryProvider';
import { getCurrentSession } from '@/auth/auth-guards';
import { Role } from '@/enums/auth';
import { getAnalysisFlags } from '@/lib/server/analysisFlags';
import { connectionQueries } from '@/lib/queries/connections';
import { tagQueries } from '@/lib/queries/tags';
import { zoneQueries } from '@/lib/queries/zones';
import packageJson from '../package.json';
import { THEME_INIT_SCRIPT } from '@/lib/theme';
import './globals.css';

const isLoginOrOauthPath = (pathname: string): boolean =>
	pathname === '/login' ||
	pathname.startsWith('/login/') ||
	pathname === '/invite' ||
	pathname.startsWith('/invite/') ||
	pathname === '/oauth' ||
	pathname.startsWith('/oauth/');

const geistMono = Geist_Mono({
	variable: '--font-geist-mono',
	subsets: ['latin'],
});

export const generateMetadata = async (): Promise<Metadata> => {
	const brand = await getBranding();
	const isDefaultName = brand.name === DEFAULT_BRAND_NAME;
	return {
		title: {
			default: brand.name,
			template: isDefaultName ? 'Auto Ontology - %s' : `%s · ${brand.name}`,
		},
		description: isDefaultName ? 'NVIDIA Auto Ontology' : brand.name,
		icons: { icon: brand.favicon },
	};
};

/**
 * The reads the whole app shares, started here so they arrive with the page
 * rather than after it: this layout survives every client navigation, so one
 * pass covers the session, not each route inside it.
 *
 * The zone list is asked for on the user's behalf, which is why the id goes
 * in: `zones` answers with what that account may see, and the cache keys it
 * the same way. Connections carry no such scope — the list route strips
 * credentials and answers every role alike — so one entry serves the session.
 *
 * All three are read here rather than in the section that happens to show
 * them: they describe the deployment rather than a page, and a picker that
 * has to wait for its own read is the thing this exists to remove. The cost
 * is three internal reads per *full* page load — client navigations reuse
 * them — and none of the three is awaited.
 *
 * That is also why the dehydrated state has to carry the pending queries
 * themselves, dehydrated alongside what `defaultShouldDehydrateQuery` already
 * keeps: the markup is not held back for lists the first screen may not even
 * show, and the browser subscribes to reads already in flight instead of
 * starting its own.
 */
const prefetchSharedData = (userId: string): DehydratedState => {
	const queryClient = new QueryClient();
	void queryClient.prefetchQuery(tagQueries.vocabulary());
	void queryClient.prefetchQuery(zoneQueries.list(userId));
	void queryClient.prefetchQuery(connectionQueries.list());
	return dehydrate(queryClient, {
		shouldDehydrateQuery: (query) =>
			defaultShouldDehydrateQuery(query) || query.state.status === 'pending',
	});
};

export default async function RootLayout({
	children,
}: Readonly<{
	children: React.ReactNode;
}>) {
	const [session, brand] = await Promise.all([getCurrentSession(), getBranding()]);
	const brandStyles = [
		brand.customPrimary &&
			`--branding-primary:${brand.primary};--branding-foreground:${brand.primaryForeground ?? automaticForeground(brand.primary)}`,
		brand.customSecondary &&
			`--branding-secondary:${brand.secondary};--branding-secondary-foreground:${brand.secondaryForeground ?? automaticForeground(brand.secondary)}`,
	]
		.filter(Boolean)
		.join(';');
	const isAdmin = session?.user.role === Role.Admin;
	// Injected at runtime by the Helm chart from the chart version (.Chart.Version).
	// Falls back to the package version where the chart does not set it (local dev).
	const appVersion = process.env.APP_VERSION || packageJson.version;
	const pathname = (await headers()).get('x-auto-ontology-pathname') ?? '';
	const showAppChrome = Boolean(session) && !isLoginOrOauthPath(pathname);
	// Only read where `showAppChrome` holds, which is where there is a session.
	const userId = session?.user.id ?? '';
	// The Analysis page has nothing to show when neither kind of analysis is on.
	const analysisFlags = showAppChrome ? await getAnalysisFlags() : null;
	const showAnalysis = analysisFlags
		? analysisFlags.customAnalysisEnabled || analysisFlags.pqlAnalysisEnabled
		: true;

	return (
		<html
			lang="en"
			data-brand-primary={brand.customPrimary ? '' : undefined}
			data-brand-secondary={brand.customSecondary ? '' : undefined}
			className={`${geistMono.variable} h-full font-sans antialiased`}
			suppressHydrationWarning
		>
			<head>
				<script dangerouslySetInnerHTML={{ __html: THEME_INIT_SCRIPT }} />
				{brandStyles && <style>{`:root{${brandStyles}}`}</style>}
			</head>
			<body className="flex h-full flex-col bg-surface-default text-heading dark:bg-zinc-950">
				<BrandingProvider brand={{ name: brand.name, logo: brand.logo }}>
					<QueryProvider>
						<TooltipProvider openDelayDuration={400} skipDelayDuration={0}>
							{showAppChrome ? (
								// Only the signed-in app reads the shared lists; the login
								// and consent screens have no picker to fill and no session
								// to read them with.
								<HydrationBoundary state={prefetchSharedData(userId)}>
									<BreadcrumbProvider>
										<AppTopBar version={appVersion} />
										<div className="flex min-h-0 flex-1">
											<NavRail
												isAdmin={isAdmin}
												showAnalysis={showAnalysis}
											/>
											<div className="min-w-0 flex-1">{children}</div>
										</div>
									</BreadcrumbProvider>
								</HydrationBoundary>
							) : (
								children
							)}
						</TooltipProvider>
					</QueryProvider>
				</BrandingProvider>
			</body>
		</html>
	);
}
