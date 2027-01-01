// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { Metadata } from 'next';
import { headers } from 'next/headers';
import { TooltipProvider } from '@nvidia/foundations-react-core';
import {
	HydrationBoundary,
	QueryClient,
	defaultShouldDehydrateQuery,
	dehydrate,
	type DehydratedState,
} from '@tanstack/react-query';
import { NavRail } from '@/common/NavRail';
import { AppTopBar } from '@/common/AppTopBar';
import { BreadcrumbProvider } from '@/contexts/BreadcrumbContext';
import { QueryProvider } from '@/contexts/QueryProvider';
import { StarredEnabledProvider } from '@/contexts/StarredContext';
import { isFlagEnabled } from '@/lib/configurations';
import { getCurrentSession } from '@/auth/auth-guards';
import { Role } from '@/enums/auth';
import { getAnalysisFlags } from '@/lib/server/analysisFlags';
import { connectionQueries } from '@/lib/queries/connections';
import { tagQueries } from '@/lib/queries/tags';
import { zoneQueries } from '@/lib/queries/zones';
import packageJson from '../package.json';
import { THEME_INIT_SCRIPT } from '@/lib/theme';
import { EllipsisTooltip } from '@/common/EllipsisTooltip';
import './globals.css';

const isLoginOrOauthPath = (pathname: string): boolean =>
	pathname === '/login' ||
	pathname.startsWith('/login/') ||
	pathname === '/invite' ||
	pathname.startsWith('/invite/') ||
	pathname === '/oauth' ||
	pathname.startsWith('/oauth/');

export const metadata: Metadata = {
	title: {
		default: 'Auto Ontology — NVIDIA',
		template: 'Auto Ontology - %s',
	},
	description: 'NVIDIA Auto Ontology',
	icons: {
		icon: '/favicon.svg',
	},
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
	const session = await getCurrentSession();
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
	const starredEnabled = showAppChrome ? await isFlagEnabled('starred_items_enabled') : false;
	const showAnalysis = analysisFlags
		? analysisFlags.customAnalysisEnabled || analysisFlags.pqlAnalysisEnabled
		: true;

	return (
		<html lang="en" className={`h-full font-sans antialiased`} suppressHydrationWarning>
			<head>
				<script dangerouslySetInnerHTML={{ __html: THEME_INIT_SCRIPT }} />
			</head>
			<body className="flex h-full flex-col bg-surface-default text-heading">
				<QueryProvider>
					<TooltipProvider openDelayDuration={400} skipDelayDuration={0}>
						<EllipsisTooltip />
						{showAppChrome ? (
							// Only the signed-in app reads the shared lists; the login
							// and consent screens have no picker to fill and no session
							// to read them with.
							<HydrationBoundary state={prefetchSharedData(userId)}>
								<StarredEnabledProvider enabled={starredEnabled}>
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
								</StarredEnabledProvider>
							</HydrationBoundary>
						) : (
							children
						)}
					</TooltipProvider>
				</QueryProvider>
			</body>
		</html>
	);
}
