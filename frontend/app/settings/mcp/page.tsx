// SPDX-License-Identifier: Apache-2.0

import { IntegrationGuide } from '@/components/settings/IntegrationGuide';
import { requireAdmin } from '@/auth/auth-guards';
import { mcpResource } from '@/lib/server/mcp-resource';

export const metadata = { title: 'MCP' };

const Page = async () => {
	const { user } = await requireAdmin();
	return <IntegrationGuide endpoint={mcpResource()} accountId={user.id} />;
};

export default Page;
