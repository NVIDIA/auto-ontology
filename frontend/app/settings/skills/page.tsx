// SPDX-License-Identifier: Apache-2.0

import { requireAdmin } from '@/auth/auth-guards';
import { IntegrationGuide } from '@/components/settings/IntegrationGuide';

export const metadata = { title: 'Skills' };

const Page = async () => {
	const { user } = await requireAdmin();
	return <IntegrationGuide accountId={user.id} />;
};

export default Page;
