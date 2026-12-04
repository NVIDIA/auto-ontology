// SPDX-License-Identifier: Apache-2.0

import { getBranding } from '@/lib/branding';
import { BrandingForm } from './BrandingForm';

const BrandingPage = async () => (
	<main className="min-h-0 min-w-0 flex-1 overflow-y-auto px-7 py-6 sm:px-10 sm:py-7">
		<h1 className="mb-6 text-xl font-semibold">Branding</h1>
		<BrandingForm branding={await getBranding()} />
	</main>
);

export default BrandingPage;
