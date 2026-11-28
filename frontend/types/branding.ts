// SPDX-License-Identifier: Apache-2.0

import type { getBranding } from '@/lib/branding';

export type Branding = Awaited<ReturnType<typeof getBranding>>;
export type BrandingImageMode = 'default' | 'url' | 'upload';
export type BrandingSaveState = { error?: string; saved?: boolean };
