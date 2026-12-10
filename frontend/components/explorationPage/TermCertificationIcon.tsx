// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useQuery } from '@tanstack/react-query';

import { CertificationBadge } from '@/common/CertificationBadge';
import { termQueries } from '@/lib/queries/terms';

/**
 * The Term's certification status as the AO "Indication / Certification Status" icon
 * (Figma "Exploration / Tooltips" and "Informational Window"). It is read from the
 * Term itself, since the graph payload does not carry it; nothing shows until it arrives.
 */
export const TermCertificationIcon = ({
	termId,
	focusable = false,
}: {
	termId: string;
	/** Lets keyboard users reach the badge and its tooltip; off for the read-only hover preview. */
	focusable?: boolean;
}) => {
	const { data: status } = useQuery(termQueries.certification(termId));
	if (status == null) return null;
	return <CertificationBadge status={status} iconOnly focusable={focusable} />;
};
