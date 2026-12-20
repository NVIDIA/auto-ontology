// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { createHmac } from 'node:crypto';

/**
 * Proof, sent with every call to the Python backend and the ingestion service,
 * that the caller is part of this deployment.
 *
 * The user-id header says who is asking but proves nothing: anyone who can
 * reach the port can write it. This token is what the backend checks first. It
 * is an HMAC of a fixed label keyed by `AUTH_SECRET`, not the secret itself, so
 * a leaked token does not leak the session signing key. The backend derives the
 * same value in `auto_ontology/infra/gateway_auth.py`; the label must match.
 *
 * Server-only (`node:crypto`): never import this from code that runs in the
 * browser.
 */
export const GATEWAY_TOKEN_HEADER = 'x-auto-ontology-gateway-token';

export const GATEWAY_LABEL = 'auto-ontology-gateway-v1';

export const deriveGatewayToken = (secret: string): string =>
	createHmac('sha256', secret).update(GATEWAY_LABEL).digest('hex');

/**
 * Computed per call from the environment rather than at import time: `next
 * build` imports route modules with no secret, and a value cached then would
 * be wrong for the life of the process.
 */
export const buildGatewayHeaders = (): Record<string, string> => {
	const secret = process.env.AUTH_SECRET?.trim();
	return secret ? { [GATEWAY_TOKEN_HEADER]: deriveGatewayToken(secret) } : {};
};
