// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** Endpoints resolved from an issuer's OpenID Connect Discovery document. */
export type SsoDiscovery = {
	issuer: string;
	authorization_endpoint: string;
	token_endpoint: string;
	userinfo_endpoint: string | null;
	jwks_uri: string | null;
	discovery_endpoint: string;
};

/** Body of `PUT /api/sso-providers`. */
export type SsoProviderInput = {
	issuer: string;
	client_id: string;
	client_secret: string;
	discovery: SsoDiscovery;
};

/** Answer of `PUT /api/sso-providers`. */
export type SsoReplaceResult = {
	provider_id: string;
	/** True when the issuer differs from the provider this call replaced. */
	issuer_changed: boolean;
};
