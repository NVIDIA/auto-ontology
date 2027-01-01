// SPDX-FileCopyrightText: Copyright (c) 2026 Ishaan Harish
// SPDX-License-Identifier: Apache-2.0

/** Scopes every SSO sign-in requests. */
export const SSO_SCOPES = ['openid', 'profile', 'email'];

/** `error` value on the login page when the user's groups don't allow a sign-in. */
export const SSO_DENIED_ERROR = 'sso_group_required';

export const SSO_ROLE_LOCKED_REASON =
	"This role comes from the user's SSO groups. Change it in your identity provider.";
