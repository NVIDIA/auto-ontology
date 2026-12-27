<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Authentication, SSO, and API tokens

Auto-Ontology authenticates through [Better Auth](https://github.com/better-auth/better-auth)
and authorizes every call against the caller's role. Self-service sign-up is
disabled: the first account is the bootstrap admin from
`AUTO_ONTOLOGY_ADMIN_EMAIL` / `AUTO_ONTOLOGY_ADMIN_PASSWORD` (Helm: `adminEmail` /
`adminPassword`).

Every `/api/...` route resolves the caller in one place,
[`frontend/auth/resolve-user.ts`](../frontend/auth/resolve-user.ts), in this
order:

1. Browser session cookie
2. Auto-Ontology API token (`x-api-key`, or `Authorization: Bearer`)
3. OAuth bearer issued by Auto-Ontology to an MCP client

## SSO

Configure SSO under **Settings → Single Sign-On**. Register this redirect URI
with the identity provider:

```text
<APP_URL>/api/auth/sso/callback
```

### Roles from identity provider groups

By default, a user gets the `viewer` role at their first SSO sign-in and an admin
changes it on the **Users** page. To take roles from the identity provider's
groups instead, set a group map on the frontend:

| Environment variable | Helm value | Meaning |
| --- | --- | --- |
| `AUTO_ONTOLOGY_SSO_GROUP_ROLES` | `sso.groupRoles` | Role (`admin` or `viewer`) by group name or ID. As an environment variable, a JSON object: `{"ontology-admins": "admin", "ontology-viewers": "viewer"}`. Unset: roles are assigned in the app. |
| `AUTO_ONTOLOGY_SSO_GROUPS_CLAIM` | `sso.groupsClaim` | Claim that lists the user's groups. Default: `groups`. Use a dotted path for a nested claim, such as `realm_access.roles`. |
| `AUTO_ONTOLOGY_SSO_EXTRA_SCOPES` | `sso.extraScopes` | Scopes to request besides `openid profile email`, for a provider that sends groups only when asked. |
| `AUTO_ONTOLOGY_SSO_DEFAULT_ROLE` | `sso.defaultRole` | Role of a user in none of the groups, or `deny` to refuse the sign-in. Default: `viewer`. Needs a group map. |

With an unknown role in these settings, or a default role without a group map, the
frontend logs an error that says so and answers every request with HTTP 500, so a
Kubernetes rollout keeps the old pods. **Settings → Single Sign-On** shows the map in
use.

How it works:

- **Roles follow the groups at every SSO sign-in.** A user in several groups gets
  the highest role. Leaving a group takes its role away at the next sign-in. Until
  then, open sessions and tokens keep the role, so to cut off access at once,
  delete the user on the **Users** page.
- **Admins choose the provider.** Whoever can change the provider under **Settings →
  Single Sign-On** also decides whose groups count.
- **Group names match exactly,** including upper and lower case.
- **Groups come from the ID token,** whose signature, issuer, and audience are
  checked first, or from the userinfo response when the ID token has no such
  claim. A provider that returns no ID token can't be used with a group map.
- **With `deny`, a refused user gets no account.** A user who already has one loses
  their role and sessions, and their API and MCP tokens stop working until a
  sign-in succeeds again.
- **Only SSO sign-ins read the groups.** A user who was also given a password can
  sign in with it and keeps the role of their last SSO sign-in.
- **The role can't be edited in the app** for users who sign in with SSO.
- **You can't lock yourself out.** The bootstrap admin
  (`AUTO_ONTOLOGY_ADMIN_EMAIL`) never changes role and can always sign in with the
  password. The last remaining admin also keeps the role.
- **Role changes are logged** by the frontend with the user, both roles, and the
  mapped groups. The lines start with `[sso-groups]`.

Provider notes:

- **Okta:** add a groups claim named `groups` to the application's ID token (**Sign
  On** tab) and set the extra scope `groups`.
- **Microsoft Entra ID:** add a groups claim to the ID token under **Token
  configuration**, and map the groups' object IDs. Entra leaves the claim out for a
  user in more than 200 groups; such a user counts as being in none of the groups,
  and the log says so. To avoid that, choose **Groups assigned to the application**,
  or use app roles with the claim `roles`.
- **Keycloak:** add a **Group Membership** mapper with the claim name `groups` that
  is included in the ID token. With **Full group path** on, group names start with a
  slash (`/ontology-admins`).

## API tokens

A browser gets a session cookie; scripts, notebooks, and scheduled jobs use an
API token instead.

1. Open the user menu (top right) → **API Tokens** → **New token**.
2. Name it, optionally set an expiry (default: never), and copy the token.
   Auto-Ontology stores only a SHA-256 hash, so the token is shown once. If you
   lose it, mint a new one.

Send it as `x-api-key` (or `Authorization: Bearer <token>`) on any `/api/...`
call:

```sh
curl -H "x-api-key: $AUTO_ONTOLOGY_API_TOKEN" https://auto-ontology.example.com/api/terms
```

```python
import os
import requests

session = requests.Session()
session.headers["x-api-key"] = os.environ["AUTO_ONTOLOGY_API_TOKEN"]
terms = session.get("https://auto-ontology.example.com/api/terms").json()
```

For the streaming question API, see
[conversation-api.md](./conversation-api.md).

How tokens behave:

- **A token acts as its owner.** It has no permissions of its own; each call is
  authorized against the owner's role, as in the browser. A viewer's token can
  do what a viewer can.
- **Every authenticated route accepts it.** Any operation in
  [`openapi/auto-ontology-api.json`](./openapi/auto-ontology-api.json) that
  requires authentication works with a token.
- **Revocation is immediate.** Delete the token, or delete or ban its owner,
  and the next request returns 401.
- **Tokens cannot manage tokens.** Creating and revoking tokens requires a
  signed-in session, so a leaked token cannot mint its own successors.
