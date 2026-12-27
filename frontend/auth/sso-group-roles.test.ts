// SPDX-FileCopyrightText: Copyright (c) 2026 Ishaan Harish
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import { Role } from '../enums/auth';
import { decideSsoGroupRole, readSsoGroupRoleConfig } from './sso-group-roles';

const GROUP_ROLES = '{"ontology-admins": "admin", "ontology-viewers": "viewer"}';

const configWith = (env: Record<string, string> = {}) => {
	const config = readSsoGroupRoleConfig({ AUTO_ONTOLOGY_SSO_GROUP_ROLES: GROUP_ROLES, ...env });
	if (!config) throw new Error('expected a configuration');
	return config;
};

const roleFor = (claims: Record<string, unknown>, env?: Record<string, string>) =>
	decideSsoGroupRole(configWith(env), [claims]).role;

describe('readSsoGroupRoleConfig', () => {
	it('is off without a group map', () => {
		expect(readSsoGroupRoleConfig({})).toBeNull();
		expect(readSsoGroupRoleConfig({ AUTO_ONTOLOGY_SSO_GROUP_ROLES: ' ' })).toBeNull();
	});

	it('defaults to the groups claim and the viewer role', () => {
		expect(configWith()).toEqual({
			claim: 'groups',
			extraScopes: [],
			roleByGroup: new Map([
				['ontology-admins', Role.Admin],
				['ontology-viewers', Role.Viewer],
			]),
			defaultRole: Role.Viewer,
		});
	});

	it('reads the claim, the extra scopes and the default role', () => {
		const config = configWith({
			AUTO_ONTOLOGY_SSO_GROUPS_CLAIM: 'realm_access.roles',
			AUTO_ONTOLOGY_SSO_EXTRA_SCOPES: 'groups, offline_access',
			AUTO_ONTOLOGY_SSO_DEFAULT_ROLE: 'deny',
		});
		expect(config.claim).toBe('realm_access.roles');
		expect(config.extraScopes).toEqual(['groups', 'offline_access']);
		expect(config.defaultRole).toBeNull();
	});

	it('gives a group with several roles the highest one', () => {
		const config = configWith({ AUTO_ONTOLOGY_SSO_GROUP_ROLES: '{"a": ["viewer", "admin"]}' });
		expect(config.roleByGroup.get('a')).toBe(Role.Admin);
	});

	it('names every group with an unknown role', () => {
		const env = { AUTO_ONTOLOGY_SSO_GROUP_ROLES: '{"a": "admn", "b": "viewer", "c": []}' };
		expect(() => configWith(env)).toThrow(
			'AUTO_ONTOLOGY_SSO_GROUP_ROLES: "a" has "admn"; "c" has no role. ' +
				'The roles are admin and viewer.',
		);
	});

	it.each(['ontology-admins=admin', '["admin"]', '{}', 'null'])('rejects the map %s', (map) => {
		expect(() => configWith({ AUTO_ONTOLOGY_SSO_GROUP_ROLES: map })).toThrow('JSON object');
	});

	it('rejects an unknown default role, and a default role without a map', () => {
		expect(() => configWith({ AUTO_ONTOLOGY_SSO_DEFAULT_ROLE: 'none' })).toThrow(
			'AUTO_ONTOLOGY_SSO_DEFAULT_ROLE is "none"',
		);
		expect(() => readSsoGroupRoleConfig({ AUTO_ONTOLOGY_SSO_DEFAULT_ROLE: 'deny' })).toThrow(
			'needs AUTO_ONTOLOGY_SSO_GROUP_ROLES',
		);
	});
});

describe('decideSsoGroupRole', () => {
	it('gives the highest role of several groups, in any order', () => {
		expect(roleFor({ groups: ['ontology-viewers', 'ontology-admins'] })).toBe(Role.Admin);
		expect(roleFor({ groups: ['ontology-admins', 'ontology-viewers'] })).toBe(Role.Admin);
		expect(roleFor({ groups: ['staff', 'ontology-viewers'] })).toBe(Role.Viewer);
	});

	it('takes the admin role away once the group is gone', () => {
		expect(roleFor({ groups: ['staff', 'ontology-admins'] })).toBe(Role.Admin);
		expect(roleFor({ groups: ['staff'] })).toBe(Role.Viewer);
	});

	it.each([[[]], [['staff']], [''], [undefined]])(
		'gives the default role, or none, to a user whose groups are %j',
		(groups) => {
			expect(roleFor({ groups })).toBe(Role.Viewer);
			expect(roleFor({ groups }, { AUTO_ONTOLOGY_SSO_DEFAULT_ROLE: 'admin' })).toBe(
				Role.Admin,
			);
			expect(roleFor({ groups }, { AUTO_ONTOLOGY_SSO_DEFAULT_ROLE: 'deny' })).toBeNull();
		},
	);

	it('matches whole, case-sensitive names and skips values that are not names', () => {
		const groups = ['Ontology-Admins', 'ontology-admins-emea', 7, null, ['ontology-admins']];
		expect(roleFor({ groups })).toBe(Role.Viewer);
		expect(roleFor({ groups: 'ontology-admins' })).toBe(Role.Admin);
		expect(roleFor({ groups: ['constructor', '__proto__'] })).toBe(Role.Viewer);
	});

	it('reads a nested claim, and a claim whose name contains dots', () => {
		const nested = { AUTO_ONTOLOGY_SSO_GROUPS_CLAIM: 'realm_access.roles' };
		expect(roleFor({ realm_access: { roles: ['ontology-admins'] } }, nested)).toBe(Role.Admin);
		expect(roleFor({ realm_access: 'roles' }, nested)).toBe(Role.Viewer);
		const url = { AUTO_ONTOLOGY_SSO_GROUPS_CLAIM: 'https://example.com/groups' };
		expect(roleFor({ 'https://example.com/groups': ['ontology-admins'] }, url)).toBe(
			Role.Admin,
		);
	});

	it('uses the first source that has the claim, even when its list is empty', () => {
		const admin = { groups: ['ontology-admins'] };
		expect(decideSsoGroupRole(configWith(), [{}, admin]).role).toBe(Role.Admin);
		expect(decideSsoGroupRole(configWith(), [{ groups: [] }, admin]).role).toBe(Role.Viewer);
	});

	it('reports the groups that decided and why none were found', () => {
		const decide = (claims: Record<string, unknown>) =>
			decideSsoGroupRole(configWith(), [claims]);
		expect(decide({ groups: ['staff', 'ontology-admins'] })).toEqual({
			role: Role.Admin,
			matchedGroups: ['ontology-admins'],
			problem: null,
		});
		expect(decide({}).problem).toBe('the provider sent no "groups" claim');
		expect(decide({ _claim_names: { groups: 'src1' } }).problem).toContain('too many groups');
		expect(decide({ hasgroups: true }).problem).toContain('too many groups');
	});
});
