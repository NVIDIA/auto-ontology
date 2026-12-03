// SPDX-License-Identifier: Apache-2.0
import { expect, test } from 'vitest';
import { skills, agentGuides } from './integration-guides';

test.each(skills)('installation guides use the selected %s archive', (name, _en, _zh, ja) => {
	expect(ja).toMatch(/[ぁ-んァ-ン]/);
	for (const agent of agentGuides('', name)) {
		const instructions = JSON.stringify(agent.skill);
		for (const [other] of skills) if (other !== name) expect(instructions).not.toContain(other);
		if (agent.skill.code) expect(agent.skill.code).toContain(name + '.zip');
	}
});
test('the unselected guide consistently uses the query skill as its example', () => {
	expect(agentGuides('', '')).toEqual(agentGuides('', 'nvidia-ontology-query'));
});
