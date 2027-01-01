// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { cleanup, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';

import { Permission } from '@/enums/auth';
import { ADMIN, EDITOR, READER, renderWithMe } from '@/test/renderWithMe';
import { SettingsNav } from './SettingsNav';

const links = () => screen.queryAllByRole('link').map((link) => link.textContent);

afterEach(cleanup);

describe('SettingsNav', () => {
	it('has no Documents, which are under Data', () => {
		renderWithMe(<SettingsNav />, ADMIN);
		expect(links().slice(0, 2)).toEqual(['Sources', 'Tags']);
		expect(links()).not.toContain('Documents');
	});

	it('marks the page shown as the current tab', () => {
		renderWithMe(<SettingsNav />, ADMIN, '/settings/tags');
		const current = screen
			.getAllByRole('link')
			.filter((link) => link.getAttribute('aria-current'));
		expect(current.map((link) => link.textContent)).toEqual(['Tags']);
	});

	it('lists Context for a Data scientist and nothing for an Observer', () => {
		renderWithMe(<SettingsNav />, EDITOR);
		expect(links()).toEqual(['Context']);
		cleanup();
		renderWithMe(<SettingsNav />, READER);
		expect(links()).toEqual([]);
	});

	it('lists Cypher for the system owner as a Data scientist', () => {
		const owner = {
			...EDITOR,
			username: 'meb10000',
			permissions: [...EDITOR.permissions, Permission.CypherQuery],
		};
		renderWithMe(<SettingsNav />, owner);
		expect(links()).toEqual(['Context', 'Cypher']);
	});

	it('lists Cypher last for an admin', () => {
		renderWithMe(<SettingsNav />, ADMIN);
		expect(links().at(-1)).toBe('Cypher');
	});
});
