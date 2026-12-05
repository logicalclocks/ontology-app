// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { cleanup, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';

import { Permission } from '@/enums/auth';
import { ADMIN, EDITOR, READER, renderWithMe } from '@/test/renderWithMe';
import { SettingsNav } from './SettingsNav';

const links = () => screen.getAllByRole('link').map((link) => link.textContent);

afterEach(cleanup);

describe('SettingsNav', () => {
	it('lists Documents after Sources for an admin', () => {
		renderWithMe(<SettingsNav />, ADMIN);
		expect(links().slice(0, 2)).toEqual(['Sources', 'Documents']);
	});

	it('marks the page shown as the current tab', () => {
		renderWithMe(<SettingsNav />, ADMIN, '/settings/documents');
		const current = screen
			.getAllByRole('link')
			.filter((link) => link.getAttribute('aria-current'));
		expect(current.map((link) => link.textContent)).toEqual(['Documents']);
	});

	it('lists only Documents for a Data scientist or an Observer', () => {
		for (const me of [EDITOR, READER]) {
			renderWithMe(<SettingsNav />, me);
			expect(links()).toEqual(['Documents']);
			cleanup();
		}
	});

	it('lists Cypher for the system owner as a Data scientist', () => {
		const owner = {
			...EDITOR,
			username: 'meb10000',
			permissions: [...EDITOR.permissions, Permission.CypherQuery],
		};
		renderWithMe(<SettingsNav />, owner);
		expect(links()).toEqual(['Documents', 'Cypher']);
	});

	it('lists Cypher last for an admin', () => {
		renderWithMe(<SettingsNav />, ADMIN);
		expect(links().at(-1)).toBe('Cypher');
	});
});
