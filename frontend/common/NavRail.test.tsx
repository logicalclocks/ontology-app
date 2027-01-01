// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';

import { Permission } from '@/enums/auth';
import { ADMIN, EDITOR, READER, renderWithMe } from '@/test/renderWithMe';
import { NavRail } from './NavRail';

const visibleLinks = () =>
	screen.getAllByRole('link').map((link) => link.getAttribute('title') ?? link.textContent);

afterEach(cleanup);

describe('NavRail', () => {
	it('shows an admin every section', () => {
		renderWithMe(<NavRail />, ADMIN);
		expect(visibleLinks()).toEqual([
			'Chat',
			'Dashboard',
			'Discovery',
			'Terms',
			'Analysis',
			'Exploration',
			'Data',
			'History',
			'Settings',
		]);
	});

	it('hides History from an editor, and shows Settings for its Context tab', () => {
		renderWithMe(<NavRail />, EDITOR);
		expect(visibleLinks()).not.toContain('History');
		expect(visibleLinks()).toContain('Settings');
		expect(visibleLinks()).toContain('Data');
		expect(visibleLinks()).toContain('Chat');
		expect(visibleLinks()).toContain('Dashboard');
	});

	it('shows Settings to a member who may run Cypher there', () => {
		renderWithMe(<NavRail />, {
			...EDITOR,
			permissions: [...EDITOR.permissions, Permission.CypherQuery],
		});
		expect(visibleLinks()).toContain('Settings');
	});

	it('gives a reader no chat, and no dashboard of its answers', () => {
		renderWithMe(<NavRail />, READER);
		expect(visibleLinks()).toEqual(['Discovery', 'Terms', 'Analysis', 'Exploration', 'Data']);
	});
});

describe('NavRail collapsing', () => {
	it('collapses to icons with the names kept for assistive technology, and remembers it', () => {
		localStorage.removeItem('ontology.nav.collapsed');
		renderWithMe(<NavRail />, ADMIN, '/terms');
		const terms = screen.getByRole('link', { name: 'Terms' });
		expect(terms.getAttribute('aria-current')).toBe('page');

		fireEvent.click(screen.getByRole('button', { name: 'Collapse navigation' }));
		expect(screen.getByRole('button', { name: 'Expand navigation' })).toBeTruthy();
		expect(
			screen.getByRole('link', { name: 'Terms' }).querySelector('.sr-only'),
		).not.toBeNull();
		expect(localStorage.getItem('ontology.nav.collapsed')).toBe('true');
	});
});
