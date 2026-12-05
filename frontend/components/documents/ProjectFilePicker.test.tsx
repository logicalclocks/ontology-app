// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { documentsApi } from '@/api/documents';
import { ADMIN, renderWithMe } from '@/test/renderWithMe';
import type { ProjectFile } from '@/types/documents';
import { ProjectFilePicker } from './ProjectFilePicker';

const ROOT = 'Resources/wwi_orders';

const files = (n: number): ProjectFile[] =>
	Array.from({ length: n }, (_, i) => ({
		path: `${ROOT}/wwi_order_${i}.md`,
		name: `wwi_order_${i}.md`,
		dir: false,
		size: 340,
		modified: null,
	}));

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
});

describe('the project file picker', () => {
	it('offers more when the app says more follow, without a count it did not read', async () => {
		const listed = vi
			.spyOn(documentsApi, 'projectFiles')
			.mockImplementation(async (_path, _offset, limit = 200) => ({
				data: files(limit / 100),
				count: limit < 600 ? null : 6,
				has_more: limit < 600,
			}));
		renderWithMe(<ProjectFilePicker selected={new Set()} onToggle={() => {}} />, ADMIN);

		fireEvent.click(await screen.findByRole('button', { name: 'Show more' }));

		await waitFor(() => expect(listed).toHaveBeenLastCalledWith('', 0, 400));
		fireEvent.click(await screen.findByRole('button', { name: 'Show more' }));
		await waitFor(() => expect(listed).toHaveBeenLastCalledWith('', 0, 600));
		expect(await screen.findByText('wwi_order_5.md')).toBeTruthy();
		expect(screen.queryByRole('button', { name: /Show more/ })).toBeNull();
	});

	it('says how many are left when the app read the whole directory', async () => {
		vi.spyOn(documentsApi, 'projectFiles').mockResolvedValue({
			data: files(200),
			count: 230,
			has_more: true,
		});
		renderWithMe(<ProjectFilePicker selected={new Set()} onToggle={() => {}} />, ADMIN);

		expect(await screen.findByRole('button', { name: 'Show more (30 left)' })).toBeTruthy();
	});

	it('offers nothing more when no item follows, whatever the count', async () => {
		vi.spyOn(documentsApi, 'projectFiles').mockResolvedValue({
			data: files(3),
			count: 5,
			has_more: false,
		});
		renderWithMe(<ProjectFilePicker selected={new Set()} onToggle={() => {}} />, ADMIN);

		expect(await screen.findByText('wwi_order_2.md')).toBeTruthy();
		expect(screen.queryByRole('button', { name: /Show more/ })).toBeNull();
	});
});
