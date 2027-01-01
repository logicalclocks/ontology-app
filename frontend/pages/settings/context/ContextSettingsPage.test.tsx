// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { contextApi } from '@/api/context';
import { ADMIN, EDITOR, renderWithMe } from '@/test/renderWithMe';
import { ContextKind } from '@/enums/context';
import type { ContextFile, ContextReview } from '@/types/context';
import { ContextSettingsPage, NEW_SKILL } from './ContextSettingsPage';

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
});

const file = (path: string, kind: ContextKind): ContextFile => ({
	id: path,
	path,
	kind,
	size: 10,
	created: '2026-12-22T08:00:00Z',
	modified: null,
	created_by: 'sara',
	modified_by: 'sara',
});

const withBody = (found: ContextFile, body: string) => ({ ...found, body });

/** A request the app refused, as `requests` resolves it. */
const refused = <T,>(message: string): T => ({ error: true, status: 422, message }) as unknown as T;

const NO_AGENT = { error: true, status: 404, message: 'no agent' } as unknown as {
	data: ContextReview;
};

beforeEach(() => {
	vi.spyOn(contextApi, 'review').mockResolvedValue(NO_AGENT);
});

const FILES = [
	file('guides/returns.md', ContextKind.Guide),
	file('policies/refunds.md', ContextKind.Policy),
];

describe('the Context tab', () => {
	it('lists the files by kind and saves an edited one', async () => {
		vi.spyOn(contextApi, 'list').mockResolvedValue({ data: FILES });
		vi.spyOn(contextApi, 'read').mockResolvedValue({
			data: { ...FILES[0], body: 'How returns work.' },
		});
		const write = vi.spyOn(contextApi, 'write').mockResolvedValue({ data: FILES[0] });
		renderWithMe(<ContextSettingsPage />, EDITOR);

		const files = await screen.findByRole('navigation', { name: 'Context files' });
		expect(within(files).getByText('Policies')).toBeTruthy();
		expect(within(files).getAllByText('None yet')).toHaveLength(2);
		fireEvent.click(within(files).getByText('guides/returns.md'));

		const body = await screen.findByRole('textbox', { name: 'Markdown' });
		expect((body as HTMLTextAreaElement).value).toBe('How returns work.');
		expect((screen.getByRole('textbox', { name: 'Path' }) as HTMLInputElement).readOnly).toBe(
			true,
		);
		fireEvent.change(body, { target: { value: 'How returns work now.' } });
		fireEvent.click(screen.getByRole('button', { name: 'Save' }));

		await waitFor(() =>
			expect(write).toHaveBeenCalledWith(
				'guides/returns.md',
				'How returns work now.',
				'2026-12-22T08:00:00Z',
			),
		);
	});

	it('saves again on what the last save wrote', async () => {
		vi.spyOn(contextApi, 'list').mockResolvedValue({ data: FILES });
		vi.spyOn(contextApi, 'read').mockResolvedValue({ data: withBody(FILES[0], 'One.') });
		const write = vi.spyOn(contextApi, 'write').mockResolvedValue({
			data: { ...FILES[0], modified: '2026-12-22T09:00:00Z' },
		});
		renderWithMe(<ContextSettingsPage />, EDITOR);

		fireEvent.click(await screen.findByText('guides/returns.md'));
		const body = await screen.findByRole('textbox', { name: 'Markdown' });
		fireEvent.change(body, { target: { value: 'Two.' } });
		fireEvent.click(screen.getByRole('button', { name: 'Save' }));
		await waitFor(() => expect(write).toHaveBeenCalledTimes(1));
		await waitFor(() =>
			expect(
				(screen.getByRole('button', { name: 'Save' }) as HTMLButtonElement).disabled,
			).toBe(false),
		);
		fireEvent.click(screen.getByRole('button', { name: 'Save' }));

		await waitFor(() =>
			expect(write).toHaveBeenLastCalledWith(
				'guides/returns.md',
				'Two.',
				'2026-12-22T09:00:00Z',
			),
		);
	});

	it('asks before it opens another file over edits that are not saved', async () => {
		vi.spyOn(contextApi, 'list').mockResolvedValue({ data: FILES });
		vi.spyOn(contextApi, 'read').mockImplementation((path: string) =>
			Promise.resolve({
				data: withBody(FILES.find((found) => found.path === path) ?? FILES[0], path),
			}),
		);
		renderWithMe(<ContextSettingsPage />, ADMIN);

		fireEvent.click(await screen.findByText('guides/returns.md'));
		const body = (await screen.findByRole('textbox', {
			name: 'Markdown',
		})) as HTMLTextAreaElement;
		fireEvent.change(body, { target: { value: 'Mine.' } });
		fireEvent.click(screen.getByText('policies/refunds.md'));
		fireEvent.click(await screen.findByRole('button', { name: 'Cancel' }));
		expect(body.value).toBe('Mine.');

		fireEvent.click(screen.getByText('policies/refunds.md'));
		fireEvent.click(await screen.findByRole('button', { name: 'Discard edits' }));
		await waitFor(() => expect(body.value).toBe('policies/refunds.md'));
	});

	it('starts a new file as a skill and shows why the app refused it', async () => {
		vi.spyOn(contextApi, 'list').mockResolvedValue({ data: [] });
		const write = vi
			.spyOn(contextApi, 'write')
			.mockResolvedValue(refused('skills/my-skill/SKILL.md must start with front matter'));
		renderWithMe(<ContextSettingsPage />, EDITOR);

		fireEvent.click(await screen.findByRole('button', { name: 'New file' }));
		const body = screen.getByRole('textbox', { name: 'Markdown' }) as HTMLTextAreaElement;
		expect(body.value).toBe(NEW_SKILL);
		fireEvent.click(screen.getByRole('button', { name: 'Save' }));

		expect((await screen.findByRole('alert')).textContent).toContain('front matter');
		expect(write).toHaveBeenCalledWith('skills/my-skill/SKILL.md', NEW_SKILL, null);
	});

	it('deletes a file once confirmed', async () => {
		vi.spyOn(contextApi, 'list').mockResolvedValue({ data: FILES });
		vi.spyOn(contextApi, 'read').mockResolvedValue({ data: { ...FILES[0], body: 'x' } });
		const remove = vi
			.spyOn(contextApi, 'remove')
			.mockResolvedValue({ data: { path: 'guides/returns.md' } });
		renderWithMe(<ContextSettingsPage />, EDITOR);

		fireEvent.click(await screen.findByText('guides/returns.md'));
		fireEvent.click(await screen.findByRole('button', { name: 'Delete file' }));
		fireEvent.click(await screen.findByRole('button', { name: 'Delete' }));

		await waitFor(() =>
			expect(remove).toHaveBeenCalledWith('guides/returns.md', '2026-12-22T08:00:00Z'),
		);
	});

	it('shows what wrong answers used and those from general knowledge', async () => {
		vi.spyOn(contextApi, 'list').mockResolvedValue({ data: [] });
		vi.spyOn(contextApi, 'review').mockResolvedValue({
			data: {
				verdicts: 3,
				items: [
					{
						kind: 'metric',
						name: 'order_count',
						negative: 2,
						questions: ['How many orders?'],
					},
				],
				general: [{ question: 'What is churn?', note: 'Per contract.', at: null }],
				unread: 1,
			},
		});
		renderWithMe(<ContextSettingsPage />, EDITOR);

		const review = await screen.findByRole('region', { name: 'What wrong answers used' });
		const table = await within(review).findByRole('table');
		expect(within(table).getByText('order_count')).toBeTruthy();
		expect(within(table).getByText('How many orders?')).toBeTruthy();
		expect(within(review).getByText(/What is churn\?/).textContent).toContain('Per contract.');
		expect(within(review).getByText(/trace was not read/).textContent).toContain('1');
	});

	it('says so when the system has no chat agent or no wrong answer', async () => {
		vi.spyOn(contextApi, 'list').mockResolvedValue({ data: [] });
		const { unmount } = renderWithMe(<ContextSettingsPage />, EDITOR);
		expect(await screen.findByText('The system has no chat agent yet.')).toBeTruthy();
		unmount();

		vi.spyOn(contextApi, 'review').mockResolvedValue({
			data: { verdicts: 0, items: [], general: [], unread: 0 },
		});
		renderWithMe(<ContextSettingsPage />, EDITOR);
		expect(await screen.findByText('No answer was marked wrong.')).toBeTruthy();
	});

	it('keeps the file chosen last when an earlier read answers after it', async () => {
		vi.spyOn(contextApi, 'list').mockResolvedValue({ data: FILES });
		let answerFirst: (value: { data: ReturnType<typeof withBody> }) => void = () => {};
		vi.spyOn(contextApi, 'read').mockImplementation((path: string) =>
			path === 'guides/returns.md'
				? new Promise((resolve) => {
						answerFirst = resolve;
					})
				: Promise.resolve({ data: withBody(FILES[1], 'Refunds within 30 days.') }),
		);
		renderWithMe(<ContextSettingsPage />, ADMIN);

		fireEvent.click(await screen.findByText('guides/returns.md'));
		fireEvent.click(await screen.findByText('policies/refunds.md'));
		const body = (await screen.findByRole('textbox', {
			name: 'Markdown',
		})) as HTMLTextAreaElement;
		await waitFor(() => expect(body.value).toBe('Refunds within 30 days.'));
		answerFirst({ data: withBody(FILES[0], 'How returns work.') });

		await new Promise((resolve) => setTimeout(resolve, 0));
		expect(body.value).toBe('Refunds within 30 days.');
	});

	it('takes no edit and no deletion while another file is being read', async () => {
		vi.spyOn(contextApi, 'list').mockResolvedValue({ data: FILES });
		let answer: (value: { data: ReturnType<typeof withBody> }) => void = () => {};
		vi.spyOn(contextApi, 'read').mockImplementation((path: string) =>
			path === 'guides/returns.md'
				? Promise.resolve({ data: withBody(FILES[0], 'How returns work.') })
				: new Promise((resolve) => {
						answer = resolve;
					}),
		);
		renderWithMe(<ContextSettingsPage />, ADMIN);

		fireEvent.click(await screen.findByText('guides/returns.md'));
		const body = (await screen.findByRole('textbox', {
			name: 'Markdown',
		})) as HTMLTextAreaElement;
		expect(body.readOnly).toBe(false);
		fireEvent.click(screen.getByText('policies/refunds.md'));

		await waitFor(() => expect(body.readOnly).toBe(true));
		for (const name of ['Save', 'Delete file']) {
			expect((screen.getByRole('button', { name }) as HTMLButtonElement).disabled).toBe(true);
		}
		answer({ data: withBody(FILES[1], 'Refunds within 30 days.') });

		await waitFor(() => expect(body.value).toBe('Refunds within 30 days.'));
		expect(body.readOnly).toBe(false);
	});

	it('shows a policy to a member who is not a Data owner without Save', async () => {
		vi.spyOn(contextApi, 'list').mockResolvedValue({ data: FILES });
		vi.spyOn(contextApi, 'read').mockResolvedValue({
			data: withBody(FILES[1], 'Refunds within 30 days.'),
		});
		renderWithMe(<ContextSettingsPage />, EDITOR);

		fireEvent.click(await screen.findByText('policies/refunds.md'));
		const body = (await screen.findByRole('textbox', {
			name: 'Markdown',
		})) as HTMLTextAreaElement;

		expect(body.readOnly).toBe(true);
		expect(screen.queryByRole('button', { name: 'Save' })).toBeNull();
		expect(screen.getByText('Only a Data owner of the project changes a policy.')).toBeTruthy();
	});
});
