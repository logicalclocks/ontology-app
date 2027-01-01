// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, screen, waitFor } from '@testing-library/react';
import { Link, Route, Routes } from 'react-router';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { agentChangesApi } from '@/api/agentChanges';
import { EDITOR, renderWithMe } from '@/test/renderWithMe';
import type { AgentChange } from '@/types/agentChanges';
import { AGENT_CHANGE, ChangeView } from './ChangeView';

const CHANGE: AgentChange = {
	id: 'c-1',
	state: 'waiting',
	files: [
		{
			path: 'AGENTS.md',
			action: 'replace',
			changed: false,
			lines: [
				{ op: 'skipped', text: '', count: 2 },
				{ op: 'same', text: 'Be brief.' },
				{ op: 'removed', text: 'Name the policy.' },
				{ op: 'added', text: 'Answer in Swedish.' },
			],
		},
	],
	operations: [
		{
			summary: "Add the rule 'Weigh it.' to Picking",
			lines: [{ op: 'added', text: 'Weigh it.' }],
			documents: ['Resources/docs/policy.md'],
			restores: false,
			changed: false,
		},
	],
	done: [],
	skipped: [],
	generation: null,
};
const APPLIED: AgentChange = {
	...CHANGE,
	state: 'applied',
	files: [],
	operations: [],
	done: ['Wrote the context file AGENTS.md'],
	generation: 7,
};

const answers = (data: AgentChange) => ({ data }) as never;
const refuses = (message: string, status = 409) => ({ error: true, message, status }) as never;
const show = () =>
	renderWithMe(
		<Routes>
			<Route path="/change/:changeId" element={<ChangeView />} />
		</Routes>,
		EDITOR,
		'/change/c-1',
	);
const button = (name: string) => screen.queryByRole<HTMLButtonElement>('button', { name });

beforeEach(() => {
	vi.spyOn(agentChangesApi, 'read').mockResolvedValue(answers(CHANGE));
	vi.spyOn(agentChangesApi, 'confirm').mockResolvedValue(answers(APPLIED));
	vi.spyOn(agentChangesApi, 'discard').mockResolvedValue(
		answers({ ...APPLIED, state: 'discarded', done: [], generation: null }),
	);
});

afterEach(() => {
	cleanup();
	vi.unstubAllGlobals();
	vi.restoreAllMocks();
});

describe('a change the agent proposed', () => {
	it('shows what it removes and adds, and does nothing until it is confirmed', async () => {
		const { container } = show();

		await screen.findByText('Answer in Swedish.');
		expect(container.querySelector('del')?.textContent).toContain('Name the policy.');
		expect(container.querySelectorAll('ins')).toHaveLength(2);
		expect(screen.getByText('2 lines that stay')).toBeTruthy();
		expect(screen.getByText("Add the rule 'Weigh it.' to Picking")).toBeTruthy();
		expect(agentChangesApi.confirm).not.toHaveBeenCalled();
		expect(document.activeElement).toBe(document.body);

		fireEvent.click(button('Confirm')!);

		await screen.findByText('Wrote the context file AGENTS.md');
		expect(agentChangesApi.confirm).toHaveBeenCalledWith('c-1');
		expect(button('Confirm')).toBeNull();
		expect(button('Discard')).toBeNull();
	});

	it('names the document of a rule, and says when a rejected one comes back', async () => {
		const { unmount } = show();
		await screen.findByText('A rule of Resources/docs/policy.md');
		expect(screen.queryByText(/back in force/)).toBeNull();
		unmount();
		const operations = [{ ...CHANGE.operations[0], restores: true }];
		vi.mocked(agentChangesApi.read).mockResolvedValue(answers({ ...CHANGE, operations }));

		show();

		await screen.findByText('Rejected now, back in force once confirmed');
	});

	it('is dropped when it is discarded', async () => {
		show();
		await screen.findByText('Answer in Swedish.');

		fireEvent.click(button('Discard')!);

		await screen.findByText('The change is discarded');
		expect(agentChangesApi.confirm).not.toHaveBeenCalled();
	});

	it('cannot be confirmed once somebody changed the file', async () => {
		show();
		await screen.findByText('Answer in Swedish.');
		vi.mocked(agentChangesApi.confirm).mockResolvedValue(refuses('Ask the agent again.'));
		vi.mocked(agentChangesApi.read).mockResolvedValue(
			answers({ ...CHANGE, files: [{ ...CHANGE.files[0], changed: true }] }),
		);

		fireEvent.click(button('Confirm')!);

		await screen.findByText('Ask the agent again.');
		expect(screen.getByText(/after the agent read it: AGENTS.md\./)).toBeTruthy();
		expect(button('Confirm')!.disabled).toBe(true);
		expect(button('Discard')!.disabled).toBe(false);
	});

	it('decides only the change it shows', async () => {
		renderWithMe(
			<>
				<Link to="/change/c-2">Another</Link>
				<Routes>
					<Route path="/change/:changeId" element={<ChangeView />} />
				</Routes>
			</>,
			EDITOR,
			'/change/c-1',
		);
		await screen.findByText('Answer in Swedish.');
		vi.mocked(agentChangesApi.read).mockReturnValue(new Promise(() => {}));

		fireEvent.click(screen.getByText('Another'));

		expect(agentChangesApi.read).toHaveBeenLastCalledWith('c-2');
		expect(screen.queryByText('Answer in Swedish.')).toBeNull();
		expect(button('Confirm')).toBeNull();
	});

	it('cannot be confirmed once somebody changed a rule it is about', async () => {
		const operations = [{ ...CHANGE.operations[0], changed: true }];
		vi.mocked(agentChangesApi.read).mockResolvedValue(answers({ ...CHANGE, operations }));
		show();

		await screen.findByText(/after the agent read it: Add the rule 'Weigh it.' to Picking/);
		expect(button('Confirm')!.disabled).toBe(true);
	});

	it('says that nothing was changed when the ontology allowed none of it', async () => {
		const skipped = [{ summary: 'Add the rule', reason: 'it is there' }];
		vi.mocked(agentChangesApi.confirm).mockResolvedValue(
			answers({ ...APPLIED, state: 'unchanged', done: [], skipped, generation: null }),
		);
		show();
		await screen.findByText('Answer in Swedish.');

		fireEvent.click(button('Confirm')!);

		await screen.findByText('Nothing was changed');
		expect(screen.getByText('Add the rule: it is there')).toBeTruthy();
		expect(screen.queryByText(/in about a minute/)).toBeNull();
	});

	it('says why it is not held any more', async () => {
		const postMessage = vi.fn();
		vi.stubGlobal('parent', { postMessage });
		vi.mocked(agentChangesApi.read).mockResolvedValue(refuses('Not held any more.', 404));
		show();

		await screen.findByText('Not held any more.');
		expect(postMessage.mock.calls.map(([message]) => message)).toContainEqual({
			type: AGENT_CHANGE,
			state: 'gone',
		});
		expect(button('Confirm')).toBeNull();
	});

	it('tells the dialog around it what became of it, and when to close', async () => {
		const postMessage = vi.fn();
		vi.stubGlobal('parent', { postMessage });
		show();
		await screen.findByText('Answer in Swedish.');
		const told = () => postMessage.mock.calls.map(([message]) => message);
		expect(told()).toContainEqual({ type: AGENT_CHANGE, state: 'waiting' });

		fireEvent.click(button('Later')!);
		expect(told()).toContainEqual({ type: AGENT_CHANGE, close: true });
		postMessage.mockClear();
		fireEvent.keyDown(document, { key: 'Escape' });
		expect(told()).toEqual([{ type: AGENT_CHANGE, close: true }]);

		fireEvent.click(button('Confirm')!);
		await waitFor(() =>
			expect(told()).toContainEqual({ type: AGENT_CHANGE, state: 'applied', close: true }),
		);
		expect(postMessage.mock.calls.every(([, origin]) => origin === location.origin)).toBe(true);
	});

	it('stays open with what the ontology did not allow', async () => {
		const postMessage = vi.fn();
		vi.stubGlobal('parent', { postMessage });
		const skipped = [{ summary: 'Certify the rule', reason: 'it is gone' }];
		vi.mocked(agentChangesApi.confirm).mockResolvedValue(answers({ ...APPLIED, skipped }));
		show();
		await screen.findByText('Answer in Swedish.');

		fireEvent.click(button('Confirm')!);

		await screen.findByText('Certify the rule: it is gone');
		expect(postMessage.mock.calls.at(-1)?.[0]).toEqual({
			type: AGENT_CHANGE,
			state: 'applied',
			close: false,
		});
		expect(button('Close')).toBeTruthy();
	});
});
