// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { commandsApi } from '@/api/commands';
import { CommandState, CommandTab } from '@/enums/commands';
import { ReviewState } from '@/enums/documents';
import { item } from '@/test/documents';
import type { CommandHistoryEntry, CommandHistoryPage, CommandPreview } from '@/types/commands';
import { COMMAND_EXAMPLES, CommandPanel, OPEN_KEY } from './CommandPanel';
import { ProcessesView } from './ProcessesView';
import { TaxonomyView } from './TaxonomyView';

const entry = (fields: Partial<CommandHistoryEntry> = {}): CommandHistoryEntry => ({
	id: 'e-rename',
	tab: CommandTab.Processes,
	command: 'rename Picker to Order picker and certify all in Picking',
	answer: '2 changes, 3 objects: Apply to make them.',
	operations: [
		{ op: 'rename_role', summary: 'Rename the role Picker to Order picker', count: 1 },
		{ op: 'certify_all', summary: 'Certify 2 statements in Picking', count: 2 },
	],
	count: 3,
	preview: 'preview-1',
	state: CommandState.Proposed,
	generation: null,
	done: [],
	skipped: [],
	reason: null,
	created_at: '2026-12-05T10:00:00+00:00',
	decided_at: null,
	...fields,
});

const page = (...entries: CommandHistoryEntry[]): CommandHistoryPage => ({
	data: entries,
	count: entries.length,
	total: entries.length,
});

const APPLIED = entry({
	state: CommandState.Applied,
	preview: null,
	generation: 7,
	done: ['Rename the role Picker to Order picker'],
	skipped: [
		{
			summary: 'Certify 2 statements in Picking',
			reason: 'Nothing it names could be decided.',
		},
	],
	decided_at: '2026-12-05T10:01:00+00:00',
});

const history = () => vi.spyOn(commandsApi, 'history');

/** An answer as the chat's message shows it, which drops a closing period. */
const shown = (answer: string) => answer.replace(/\.$/, '');

const ask = (command: string) => {
	fireEvent.change(screen.getByRole('textbox', { name: 'Command' }), {
		target: { value: command },
	});
	fireEvent.click(screen.getByRole('button', { name: 'Send command' }));
};

beforeEach(() => {
	localStorage.clear();
});

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
});

describe('the command panel', () => {
	it('collapses to a handle, and the browser remembers it', async () => {
		history().mockResolvedValue(page());
		const { unmount } = render(<CommandPanel tab={CommandTab.Taxonomy} />);
		expect(await screen.findByRole('complementary', { name: 'Commands' })).toBeTruthy();

		fireEvent.click(screen.getByRole('button', { name: 'Hide commands' }));

		const handle = screen.getByRole('button', { name: 'Show commands' });
		expect(handle.textContent).toBe('Commands');
		expect(screen.queryByRole('complementary', { name: 'Commands' })).toBeNull();
		expect(localStorage.getItem(OPEN_KEY)).toBe('false');
		unmount();

		render(<CommandPanel tab={CommandTab.Processes} />);
		fireEvent.click(screen.getByRole('button', { name: 'Show commands' }));
		expect(await screen.findByRole('complementary', { name: 'Commands' })).toBeTruthy();
		expect(localStorage.getItem(OPEN_KEY)).toBe('true');
	});

	it('shows the thread the server keeps, oldest first, each as it ended', async () => {
		const expired = entry({
			id: 'e-expired',
			command: 'add step 2 to Picking: Check the stock',
			operations: [
				{ op: 'add_step', summary: "Add step 2 to Picking: 'Check the stock'", count: 3 },
			],
			preview: null,
			state: CommandState.Expired,
			reason: 'This preview is not held any more.',
			created_at: '2026-12-05T10:05:00+00:00',
		});
		const refused = entry({
			id: 'e-refused',
			command: 'delete the process Picking',
			answer: 'I cannot do that: deleting a process. Nothing was changed.',
			operations: [],
			count: 0,
			preview: null,
			state: CommandState.Refused,
			created_at: '2026-12-05T10:06:00+00:00',
		});
		const read = history().mockResolvedValue(page(refused, expired, APPLIED));
		render(<CommandPanel tab={CommandTab.Processes} />);

		const thread = await screen.findByRole('list', { name: 'Command messages' });
		expect(read).toHaveBeenCalledWith(CommandTab.Processes, { limit: 50 });
		const text = thread.textContent ?? '';
		expect(text.indexOf(APPLIED.command)).toBeLessThan(text.indexOf(expired.command));
		expect(text.indexOf(expired.command)).toBeLessThan(text.indexOf(refused.command));
		const [applied, gone] = within(thread).getAllByRole('region', { name: 'Preview' });
		expect(within(applied).getByText('Applied in generation 7')).toBeTruthy();
		expect(
			within(thread).getByText('Done: Rename the role Picker to Order picker.'),
		).toBeTruthy();
		expect(
			within(thread).getByText(
				'Skipped Certify 2 statements in Picking: Nothing it names could be decided.',
			),
		).toBeTruthy();
		expect(
			within(gone).getByText('Expired: ask again to see what the command would do now.'),
		).toBeTruthy();
		expect(within(thread).queryByRole('button', { name: 'Apply' })).toBeNull();
		expect(text).toContain(shown(refused.answer));
		expect(screen.queryByRole('list', { name: 'Example commands' })).toBeNull();
	});

	it('previews a command, then applies it and shows what was done', async () => {
		const read = history().mockResolvedValueOnce(page());
		const interpret = vi.spyOn(commandsApi, 'interpret').mockResolvedValue({
			answer: entry().answer,
			preview: 'preview-1',
			operations: [],
			count: 3,
			entry: entry(),
		} as CommandPreview);
		const apply = vi.spyOn(commandsApi, 'apply').mockResolvedValue({
			data: { done: APPLIED.done, skipped: APPLIED.skipped },
		});
		const onApplied = vi.fn();
		render(
			<CommandPanel
				tab={CommandTab.Processes}
				processId="p-picking"
				processName="Picking"
				onApplied={onApplied}
			/>,
		);
		expect(await screen.findByText('Applies to Processes, Picking')).toBeTruthy();

		ask(entry().command);

		const preview = await screen.findByRole('region', { name: 'Preview' });
		expect(interpret).toHaveBeenCalledWith(CommandTab.Processes, entry().command, 'p-picking');
		expect(within(preview).getByText('Certify 2 statements in Picking')).toBeTruthy();
		expect(within(preview).getByText('3 objects')).toBeTruthy();
		expect(apply).not.toHaveBeenCalled();

		read.mockResolvedValue(page(APPLIED));
		fireEvent.click(within(preview).getByRole('button', { name: 'Apply' }));

		await waitFor(() => expect(onApplied).toHaveBeenCalled());
		expect(apply).toHaveBeenCalledWith(CommandTab.Processes, 'preview-1');
		expect(await screen.findByText('Applied in generation 7')).toBeTruthy();
		expect(screen.getByText('Done: Rename the role Picker to Order picker.')).toBeTruthy();
		expect(screen.queryByRole('button', { name: 'Apply' })).toBeNull();
	});

	it('cancels a preview on the server without applying it', async () => {
		const read = history().mockResolvedValue(page(entry()));
		const cancel = vi
			.spyOn(commandsApi, 'cancel')
			.mockResolvedValue({ data: { cancelled: true } });
		const apply = vi.spyOn(commandsApi, 'apply');
		render(<CommandPanel tab={CommandTab.Processes} />);
		const preview = await screen.findByRole('region', { name: 'Preview' });

		read.mockResolvedValue(page(entry({ state: CommandState.Cancelled, preview: null })));
		fireEvent.click(within(preview).getByRole('button', { name: 'Cancel' }));

		expect(await screen.findByText('Cancelled')).toBeTruthy();
		expect(cancel).toHaveBeenCalledWith(CommandTab.Processes, 'preview-1');
		expect(apply).not.toHaveBeenCalled();
	});

	it('answers a command it cannot do without a preview', async () => {
		history().mockResolvedValue(page());
		const answer = "I found no Term 'Shipment'. Nothing was changed.";
		vi.spyOn(commandsApi, 'interpret').mockResolvedValue({
			answer,
			preview: null,
			operations: [],
			count: 0,
			entry: entry({
				tab: CommandTab.Taxonomy,
				command: 'Backorder is a kind of Shipment',
				answer,
				operations: [],
				count: 0,
				preview: null,
				state: CommandState.Refused,
			}),
		});
		render(<CommandPanel tab={CommandTab.Taxonomy} />);
		await screen.findByRole('list', { name: 'Example commands' });

		ask('Backorder is a kind of Shipment');

		await waitFor(() =>
			expect(screen.getByRole('list', { name: 'Command messages' }).textContent).toContain(
				shown(answer),
			),
		);
		expect(screen.queryByRole('region', { name: 'Preview' })).toBeNull();
		expect(screen.queryByRole('list', { name: 'Example commands' })).toBeNull();
	});

	it('shows a stale preview as the server kept it', async () => {
		const read = history().mockResolvedValue(page(entry()));
		vi.spyOn(commandsApi, 'apply').mockResolvedValue({
			error: true,
			status: 409,
			message: 'Picker changed since the preview, or is gone: ask again',
		} as Awaited<ReturnType<typeof commandsApi.apply>>);
		const onApplied = vi.fn();
		render(<CommandPanel tab={CommandTab.Processes} onApplied={onApplied} />);
		const preview = await screen.findByRole('region', { name: 'Preview' });

		read.mockResolvedValue(
			page(
				entry({
					state: CommandState.Stale,
					preview: null,
					reason: 'Picker changed since the preview, or is gone: ask again',
				}),
			),
		);
		fireEvent.click(within(preview).getByRole('button', { name: 'Apply' }));

		expect(
			await screen.findByText(
				'Not applied: Picker changed since the preview, or is gone: ask again',
			),
		).toBeTruthy();
		expect(onApplied).not.toHaveBeenCalled();
	});

	it('keeps the preview open when a job holds the ontology, and says so', async () => {
		history().mockResolvedValue(page(entry()));
		vi.spyOn(commandsApi, 'apply').mockResolvedValue({
			error: true,
			status: 423,
			message: 'The ontology is being updated by a job; try again in 30 s.',
		} as Awaited<ReturnType<typeof commandsApi.apply>>);
		render(<CommandPanel tab={CommandTab.Processes} />);
		const preview = await screen.findByRole('region', { name: 'Preview' });

		fireEvent.click(within(preview).getByRole('button', { name: 'Apply' }));

		expect((await screen.findByRole('alert')).textContent).toBe(
			'The ontology is being updated by a job; try again in 30 s. The preview is kept: apply it again then.',
		);
		expect(within(preview).getByRole('button', { name: 'Apply' })).toBeTruthy();
	});

	it('shows a command the server did not take, and keeps it out of the thread', async () => {
		history().mockResolvedValue(page());
		vi.spyOn(commandsApi, 'interpret').mockResolvedValue({
			error: true,
			status: 429,
			message: 'Too many requests',
		} as Awaited<ReturnType<typeof commandsApi.interpret>>);
		render(<CommandPanel tab={CommandTab.Taxonomy} />);
		await screen.findByRole('list', { name: 'Example commands' });

		ask('certify all');

		expect((await screen.findByRole('alert')).textContent).toBe('Too many requests');
		expect(screen.getByText('certify all')).toBeTruthy();
	});

	it('sends on Enter, takes a new line on Shift+Enter, and fills an example', async () => {
		history().mockResolvedValue(page());
		const interpret = vi.spyOn(commandsApi, 'interpret').mockResolvedValue({
			answer: 'ok',
			preview: null,
			operations: [],
			count: 0,
			entry: entry({ tab: CommandTab.Taxonomy, operations: [], preview: null }),
		});
		render(<CommandPanel tab={CommandTab.Taxonomy} />);
		const example = COMMAND_EXAMPLES[CommandTab.Taxonomy][0];
		fireEvent.click(await screen.findByRole('button', { name: example }));
		const input = screen.getByRole('textbox', { name: 'Command' }) as HTMLTextAreaElement;
		expect(input.value).toBe(example);

		fireEvent.keyDown(input, { key: 'Enter', shiftKey: true });
		expect(interpret).not.toHaveBeenCalled();
		fireEvent.keyDown(input, { key: 'Enter' });

		await waitFor(() =>
			expect(interpret).toHaveBeenCalledWith(CommandTab.Taxonomy, example, null),
		);
		expect(input.value).toBe('');
	});

	it('clears the thread on the server after a confirmation', async () => {
		history().mockResolvedValue(page(APPLIED));
		const clear = vi.spyOn(commandsApi, 'clear').mockResolvedValue({ data: { deleted: 1 } });
		render(<CommandPanel tab={CommandTab.Processes} />);
		await screen.findByText('Applied in generation 7');

		fireEvent.click(screen.getByRole('button', { name: 'Clear' }));
		expect(clear).not.toHaveBeenCalled();
		fireEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Clear' }));

		expect(await screen.findByRole('list', { name: 'Example commands' })).toBeTruthy();
		expect(clear).toHaveBeenCalledWith(CommandTab.Processes);
		expect(screen.queryByText(APPLIED.command)).toBeNull();
	});
});

describe('the views', () => {
	const picking = {
		id: 'p-picking',
		name: 'Picking',
		state: ReviewState.Extracted,
		documents: ['doc-handbook'],
		item: item({ kind: 'Process', id: 'p-picking', name: 'Picking', text: null }),
		steps: [],
	};

	beforeEach(() => {
		history().mockResolvedValue(page());
	});

	it('give the commands to a member who may decide, and only to one', async () => {
		const view = (canDecide: boolean) => (
			<ProcessesView
				processes={[picking]}
				rules={[]}
				graph={null}
				resolve={(found) => found}
				canDecide={canDecide}
				onDecided={vi.fn()}
			/>
		);
		const { rerender } = render(view(false));
		expect(screen.queryByRole('complementary', { name: 'Commands' })).toBeNull();
		expect(screen.queryByRole('button', { name: 'Show commands' })).toBeNull();

		rerender(view(true));
		expect(await screen.findByRole('complementary', { name: 'Commands' })).toBeTruthy();
		cleanup();

		render(
			<TaxonomyView
				graph={{ nodes: [], links: [] }}
				resolve={(found) => found}
				canDecide
				onDecided={vi.fn()}
				onOpenTerm={vi.fn()}
			/>,
		);
		expect(await screen.findByText('Applies to Taxonomy')).toBeTruthy();
	});

	it('give the commands in the Processes view before any process', async () => {
		render(
			<ProcessesView
				processes={[]}
				rules={[]}
				graph={null}
				resolve={(found) => found}
				canDecide
				onDecided={vi.fn()}
			/>,
		);

		expect(await screen.findByText('Applies to Processes')).toBeTruthy();
	});
});
