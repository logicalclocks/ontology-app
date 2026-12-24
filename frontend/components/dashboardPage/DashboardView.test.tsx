// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { act, cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { dashboardApi } from '@/api/dashboard';
import { Notifier } from '@/common/notifier';
import { DASHBOARD, LOW_STOCK_TILE, ORDERS_BY_STATUS } from '@/test/dashboard';
import { EDITOR, renderWithMe } from '@/test/renderWithMe';
import type { Dashboard, DashboardTile } from '@/types/dashboard';
import { DashboardView } from './DashboardView';

const answered = <T,>(data: T) => ({ data });

const show = (dashboard: Dashboard = DASHBOARD) => {
	vi.spyOn(dashboardApi, 'get').mockResolvedValue(answered(dashboard));
	return renderWithMe(
		<>
			<DashboardView />
			<Notifier />
		</>,
		EDITOR,
		'/dashboard',
	);
};

const tile = (wanted: DashboardTile) => screen.findByRole('article', { name: wanted.title });

const openMenu = async (wanted: DashboardTile, item: string) => {
	fireEvent.click(
		within(await tile(wanted)).getByRole('button', { name: `Actions for ${wanted.title}` }),
	);
	fireEvent.click(screen.getByRole('button', { name: item }));
};

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
});

describe('DashboardView', () => {
	it('shows each tile as its chart or its table, with when it was refreshed', async () => {
		show();

		const charted = await tile(ORDERS_BY_STATUS);
		expect(
			within(charted).getByRole('img', { name: 'bar chart: Orders by status' }),
		).toBeTruthy();
		expect(charted.textContent).toContain('build 5140');
		expect(charted.textContent).toContain('3 rows');
		expect(within(charted).getByText(/^Dec 2, 2026/)).toBeTruthy();
		expect(within(charted).queryByRole('status')).toBeNull();

		const listed = await tile(LOW_STOCK_TILE);
		expect(within(listed).getByRole('table')).toBeTruthy();
		expect(within(listed).getByText('USB rocket launcher (Gray)')).toBeTruthy();
		expect(within(listed).queryByRole('tablist')).toBeNull();
		expect(screen.getByText('2 of 24 tiles')).toBeTruthy();
	});

	it('says how much of a cut result a tile shows', async () => {
		const part = (more: object): DashboardTile => ({
			...ORDERS_BY_STATUS,
			result: {
				...ORDERS_BY_STATUS.result!,
				semantic_query: { ...ORDERS_BY_STATUS.result!.semantic_query, cut: true, ...more },
			},
		});
		const { unmount } = show({ ...DASHBOARD, tiles: [part({ rows: 1001, truncated: false })] });
		expect((await tile(ORDERS_BY_STATUS)).textContent).toContain(
			'first 3 rows, the query has more',
		);
		unmount();

		show({ ...DASHBOARD, tiles: [part({ truncated: true })] });
		expect((await tile(ORDERS_BY_STATUS)).textContent).toContain(
			'first 3 rows, the query has more',
		);
	});

	it('marks a tile whose last refresh was refused as not current, and says why', async () => {
		show();

		const notice = within(await tile(LOW_STOCK_TILE)).getByRole('status');
		expect(notice.textContent).toContain('Not current.');
		expect(notice.textContent).toContain('stock_on_hand is not a group-by of sales_products.');
		expect(notice.textContent).toContain('left the result as it was');
	});

	it('says a tile with no result kept has none when its refresh failed', async () => {
		const failed: DashboardTile = {
			...ORDERS_BY_STATUS,
			result: null,
			refresh_error: {
				message: 'The query could not be run: the semantic project serves no build',
				at: '2026-12-02T09:00:00Z',
			},
		};
		show({ ...DASHBOARD, tiles: [failed] });

		const emptied = await tile(failed);
		const notice = within(emptied).getByRole('status');
		expect(notice.textContent).toContain('No result.');
		expect(notice.textContent).toContain('the semantic project serves no build.');
		expect(notice.textContent).not.toContain('left the result as it was');
		expect(emptied.textContent).toContain('No result of yours yet');
		expect(within(emptied).queryByRole('img')).toBeNull();
		expect(within(emptied).queryByRole('table')).toBeNull();
		expect(within(emptied).getByRole('button', { name: 'Refresh' })).toBeTruthy();
	});

	it('runs the tiles the member has no result of when it is read, one at a time', async () => {
		const unseen = [ORDERS_BY_STATUS, LOW_STOCK_TILE].map((each) => ({
			...each,
			result: null,
			refresh_error: null,
		}));
		const kept: DashboardTile = {
			...ORDERS_BY_STATUS,
			id: '0b0e7a52-6f0c-4c53-9c0a-3f1d1f6b7a19',
			title: 'Orders by status, refreshed before',
		};
		let running = 0;
		let most = 0;
		const finish: (() => void)[] = [];
		const refresh = vi.spyOn(dashboardApi, 'refreshTile').mockImplementation((id) => {
			running += 1;
			most = Math.max(most, running);
			return new Promise((resolve) => {
				finish.push(() => {
					running -= 1;
					resolve(answered([ORDERS_BY_STATUS, LOW_STOCK_TILE].find((t) => t.id === id)!));
				});
			});
		});
		show({ ...DASHBOARD, tiles: [kept, ...unseen] });

		const first = await tile(ORDERS_BY_STATUS);
		await waitFor(() => expect(finish).toHaveLength(1));
		await waitFor(() => expect(first.textContent).toContain('Refreshing'));
		expect((await tile(LOW_STOCK_TILE)).textContent).toContain('No result of yours yet');
		await act(async () => finish[0]());
		await waitFor(() => expect(finish).toHaveLength(2));
		await act(async () => finish[1]());

		expect(await within(first).findByRole('img')).toBeTruthy();
		expect(
			await within(await tile(LOW_STOCK_TILE)).findByText('USB rocket launcher (Gray)'),
		).toBeTruthy();
		expect(refresh.mock.calls.map(([id]) => id)).toEqual(unseen.map((t) => t.id));
		expect(most).toBe(1);
		// Read silently: only a refresh the member asks for is announced.
		expect(screen.queryByText('Tile refreshed')).toBeNull();
	});

	it('leaves a tile it could not run to the member, and says why on Refresh', async () => {
		const unseen = [ORDERS_BY_STATUS, LOW_STOCK_TILE].map((each) => ({
			...each,
			result: null,
			refresh_error: null,
		}));
		const refused = 'The request carries no member token for the semantic layer';
		const refresh = vi.spyOn(dashboardApi, 'refreshTile').mockResolvedValue({
			error: true,
			status: 401,
			message: refused,
		} as Awaited<ReturnType<typeof dashboardApi.refreshTile>>);
		show({ ...DASHBOARD, tiles: unseen });

		const empty = await tile(LOW_STOCK_TILE);
		// The first refusal ends the run: the second tile is not asked.
		await waitFor(() => expect(refresh).toHaveBeenCalledTimes(1));
		expect(
			within(empty).getByText(
				'This tile has no result of yours yet. Refresh it to run its query as you.',
			),
		).toBeTruthy();
		expect(within(empty).queryByRole('status')).toBeNull();
		expect(within(empty).queryByRole('table')).toBeNull();

		fireEvent.click(within(empty).getByRole('button', { name: 'Refresh' }));

		expect(await screen.findByText('Could not refresh the tile')).toBeTruthy();
		expect(screen.getByText(refused)).toBeTruthy();
		expect(refresh).toHaveBeenLastCalledWith(LOW_STOCK_TILE.id);
	});

	it('switches a charted tile between its chart and its table', async () => {
		show();
		const charted = await tile(ORDERS_BY_STATUS);
		// The switch is the tile's own: the chart offers no table of its own, only CSV.
		expect(within(charted).queryByRole('button', { name: 'Show data' })).toBeNull();
		expect(within(charted).getByRole('button', { name: 'CSV' })).toBeTruthy();

		fireEvent.click(within(charted).getByRole('tab', { name: 'Table' }));

		expect(within(charted).getByRole('table')).toBeTruthy();
		expect(within(charted).getByText('Delivered')).toBeTruthy();
		expect(within(charted).queryByRole('img')).toBeNull();

		fireEvent.click(within(charted).getByRole('tab', { name: 'Chart' }));
		expect(within(charted).getByRole('img')).toBeTruthy();
	});

	it('says how to add a tile while there is none', async () => {
		show({ ...DASHBOARD, tiles: [] });

		expect(await screen.findByText('No tiles yet')).toBeTruthy();
		expect(screen.getByText(/choose Add to dashboard under it/)).toBeTruthy();
		expect(screen.getByRole('button', { name: 'Open the chat' })).toBeTruthy();
		expect(screen.queryByRole('button', { name: 'Refresh all' })).toBeNull();
	});

	it('says why the dashboard could not be read, and reads it again on Retry', async () => {
		const get = vi
			.spyOn(dashboardApi, 'get')
			.mockResolvedValueOnce({
				error: true,
				message: 'Missing permission: chat:use',
			} as never)
			.mockResolvedValue(answered(DASHBOARD));
		renderWithMe(<DashboardView />, EDITOR, '/dashboard');

		expect(await screen.findByText('Could not load the dashboard')).toBeTruthy();
		expect(screen.getByText('Missing permission: chat:use')).toBeTruthy();

		fireEvent.click(screen.getByRole('button', { name: 'Retry' }));

		expect(await tile(ORDERS_BY_STATUS)).toBeTruthy();
		expect(get).toHaveBeenCalledTimes(2);
	});

	it('refreshes one tile from its menu and shows the new result', async () => {
		show();
		const fresh: DashboardTile = {
			...LOW_STOCK_TILE,
			refresh_error: null,
			result: {
				...LOW_STOCK_TILE.result!,
				refreshed_at: '2026-12-02T09:00:00Z',
				rows: [{ name: 'Void fill 400 L bag', stock_on_hand: 9 }],
			},
		};
		const refresh = vi.spyOn(dashboardApi, 'refreshTile').mockResolvedValue(answered(fresh));

		await openMenu(LOW_STOCK_TILE, 'Refresh');

		const listed = await tile(LOW_STOCK_TILE);
		expect(await within(listed).findByText('Void fill 400 L bag')).toBeTruthy();
		expect(refresh).toHaveBeenCalledWith(LOW_STOCK_TILE.id);
		expect(within(listed).queryByRole('status')).toBeNull();
		expect(screen.getByText('Tile refreshed')).toBeTruthy();
	});

	it('says so when a refresh leaves a tile not current', async () => {
		show();
		const stale: DashboardTile = {
			...ORDERS_BY_STATUS,
			refresh_error: {
				message:
					'The semantic layer no longer accepts this query: the semantic project has no metric order_count',
				at: '2026-12-02T09:00:00Z',
			},
		};
		vi.spyOn(dashboardApi, 'refreshTile').mockResolvedValue(answered(stale));

		await openMenu(ORDERS_BY_STATUS, 'Refresh');

		const charted = await tile(ORDERS_BY_STATUS);
		expect((await within(charted).findByRole('status')).textContent).toContain(
			'has no metric order_count',
		);
		expect(within(charted).getByRole('img')).toBeTruthy();
		expect(screen.getByText('The tile is not current')).toBeTruthy();
	});

	it('says one tile in the singular when it refreshes all', async () => {
		show({ ...DASHBOARD, tiles: [ORDERS_BY_STATUS] });
		vi.spyOn(dashboardApi, 'refreshTile').mockResolvedValue(answered(ORDERS_BY_STATUS));
		await tile(ORDERS_BY_STATUS);

		fireEvent.click(screen.getByRole('button', { name: 'Refresh all' }));

		expect(await screen.findByText('1 of 1 tile is current')).toBeTruthy();
	});

	it('refreshes every tile, as many at a time as the app runs', async () => {
		const many = Array.from({ length: 5 }, (_, index) => ({
			...ORDERS_BY_STATUS,
			id: `0b0e7a52-6f0c-4c53-9c0a-3f1d1f6b7a1${index}`,
			title: `Orders by status ${index}`,
		}));
		show({ ...DASHBOARD, tiles: many });
		let running = 0;
		let most = 0;
		const finish: (() => void)[] = [];
		const refresh = vi.spyOn(dashboardApi, 'refreshTile').mockImplementation((id) => {
			running += 1;
			most = Math.max(most, running);
			return new Promise((resolve) => {
				finish.push(() => {
					running -= 1;
					resolve(answered(many.find((t) => t.id === id)!));
				});
			});
		});
		await tile(many[0]);

		fireEvent.click(screen.getByRole('button', { name: 'Refresh all' }));

		for (let done = 0; done < many.length; done += 1) {
			await waitFor(() => expect(finish.length).toBeGreaterThan(done));
			await act(async () => finish[done]());
		}
		expect(await screen.findByText('Dashboard refreshed')).toBeTruthy();
		expect(screen.getByText('5 of 5 tiles are current')).toBeTruthy();
		expect(refresh.mock.calls.map(([id]) => id)).toEqual(many.map((t) => t.id));
		expect(most).toBe(DASHBOARD.limits.refreshes);
	});

	it('renames a tile in place, keeping the result it shows', async () => {
		show();
		const rename = vi
			.spyOn(dashboardApi, 'renameTile')
			.mockResolvedValue(
				answered({ ...ORDERS_BY_STATUS, title: 'Orders in March', result: null }),
			);

		await openMenu(ORDERS_BY_STATUS, 'Rename');
		const input = screen.getByRole('textbox', { name: 'Tile title' });
		fireEvent.change(input, { target: { value: ' Orders in March ' } });
		fireEvent.submit(input.closest('form')!);

		const renamed = await screen.findByRole('article', { name: 'Orders in March' });
		expect(rename).toHaveBeenCalledWith(ORDERS_BY_STATUS.id, 'Orders in March');
		expect(screen.getByText('Tile renamed')).toBeTruthy();
		expect(
			within(renamed).getByRole('img', { name: 'bar chart: Orders by status' }),
		).toBeTruthy();
	});

	it('removes a tile once confirmed', async () => {
		show();
		const remove = vi.spyOn(dashboardApi, 'removeTile').mockResolvedValue({});

		await openMenu(LOW_STOCK_TILE, 'Remove');
		expect(remove).not.toHaveBeenCalled();
		fireEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Remove' }));

		await waitFor(() =>
			expect(screen.queryByRole('article', { name: LOW_STOCK_TILE.title })).toBeNull(),
		);
		expect(remove).toHaveBeenCalledWith(LOW_STOCK_TILE.id);
		expect(screen.getByText('Tile removed')).toBeTruthy();
		expect(screen.getByText('1 of 24 tiles')).toBeTruthy();
	});

	it('opens the query that produced a tile, with the way back to its conversation', async () => {
		show();

		await openMenu(ORDERS_BY_STATUS, 'Open query');

		const dialog = screen.getByRole('dialog');
		const query = within(dialog).getByRole('region', { name: 'Semantic query' });
		expect(within(query).getByText('Table').nextElementSibling?.textContent).toBe(
			'sales_orders',
		);
		expect(within(query).getByText('MetricFlow SQL')).toBeTruthy();
		expect(query.textContent).toContain(
			'AGG("order_count") AS "order_count" FROM "sales_orders"',
		);
		expect(within(query).getByText('Compiled SQL')).toBeTruthy();
		expect(query.textContent).toContain('COUNT(DISTINCT "order_id")');
		expect(query.textContent).toContain('2025-03-01 to 2025-03-31');
		expect(dialog.textContent).toContain('Added by scientist on Dec 1, 2026');
		const link = within(dialog).getByRole('link', {
			name: 'Open the conversation it came from',
		});
		expect(link.getAttribute('href')).toBe(
			`/chat?focus=${ORDERS_BY_STATUS.source!.conversation_id}&message=${ORDERS_BY_STATUS.source!.message_id}`,
		);
	});

	it('says whose conversation a tile came from when the member cannot open it', async () => {
		show();

		await openMenu(LOW_STOCK_TILE, 'Open query');

		const dialog = screen.getByRole('dialog');
		expect(within(dialog).queryByRole('link')).toBeNull();
		expect(dialog.textContent).toContain(
			'It came from a conversation of owner, which only they can open.',
		);
	});
});
