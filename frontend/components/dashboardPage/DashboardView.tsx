// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useState } from 'react';
import { useNavigate } from 'react-router';

import { dashboardApi } from '@/api/dashboard';
import { Button } from '@/common/Button';
import { EmptyState } from '@/common/EmptyState';
import { Icon, IconName } from '@/common/icons';
import { notify } from '@/common/notifier';
import { PageHeader } from '@/common/PageHeader';
import { SkeletonCard } from '@/common/Skeleton';
import { ButtonTheme, Size } from '@/enums/button';
import { EmptyStateVariant } from '@/enums/emptyState';
import { t } from '@/lib/i18n';
import type { Dashboard, DashboardTile } from '@/types/dashboard';
import { TileCard } from './TileCard';
import { TileQueryModal } from './TileQueryModal';

// As many columns as fit tiles at least 28rem wide; one column in a narrow window.
const GRID_CLASS = 'grid gap-4 grid-cols-[repeat(auto-fill,minmax(min(100%,28rem),1fr))]';

const withTile = (dashboard: Dashboard | null, tile: DashboardTile): Dashboard | null =>
	dashboard && {
		...dashboard,
		tiles: dashboard.tiles.map((each) => (each.id === tile.id ? tile : each)),
	};

/**
 * The system's dashboard: the chat answers its members saved, each as a tile
 * with its chart or table, refreshed by running its semantic query again. A
 * tile's rows are read as the member, so each member has their own result.
 */
export const DashboardView = () => {
	const navigate = useNavigate();
	const [dashboard, setDashboard] = useState<Dashboard | null>(null);
	const [error, setError] = useState<string | null>(null);
	const [refreshing, setRefreshing] = useState<ReadonlySet<string>>(new Set());
	const [refreshingAll, setRefreshingAll] = useState(false);
	const [queryOf, setQueryOf] = useState<string | null>(null);

	// Counts the reads asked for: Retry asks for another.
	const [attempt, setAttempt] = useState(0);

	/** Runs one tile's query; resolves to the tile as it is now, or why it could not be asked. */
	const refresh = useCallback(
		async (id: string): Promise<{ tile: DashboardTile } | { failure: string }> => {
			setRefreshing((prev) => new Set(prev).add(id));
			const res = await dashboardApi.refreshTile(id);
			setRefreshing((prev) => {
				const next = new Set(prev);
				next.delete(id);
				return next;
			});
			if (res.error) {
				return { failure: res.message ?? t('dashboard.errors.refreshFailed') };
			}
			setDashboard((prev) => withTile(prev, res.data));
			return { tile: res.data };
		},
		[],
	);

	useEffect(() => {
		let active = true;
		void dashboardApi.get().then(async (res) => {
			if (!active) return;
			if (res.error) {
				setError(res.message ?? t('dashboard.errors.loadFailed'));
				return;
			}
			setDashboard(res.data);
			// A tile the member never ran has no result of theirs: each is run
			// now, one at a time. One that cannot be asked (no member token, the
			// dashboard busy) leaves the rest to the member's own Refresh.
			for (const tile of res.data.tiles) {
				if (tile.result != null || tile.refresh_error != null) continue;
				if (!active) return;
				const outcome = await refresh(tile.id);
				if ('failure' in outcome) return;
			}
		});
		return () => {
			active = false;
		};
	}, [attempt, refresh]);

	const retry = () => {
		setError(null);
		setAttempt((count) => count + 1);
	};

	const dropTile = (id: string) =>
		setDashboard(
			(prev) => prev && { ...prev, tiles: prev.tiles.filter((each) => each.id !== id) },
		);

	const refreshOne = async (tile: DashboardTile) => {
		const outcome = await refresh(tile.id);
		if ('failure' in outcome) {
			notify.error(t('dashboard.notify.refreshFailed'), outcome.failure);
		} else if (outcome.tile.refresh_error) {
			notify.error(t('dashboard.notify.notCurrent'), outcome.tile.refresh_error.message);
		} else {
			notify.success(t('dashboard.notify.refreshed'), outcome.tile.title);
		}
	};

	const refreshAll = async () => {
		if (dashboard == null) return;
		setRefreshingAll(true);
		const waiting = dashboard.tiles.map((tile) => tile.id);
		let current = 0;
		let stale = 0;
		// As many at a time as the app runs: more would only wait for their turn there.
		const worker = async () => {
			for (let id = waiting.shift(); id != null; id = waiting.shift()) {
				const outcome = await refresh(id);
				if ('tile' in outcome && outcome.tile.refresh_error == null) current += 1;
				else stale += 1;
			}
		};
		const workers = Math.max(1, Math.min(dashboard.limits.refreshes, waiting.length));
		await Promise.all(Array.from({ length: workers }, worker));
		setRefreshingAll(false);
		if (stale === 0) {
			notify.success(
				t('dashboard.notify.allRefreshed'),
				t('dashboard.notify.allCurrent', { count: current }),
			);
		} else {
			notify.error(
				t('dashboard.notify.someNotCurrent'),
				t('dashboard.notify.someRefreshed', {
					count: current,
					tiles: t('dashboard.tiles.count', { count: current + stale }),
				}),
			);
		}
	};

	const rename = async (tile: DashboardTile, title: string) => {
		const res = await dashboardApi.renameTile(tile.id, title);
		if (res.error) {
			notify.error(t('dashboard.notify.renameFailed'), res.message);
			return;
		}
		// A rename answers without the result, which the tile goes on showing.
		setDashboard(
			(prev) =>
				prev && {
					...prev,
					tiles: prev.tiles.map((each) =>
						each.id === tile.id ? { ...each, title: res.data.title } : each,
					),
				},
		);
		notify.success(t('dashboard.notify.renamed'), res.data.title);
	};

	const remove = async (tile: DashboardTile) => {
		const res = await dashboardApi.removeTile(tile.id);
		if (res.error) {
			notify.error(t('dashboard.notify.removeFailed'), res.message);
			return;
		}
		dropTile(tile.id);
		notify.success(t('dashboard.notify.removed'), tile.title);
	};

	const tiles = dashboard?.tiles ?? [];
	const busy = refreshingAll || refreshing.size > 0;

	return (
		<div className="flex h-full w-full flex-col bg-background">
			<PageHeader
				title={t('dashboard.page.title')}
				icon={IconName.Dashboard}
				description={t('dashboard.page.description')}
				actions={
					tiles.length > 0 && dashboard != null ? (
						<>
							<span className="text-xs text-muted-foreground">
								{t('dashboard.page.tileCount', {
									count: tiles.length,
									limit: dashboard.limits.tiles,
								})}
							</span>
							<Button
								theme={ButtonTheme.Secondary}
								size={Size.REGULAR}
								onClick={() => void refreshAll()}
								loading={refreshingAll}
								disabled={busy}
							>
								{!refreshingAll && <Icon name={IconName.Refresh} />}
								{t('dashboard.page.refreshAll')}
							</Button>
						</>
					) : undefined
				}
			/>

			<div className="min-h-0 flex-1 overflow-y-auto px-5 py-5">
				{dashboard == null && error == null && (
					<div
						className={GRID_CLASS}
						role="status"
						aria-label={t('dashboard.page.loading')}
					>
						<SkeletonCard rows={5} />
						<SkeletonCard rows={5} />
					</div>
				)}

				{error != null && (
					<EmptyState
						variant={EmptyStateVariant.Borderless}
						icon={IconName.Warning}
						title={t('dashboard.errors.loadTitle')}
						description={error}
						action={{
							label: t('common.actions.retry'),
							onClick: retry,
							theme: ButtonTheme.Secondary,
						}}
					/>
				)}

				{dashboard != null && error == null && tiles.length === 0 && (
					<EmptyState
						variant={EmptyStateVariant.Dashed}
						icon={IconName.Dashboard}
						title={t('dashboard.empty.title')}
						description={t('dashboard.empty.description')}
						action={{
							label: t('dashboard.empty.openChat'),
							icon: IconName.ChatBubble,
							onClick: () => navigate('/chat'),
						}}
					/>
				)}

				{error == null && tiles.length > 0 && (
					<div className={GRID_CLASS}>
						{tiles.map((tile) => (
							<TileCard
								key={tile.id}
								tile={tile}
								refreshing={refreshing.has(tile.id)}
								onRefresh={() => void refreshOne(tile)}
								onOpenQuery={() => setQueryOf(tile.id)}
								onRename={(title) => void rename(tile, title)}
								onRemove={() => void remove(tile)}
							/>
						))}
					</div>
				)}
			</div>

			<TileQueryModal
				tile={tiles.find((tile) => tile.id === queryOf) ?? null}
				onClose={() => setQueryOf(null)}
			/>
		</div>
	);
};
