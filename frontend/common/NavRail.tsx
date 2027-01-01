// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Link, useLocation } from 'react-router';

import { Button } from '@/common/Button';
import { Icon, IconName } from '@/common/icons';
import { Tooltip } from '@/common/Tooltip';
import { ButtonTheme, Size } from '@/enums/button';
import { Permission } from '@/enums/auth';
import { useMe } from '@/hooks/useMe';
import { useRememberedFlag } from '@/hooks/useRememberedFlag';
import { t, type TextKey } from '@/lib/i18n';

type NavItem = {
	icon: IconName;
	href: string;
	labelKey: TextKey;
	adminOnly?: boolean;
	/** Shown to a member who holds any of them. */
	permissions?: Permission[];
};

const navItems: NavItem[] = [
	{
		icon: IconName.ChatBubble,
		href: '/chat',
		labelKey: 'common.nav.chat',
		permissions: [Permission.ChatUse],
	},
	// Tiles show data, as chat answers do: for the members who may chat.
	{
		icon: IconName.Dashboard,
		href: '/dashboard',
		labelKey: 'common.nav.dashboard',
		permissions: [Permission.ChatUse],
	},
	{ icon: IconName.Discovery, href: '/discovery', labelKey: 'common.nav.discovery' },
	{ icon: IconName.Terms, href: '/terms', labelKey: 'common.nav.terms' },
	{ icon: IconName.ChartBar, href: '/analysis', labelKey: 'common.nav.analysis' },
	{ icon: IconName.Exploration, href: '/exploration', labelKey: 'common.nav.exploration' },
	{ icon: IconName.Database, href: '/data', labelKey: 'common.nav.data' },
	{
		icon: IconName.ChartLine,
		href: '/analytics',
		labelKey: 'common.nav.analytics',
		adminOnly: true,
	},
	// A member who is not an admin has only the Context and Cypher tabs there, if any.
	{
		icon: IconName.Settings,
		href: '/settings',
		labelKey: 'common.nav.settings',
		permissions: [Permission.CatalogEdit, Permission.CypherQuery],
	},
];

const COLLAPSED_KEY = 'ontology.nav.collapsed';
// Below this width the navigation starts as icons, leaving the page the room.
const WIDE_PX = 1024;

/**
 * The app's sections, as the Hopsworks side navigation lists them: icon and
 * name, the current one marked, collapsible to a rail of icons whose names
 * show beside them.
 */
export const NavRail = () => {
	const { pathname } = useLocation();
	const { isAdmin, can } = useMe();
	const [collapsed, toggle] = useRememberedFlag(COLLAPSED_KEY, () => window.innerWidth < WIDE_PX);
	const visibleItems = navItems.filter(
		(item) =>
			(!item.adminOnly || isAdmin) &&
			(item.permissions == null || item.permissions.some((permission) => can(permission))),
	);

	return (
		<nav
			aria-label={t('common.nav.label')}
			className={`flex h-full shrink-0 flex-col border-r border-sidebar-border bg-sidebar text-sidebar-foreground transition-[width] duration-200 ease-out ${
				collapsed ? 'w-12' : 'w-52'
			}`}
		>
			<div
				className={`flex h-12 shrink-0 items-center ${collapsed ? 'justify-center' : 'px-2'}`}
			>
				<Button
					theme={ButtonTheme.IconNeutral}
					size={Size.SMALL}
					iconOnly
					onClick={toggle}
					aria-label={collapsed ? t('common.nav.expand') : t('common.nav.collapse')}
				>
					<Icon name={IconName.PanelLeft} />
				</Button>
			</div>
			<ul
				className={`flex min-h-0 flex-1 flex-col gap-1 overflow-y-auto pb-3 ${collapsed ? 'items-center' : 'px-2'}`}
			>
				{visibleItems.map((item) => {
					const isActive = pathname.startsWith(item.href);
					const link = (
						<Link
							to={item.href}
							aria-current={isActive ? 'page' : undefined}
							className={`flex h-8 shrink-0 items-center gap-2 rounded-md text-sm outline-none transition-colors focus-visible:ring-2 focus-visible:ring-sidebar-ring ${
								collapsed ? 'w-8 justify-center' : 'w-full px-2'
							} ${
								isActive
									? 'bg-sidebar-accent font-medium text-sidebar-accent-foreground'
									: 'text-sidebar-foreground hover:bg-sidebar-accent hover:text-sidebar-accent-foreground'
							}`}
						>
							<Icon name={item.icon} className="size-4 shrink-0" />
							<span className={collapsed ? 'sr-only' : 'truncate'}>
								{t(item.labelKey)}
							</span>
						</Link>
					);
					return (
						<li key={item.href} className={collapsed ? undefined : 'w-full'}>
							{collapsed ? (
								<Tooltip content={t(item.labelKey)} side="right">
									{link}
								</Tooltip>
							) : (
								link
							)}
						</li>
					);
				})}
			</ul>
		</nav>
	);
};
