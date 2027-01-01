// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Link, useLocation } from 'react-router';

import { tabClass } from '@/common/Tabs';
import { Permission } from '@/enums/auth';
import { useMe } from '@/hooks/useMe';
import { t, type TextKey } from '@/lib/i18n';

/** A tab for admins, or for the holders of `permission`. */
type NavItem = { labelKey: TextKey; href: string; permission?: Permission };

const NAV_ITEMS: NavItem[] = [
	{ labelKey: 'common.settingsNav.sources', href: '/settings/sources' },
	{ labelKey: 'common.settingsNav.tags', href: '/settings/tags' },
	{ labelKey: 'common.settingsNav.rules', href: '/settings/rules' },
	{ labelKey: 'common.settingsNav.pii', href: '/settings/pii' },
	{ labelKey: 'common.settingsNav.semanticInput', href: '/settings/semantic-input' },
	{ labelKey: 'common.settingsNav.semanticCompilation', href: '/settings/semantic-compilation' },
	{ labelKey: 'common.settingsNav.agent', href: '/settings/agent-settings' },
	{ labelKey: 'common.settingsNav.language', href: '/settings/language' },
	{
		labelKey: 'common.settingsNav.context',
		href: '/settings/context',
		permission: Permission.CatalogEdit,
	},
	{
		labelKey: 'common.settingsNav.cypher',
		href: '/settings/cypher',
		permission: Permission.CypherQuery,
	},
];

export const SettingsNav = () => {
	const { pathname } = useLocation();
	const { isAdmin, can } = useMe();

	return (
		<nav
			className="flex flex-wrap items-center gap-x-1 gap-y-1"
			aria-label={t('common.settingsNav.label')}
		>
			{NAV_ITEMS.filter(
				(item) => isAdmin || (item.permission != null && can(item.permission)),
			).map((item) => {
				const selected = pathname === item.href || pathname.startsWith(`${item.href}/`);
				return (
					<Link
						key={item.href}
						to={item.href}
						aria-current={selected ? 'page' : undefined}
						className={tabClass(selected)}
					>
						{t(item.labelKey)}
					</Link>
				);
			})}
		</nav>
	);
};
