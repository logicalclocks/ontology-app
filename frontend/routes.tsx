// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { lazy, type ReactNode } from 'react';
import { createHashRouter, Navigate, useSearchParams } from 'react-router';

import { AppShell } from '@/components/AppShell';
import { SettingsPanelLayout } from '@/components/settings/SettingsPanelLayout';
import { Permission } from '@/enums/auth';
import { useMe } from '@/hooks/useMe';

const ChatView = lazy(() =>
	import('@/components/chatPage/ChatView').then((m) => ({ default: m.ChatView })),
);
const DashboardView = lazy(() =>
	import('@/components/dashboardPage/DashboardView').then((m) => ({ default: m.DashboardView })),
);
const DiscoveryView = lazy(() =>
	import('@/components/discoveryPage/DiscoveryView').then((m) => ({ default: m.DiscoveryView })),
);
const TermsView = lazy(() =>
	import('@/components/termsPage/TermsView').then((m) => ({ default: m.TermsView })),
);
const AnalysisView = lazy(() =>
	import('@/components/analysisPage/AnalysisView').then((m) => ({ default: m.AnalysisView })),
);
const ExplorationView = lazy(() =>
	import('@/components/explorationPage/ExplorationView').then((m) => ({
		default: m.ExplorationView,
	})),
);
const DataWorkspaceView = lazy(() =>
	import('@/components/dataPage/DataWorkspaceView').then((m) => ({
		default: m.DataWorkspaceView,
	})),
);
const AnalyticsView = lazy(() =>
	import('@/components/analyticsPage/AnalyticsView').then((m) => ({ default: m.AnalyticsView })),
);
const DocumentsSettingsPage = lazy(() =>
	import('@/pages/settings/documents/DocumentsSettingsPage').then((m) => ({
		default: m.DocumentsSettingsPage,
	})),
);
const SourcesSettingsPage = lazy(() =>
	import('@/pages/settings/sources/SourcesSettingsPage').then((m) => ({
		default: m.SourcesSettingsPage,
	})),
);
const TagsSettingsView = lazy(() =>
	import('@/pages/settings/tags/TagsSettingsView').then((m) => ({
		default: m.TagsSettingsView,
	})),
);
const RulesSettingsPage = lazy(() =>
	import('@/pages/settings/rules/RulesSettingsPage').then((m) => ({
		default: m.RulesSettingsPage,
	})),
);
const PiiSettingsPage = lazy(() =>
	import('@/pages/settings/pii/PiiSettingsPage').then((m) => ({ default: m.PiiSettingsPage })),
);
const SemanticInputPage = lazy(() =>
	import('@/pages/settings/semantic-input/SemanticInputPage').then((m) => ({
		default: m.SemanticInputPage,
	})),
);
const SemanticCompilationPage = lazy(() =>
	import('@/pages/settings/semantic-compilation/SemanticCompilationPage').then((m) => ({
		default: m.SemanticCompilationPage,
	})),
);
const AgentSettingsPage = lazy(() =>
	import('@/pages/settings/agent-settings/AgentSettingsPage').then((m) => ({
		default: m.AgentSettingsPage,
	})),
);
const CypherSettingsPage = lazy(() =>
	import('@/pages/settings/cypher/CypherSettingsPage').then((m) => ({
		default: m.CypherSettingsPage,
	})),
);

/** Every member reads the Documents page; the other settings are an admin's. */
const SettingsIndex = () => {
	const { isAdmin } = useMe();
	return <Navigate to={isAdmin ? 'sources' : 'documents'} replace />;
};

const admin = (page: ReactNode) => <RequireAdmin>{page}</RequireAdmin>;

/** Readers have no chat, so they land on Discovery. */
const HomeRedirect = () => {
	const { can } = useMe();
	return <Navigate to={can(Permission.ChatUse) ? '/chat' : '/discovery'} replace />;
};

export const RequireAdmin = ({ children }: { children: ReactNode }) => {
	const { isAdmin } = useMe();
	return isAdmin ? children : <Navigate to="/" replace />;
};

export const RequirePermission = ({
	permission,
	children,
}: {
	permission: Permission;
	children: ReactNode;
}) => {
	const { can } = useMe();
	return can(permission) ? children : <Navigate to="/" replace />;
};

/**
 * `?q=` is how the top bar's search dialog hands a search over. `?n=` is a
 * one-off token per hand-over, so handing over the term already on screen is
 * still a navigation the view can tell apart.
 */
const DiscoveryPage = () => {
	const [searchParams] = useSearchParams();
	return (
		<DiscoveryView
			initialQuery={searchParams.get('q') ?? ''}
			handoverId={searchParams.get('n') ?? ''}
		/>
	);
};

export const router = createHashRouter([
	{
		element: <AppShell />,
		children: [
			{ index: true, element: <HomeRedirect /> },
			{
				path: 'chat',
				element: (
					<RequirePermission permission={Permission.ChatUse}>
						<ChatView />
					</RequirePermission>
				),
			},
			{
				path: 'dashboard',
				element: (
					<RequirePermission permission={Permission.ChatUse}>
						<DashboardView />
					</RequirePermission>
				),
			},
			{ path: 'discovery', element: <DiscoveryPage /> },
			{ path: 'terms', element: <TermsView /> },
			{ path: 'analysis', element: <AnalysisView /> },
			{ path: 'exploration', element: <ExplorationView /> },
			{ path: 'data', element: <DataWorkspaceView /> },
			{
				path: 'analytics',
				element: (
					<RequireAdmin>
						<AnalyticsView />
					</RequireAdmin>
				),
			},
			{
				path: 'settings',
				element: <SettingsPanelLayout />,
				children: [
					{ index: true, element: <SettingsIndex /> },
					{ path: 'sources', element: admin(<SourcesSettingsPage />) },
					{ path: 'documents', element: <DocumentsSettingsPage /> },
					{ path: 'tags', element: admin(<TagsSettingsView />) },
					{ path: 'rules', element: admin(<RulesSettingsPage />) },
					{ path: 'pii', element: admin(<PiiSettingsPage />) },
					{ path: 'semantic-input', element: admin(<SemanticInputPage />) },
					{
						path: 'semantic-compilation',
						element: admin(<SemanticCompilationPage />),
					},
					{ path: 'agent-settings', element: admin(<AgentSettingsPage />) },
					{
						path: 'cypher',
						element: (
							<RequirePermission permission={Permission.CypherQuery}>
								<CypherSettingsPage />
							</RequirePermission>
						),
					},
				],
			},
			{ path: '*', element: <Navigate to="/" replace /> },
		],
	},
]);
