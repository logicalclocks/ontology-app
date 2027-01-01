// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { lazy, Suspense, type ReactNode } from 'react';
import { createHashRouter, Navigate, useParams, useSearchParams } from 'react-router';

import { PageError } from '@/common/PageError';
import { AppShell } from '@/components/AppShell';
import { SettingsPanelLayout } from '@/components/settings/SettingsPanelLayout';
import { Permission } from '@/enums/auth';
import { DocumentsTab } from '@/enums/documents';
import { useMe } from '@/hooks/useMe';
import { DOCUMENTS_VIEW, documentsHref, kindFilterOf } from '@/lib/documents';

const ChatPage = lazy(() =>
	import('@/components/chatPage/ChatPage').then((m) => ({ default: m.ChatPage })),
);
const AnswerView = lazy(() =>
	import('@/components/chatPage/AnswerView').then((m) => ({ default: m.AnswerView })),
);
const ChangeView = lazy(() =>
	import('@/components/chatPage/ChangeView').then((m) => ({ default: m.ChangeView })),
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
const LanguageSettingsPage = lazy(() =>
	import('@/pages/settings/language/LanguageSettingsPage').then((m) => ({
		default: m.LanguageSettingsPage,
	})),
);
const ContextSettingsPage = lazy(() =>
	import('@/pages/settings/context/ContextSettingsPage').then((m) => ({
		default: m.ContextSettingsPage,
	})),
);
const CypherSettingsPage = lazy(() =>
	import('@/pages/settings/cypher/CypherSettingsPage').then((m) => ({
		default: m.CypherSettingsPage,
	})),
);

/**
 * The settings are an admin's, Context an editor's and Cypher its holders'.
 * A member with none lands on Data > Documents, which this index once opened.
 */
export const SettingsIndex = () => {
	const { isAdmin, can } = useMe();
	if (isAdmin) return <Navigate to="sources" replace />;
	if (can(Permission.CatalogEdit)) return <Navigate to="context" replace />;
	if (can(Permission.CypherQuery)) return <Navigate to="cypher" replace />;
	return <Navigate to={DOCUMENTS_VIEW} replace />;
};

/**
 * Settings > Documents moved to Data > Documents: a link to it, to its
 * Extracted items tab or to one of its documents, opens the same there.
 */
export const SettingsDocumentsRedirect = () => {
	const [searchParams] = useSearchParams();
	const { documentId } = useParams();
	const file = documentId ?? searchParams.get('document') ?? searchParams.get('file');
	const tab =
		searchParams.get('tab') === 'items'
			? DocumentsTab.Items
			: file
				? DocumentsTab.Files
				: undefined;
	return (
		<Navigate
			to={documentsHref({ tab, kind: kindFilterOf(searchParams.get('kind')), file })}
			replace
		/>
	);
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
			{
				// A page that fails keeps the shell around it, so the member can go elsewhere.
				errorElement: <PageError />,
				children: [
					{ index: true, element: <HomeRedirect /> },
					{
						path: 'chat',
						element: (
							<RequirePermission permission={Permission.ChatUse}>
								<ChatPage />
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
							{ path: 'documents', element: <SettingsDocumentsRedirect /> },
							{
								path: 'documents/:documentId',
								element: <SettingsDocumentsRedirect />,
							},
							{ path: 'tags', element: admin(<TagsSettingsView />) },
							{ path: 'rules', element: admin(<RulesSettingsPage />) },
							{ path: 'pii', element: admin(<PiiSettingsPage />) },
							{ path: 'semantic-input', element: admin(<SemanticInputPage />) },
							{
								path: 'semantic-compilation',
								element: admin(<SemanticCompilationPage />),
							},
							{ path: 'agent-settings', element: admin(<AgentSettingsPage />) },
							{ path: 'language', element: admin(<LanguageSettingsPage />) },
							{
								path: 'context',
								element: (
									<RequirePermission permission={Permission.CatalogEdit}>
										<ContextSettingsPage />
									</RequirePermission>
								),
							},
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
		],
	},
	{
		// Outside the shell: the agent's chat page frames it under a reply.
		path: 'answer/:conversationId/:messageId',
		element: (
			<Suspense fallback={null}>
				<AnswerView />
			</Suspense>
		),
	},
	{
		// Outside the shell too: that page frames it as the dialog under a proposal.
		// No guard here: outside the shell the role is not known yet, and the server decides.
		path: 'change/:changeId',
		element: (
			<Suspense fallback={null}>
				<ChangeView />
			</Suspense>
		),
	},
]);
