// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useMemo, useState } from 'react';
import Markdown, { type Components } from 'react-markdown';
import { Link, useSearchParams } from 'react-router';
import remarkGfm from 'remark-gfm';
import { useQuery, useQueryClient } from '@tanstack/react-query';

import { contextApi } from '@/api/context';
import { EmptyState } from '@/common/EmptyState';
import { Icon, IconName } from '@/common/icons';
import { SkeletonRows } from '@/common/Skeleton';
import { Permission } from '@/enums/auth';
import { EmptyStateVariant } from '@/enums/emptyState';
import { useMe } from '@/hooks/useMe';
import {
	contextHref,
	contextTree,
	fileName,
	FIRST_FILE,
	GENERATED_FOLDER,
	linkedFile,
	type ContextFolder,
} from '@/lib/data/context-tree';
import { t } from '@/lib/i18n';
import type { ContextTree, ContextTreeBody } from '@/types/context';

export const CONTEXT_TREE_KEY = ['context', 'tree'] as const;

const readTree = async (): Promise<ContextTree> => {
	const res = await contextApi.tree();
	if (res.error) throw new Error(res.message ?? t('data.context.loadFailed'));
	return res.data;
};

const readFile = async (path: string): Promise<ContextTreeBody> => {
	const res = await contextApi.treeFile(path);
	if (res.error) throw new Error(res.message ?? t('data.context.fileFailed'));
	return res.data;
};

const ROW = 'flex w-full gap-1.5 rounded px-2 py-1 text-left text-sm hover:bg-muted';

type FolderProps = {
	folder: ContextFolder;
	open: string | null;
	depth: number;
};

const Folder = ({ folder, open, depth }: FolderProps) => {
	const [expanded, setExpanded] = useState(true);
	return (
		<li>
			<button
				type="button"
				aria-expanded={expanded}
				onClick={() => setExpanded((was) => !was)}
				className={`${ROW} items-center font-medium text-foreground`}
			>
				<Icon
					name={expanded ? IconName.ChevronDown : IconName.ChevronRight}
					className="h-3.5 w-3.5 shrink-0 text-muted-foreground"
				/>
				<Icon name={IconName.Folder} className="h-4 w-4 shrink-0 text-muted-foreground" />
				{depth === 0 ? `/${folder.name}/` : folder.name}
			</button>
			{expanded && folder.path === GENERATED_FOLDER && (
				<p className="pb-1 pl-7 pr-2 text-xs text-muted-foreground">
					{t('data.context.generated')}
				</p>
			)}
			{expanded && (
				<ul className="pl-3">
					{folder.folders.map((sub) => (
						<Folder key={sub.path} folder={sub} open={open} depth={depth + 1} />
					))}
					{folder.files.map((file) => (
						<li key={file.path}>
							<Link
								to={contextHref(file.path)}
								aria-current={file.path === open ? 'page' : undefined}
								title={`/${file.path}`}
								className={`${ROW} items-start ${
									file.path === open
										? 'bg-primary/10 font-medium text-primary-strong'
										: 'text-foreground'
								}`}
							>
								<Icon
									name={IconName.Document}
									className="mt-0.5 h-4 w-4 shrink-0 text-muted-foreground"
								/>
								<span className="min-w-0 wrap-anywhere">{fileName(file.path)}</span>
							</Link>
						</li>
					))}
				</ul>
			)}
		</li>
	);
};

/** Markdown the agent reads, styled with the theme; links between its files stay in the view. */
const MarkdownFile = ({ path, body }: { path: string; body: string }) => {
	const components: Components = {
		h1: ({ children }) => <h1 className="mb-3 text-xl font-semibold">{children}</h1>,
		h2: ({ children }) => <h2 className="mb-2 mt-5 text-lg font-semibold">{children}</h2>,
		h3: ({ children }) => <h3 className="mb-2 mt-4 text-base font-semibold">{children}</h3>,
		p: ({ children }) => <p className="mb-3 leading-relaxed">{children}</p>,
		ul: ({ children }) => <ul className="mb-3 list-disc space-y-1 pl-5">{children}</ul>,
		ol: ({ children }) => <ol className="mb-3 list-decimal space-y-1 pl-5">{children}</ol>,
		blockquote: ({ children }) => (
			<blockquote className="mb-3 border-l-2 border-border pl-3 text-muted-foreground">
				{children}
			</blockquote>
		),
		code: ({ children }) => (
			<code className="rounded bg-muted px-1 py-0.5 font-mono text-xs">{children}</code>
		),
		pre: ({ children }) => (
			<pre className="mb-3 overflow-x-auto rounded-md bg-muted p-3 text-xs">{children}</pre>
		),
		table: ({ children }) => (
			<div className="mb-3 overflow-x-auto">
				<table className="w-full border-collapse text-sm">{children}</table>
			</div>
		),
		th: ({ children }) => (
			<th className="border border-border bg-muted px-2 py-1 text-left font-medium">
				{children}
			</th>
		),
		td: ({ children }) => <td className="border border-border px-2 py-1">{children}</td>,
		a: ({ href, children }) => {
			const target = href ? linkedFile(path, href) : null;
			if (target != null) {
				return (
					<Link
						to={contextHref(target)}
						className="text-primary underline hover:text-primary-strong"
					>
						{children}
					</Link>
				);
			}
			return (
				<a
					href={href}
					target="_blank"
					rel="noreferrer"
					className="text-primary underline hover:text-primary-strong"
				>
					{children}
				</a>
			);
		},
	};
	return (
		<Markdown remarkPlugins={[remarkGfm]} components={components}>
			{body}
		</Markdown>
	);
};

/**
 * Data > Context: the files the chat agent reads beside the graph, as the
 * newest project copy holds them and as the agent sees them, `/context/`
 * and `/views/`, with the file chosen rendered as Markdown.
 */
export const ContextDataView = () => {
	const [searchParams] = useSearchParams();
	const { can } = useMe();
	const queryClient = useQueryClient();
	const listed = useQuery({ queryKey: CONTEXT_TREE_KEY, queryFn: readTree, staleTime: 0 });
	const files = useMemo(() => listed.data?.files ?? [], [listed.data]);
	const asked = searchParams.get('file');
	const open =
		files.find((file) => file.path === asked)?.path ??
		files.find((file) => file.path === FIRST_FILE)?.path ??
		files[0]?.path ??
		null;
	const body = useQuery({
		queryKey: [...CONTEXT_TREE_KEY, listed.data?.generation, open],
		queryFn: () => readFile(open as string),
		enabled: open != null,
	});
	// A newer copy took the place of the one listed: its files are listed, and this one read, again.
	const replaced =
		body.isError || (body.data != null && body.data.generation !== listed.data?.generation);
	useEffect(() => {
		if (replaced)
			void queryClient.invalidateQueries({ queryKey: CONTEXT_TREE_KEY, exact: true });
	}, [replaced, queryClient]);
	const folders = useMemo(() => contextTree(files), [files]);

	if (listed.isPending) {
		return (
			<div className="p-6" role="status" aria-label={t('data.context.loading')}>
				<SkeletonRows rows={8} />
			</div>
		);
	}
	if (listed.error) {
		return (
			<EmptyState
				variant={EmptyStateVariant.Borderless}
				icon={IconName.Document}
				title={t('data.context.loadFailed')}
				description={listed.error.message}
			/>
		);
	}
	if (files.length === 0) {
		return (
			<EmptyState
				variant={EmptyStateVariant.Borderless}
				icon={IconName.Document}
				title={t('data.context.emptyTitle')}
				description={t('data.context.emptyDescription')}
			/>
		);
	}
	return (
		<div className="flex min-h-0 flex-1">
			<aside className="flex w-72 shrink-0 flex-col gap-2 overflow-y-auto border-r border-border p-3">
				<p className="px-2 text-xs text-muted-foreground">
					{t('data.context.about', { generation: String(listed.data?.generation ?? '') })}
				</p>
				{can(Permission.CatalogEdit) && (
					<Link
						to="/settings/context"
						className="px-2 text-xs font-medium text-primary underline hover:text-primary-strong"
					>
						{t('data.context.edit')}
					</Link>
				)}
				<ul aria-label={t('data.context.treeLabel')}>
					{folders.map((folder) => (
						<Folder key={folder.path} folder={folder} open={open} depth={0} />
					))}
				</ul>
			</aside>
			<main
				className="min-w-0 flex-1 overflow-y-auto px-8 py-6 text-sm text-foreground"
				aria-label={open ?? undefined}
			>
				{open != null && (
					<p className="mb-4 font-mono text-xs text-muted-foreground">/{open}</p>
				)}
				{body.isPending && <SkeletonRows rows={6} />}
				{body.error && <p className="text-destructive-foreground">{body.error.message}</p>}
				{body.data != null && open != null && (
					<MarkdownFile path={open} body={body.data.body} />
				)}
			</main>
		</div>
	);
};
