// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { useState, type ReactNode } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Link } from 'react-router';

import { documentsApi } from '@/api/documents';
import { Button } from '@/common/Button';
import { CHECKBOX_CLASS } from '@/common/fieldClasses';
import { formatDate } from '@/common/date';
import { Icon, IconName } from '@/common/icons';
import { notify } from '@/common/notifier';
import { SkeletonRows } from '@/common/Skeleton';
import { keptLabel } from '@/components/documents/DeleteDocuments';
import { StateBadge } from '@/components/documents/DocumentRows';
import { ReviewStateChip } from '@/components/documents/ReviewStateChip';
import { Permission } from '@/enums/auth';
import { ButtonTheme, Size } from '@/enums/button';
import {
	AppClassificationState,
	DocumentKind,
	DocumentState,
	DocumentsTab,
	KindFilter,
	ReviewState,
} from '@/enums/documents';
import { useMe } from '@/hooks/useMe';
import {
	appClassificationText,
	documentsHref,
	extractionNote,
	fileName,
	itemTitle,
	kindsLabel,
} from '@/lib/documents';
import { formatNumber, t, type TextKey } from '@/lib/i18n';
import { documentQueries } from '@/lib/queries/documents';
import type { DocumentItem, DocumentSummary, DocumentsEntryView } from '@/types/documents';

const KIND_LABEL: Record<DocumentKind, TextKey> = {
	[DocumentKind.Glossary]: 'documents.kind.glossary',
	[DocumentKind.Guide]: 'documents.kind.guide',
	[DocumentKind.Policy]: 'documents.kind.policy',
	[DocumentKind.Other]: 'documents.kind.other',
};

/** `other` stands alone: choosing it clears the others, and choosing another clears it. */
const withKind = (current: string[], kind: string, checked: boolean): string[] => {
	if (!checked) return current.filter((other) => other !== kind);
	if (kind === DocumentKind.Other) return [kind];
	return [...current.filter((other) => other !== DocumentKind.Other), kind];
};

const pagesText = (document: DocumentSummary): string | null => {
	if (document.pages == null) return null;
	if (document.pages === 0) return t('documents.details.noPages');
	return t('documents.details.pages', {
		count: document.pages,
		withText: document.pages_with_text ?? 0,
		scanned: document.pages_scanned ?? 0,
		skipped: document.pages_skipped ?? 0,
		failed: document.pages_failed ?? 0,
	});
};

/** A file without pages, or one whose pages all have text or were scanned, has nothing to scan. */
const hasPagesToScan = (document: DocumentSummary): boolean =>
	document.pages !== 0 && !(document.pages_skipped === 0 && document.pages_failed === 0);

const REVIEW_COUNT = {
	[ReviewState.Extracted]: 'documents.reviewCount.extracted',
	[ReviewState.Certified]: 'documents.reviewCount.certified',
	[ReviewState.Rejected]: 'documents.reviewCount.rejected',
} as const;

const statementsText = (items: DocumentSummary['items']): string =>
	[ReviewState.Extracted, ReviewState.Certified, ReviewState.Rejected]
		.filter((state) => items[state] != null)
		.map((state) => t(REVIEW_COUNT[state], { count: items[state] ?? 0 }))
		.join(' · ');

/** What a document states, by kind, in the order the panel lists them. */
const STATEMENT_GROUPS: { labelKey: TextKey; kinds: string[] }[] = [
	{ labelKey: 'documents.statements.terms', kinds: ['Term'] },
	{ labelKey: 'documents.statements.acronyms', kinds: ['Acronym'] },
	{ labelKey: 'documents.statements.isA', kinds: ['IS_A'] },
	{ labelKey: 'documents.statements.partOf', kinds: ['PART_OF'] },
	{ labelKey: 'documents.statements.processes', kinds: ['Process'] },
	{ labelKey: 'documents.statements.steps', kinds: ['Step'] },
	{ labelKey: 'documents.statements.roles', kinds: ['Role'] },
	{ labelKey: 'documents.statements.systems', kinds: ['System'] },
	{ labelKey: 'documents.statements.businessRules', kinds: ['BusinessRule'] },
	{
		labelKey: 'documents.statements.otherRelationships',
		kinds: ['RELATED_TO', 'PERFORMS', 'USES', 'ABOUT', 'SAME_AS'],
	},
	{ labelKey: 'documents.statements.addedToTerms', kinds: ['addition'] },
];

const semanticNode = (id: string | null | undefined): string | null =>
	id ? `/exploration?semanticId=${encodeURIComponent(id)}` : null;

/**
 * Where the app shows a statement: a Term on the Terms page, a hierarchy in
 * the Taxonomy view, a process and its steps in the Processes view, the
 * other nodes and relationships on the Semantic layer. Null for an acronym,
 * which no page shows on its own.
 */
export const statementHref = (item: DocumentItem): string | null => {
	switch (item.kind) {
		case 'Term':
			return `/terms?focus=${encodeURIComponent(item.id)}`;
		case 'addition':
			return item.target?.id ? `/terms?focus=${encodeURIComponent(item.target.id)}` : null;
		case 'IS_A':
		case 'PART_OF':
			return '/exploration?view=taxonomy';
		case 'Process':
		case 'Step':
		case 'PERFORMS':
		case 'USES':
			return '/exploration?view=processes';
		case 'Role':
		case 'System':
		case 'BusinessRule':
			return semanticNode(item.id);
		case 'RELATED_TO':
		case 'SAME_AS':
		case 'ABOUT':
			return semanticNode(item.source?.id);
		default:
			return null;
	}
};

const LINK_CLASS =
	'font-medium text-primary-strong underline-offset-2 hover:underline focus-visible:underline outline-none';

type KindsEditorProps = {
	document: DocumentSummary;
	onSaved: (document: DocumentSummary) => void;
};

const KindsEditor = ({ document, onSaved }: KindsEditorProps) => {
	const [kinds, setKinds] = useState<string[]>(document.kinds);
	const [busy, setBusy] = useState(false);
	const [error, setError] = useState<string | null>(null);
	const changed =
		kinds.length !== document.kinds.length ||
		kinds.some((kind) => !document.kinds.includes(kind));

	const save = async (next: string[] | null) => {
		setBusy(true);
		const res = await documentsApi.setKinds(document.id, next);
		setBusy(false);
		if (res.error || res.data == null) {
			setError(res.message ?? t('documents.details.kindsNotSaved'));
			return;
		}
		setError(null);
		setKinds(res.data.kinds);
		onSaved(res.data);
		notify.success(
			t('documents.details.kindsSaved'),
			t('documents.details.kindsSavedDetail', {
				name: res.data.name ?? t('documents.details.theDocument'),
			}),
		);
	};

	return (
		<div className="space-y-1">
			<div
				role="group"
				aria-label={t('documents.details.readAs')}
				className="flex flex-wrap items-center gap-3"
			>
				{Object.values(DocumentKind).map((kind) => (
					<label
						key={kind}
						className="flex cursor-pointer items-center gap-1.5 text-foreground"
					>
						<input
							type="checkbox"
							checked={kinds.includes(kind)}
							disabled={busy}
							onChange={(event) =>
								setKinds((current) => withKind(current, kind, event.target.checked))
							}
							className={CHECKBOX_CLASS}
						/>
						{t(KIND_LABEL[kind])}
					</label>
				))}
				<Button
					theme={ButtonTheme.Soft}
					size={Size.SMALL}
					type="button"
					disabled={busy || !changed}
					aria-label={t('documents.details.saveKindsOf', {
						name: document.name ?? document.path,
					})}
					onClick={() => save(kinds)}
				>
					{t('documents.details.saveKinds')}
				</Button>
				{document.kinds_set_by != null && (
					<Button
						theme={ButtonTheme.Minimal}
						size={Size.SMALL}
						type="button"
						disabled={busy}
						onClick={() => save(null)}
					>
						{t('documents.details.useEntryKinds')}
					</Button>
				)}
			</div>
			{error && (
				<p role="alert" className="text-xs text-destructive-foreground">
					{error}
				</p>
			)}
		</div>
	);
};

const Field = ({ label, children }: { label: string; children: ReactNode }) => (
	<>
		<dt className="text-muted-foreground">{label}</dt>
		<dd className="min-w-0 wrap-anywhere text-foreground">{children}</dd>
	</>
);

const Statements = ({ documentId }: { documentId: string }) => {
	const query = { document_id: documentId };
	const { data, error, isPending } = useQuery({
		queryKey: ['document-items', query],
		queryFn: async (): Promise<DocumentItem[]> => {
			const res = await documentsApi.items(query);
			if (res.error) throw new Error(res.message ?? t('documents.details.statementsFailed'));
			return res.data ?? [];
		},
	});
	if (isPending) return <SkeletonRows rows={2} />;
	if (error != null)
		return (
			<p role="alert" className="text-xs text-destructive-foreground">
				{error.message}
			</p>
		);
	const groups = STATEMENT_GROUPS.map((group) => ({
		...group,
		items: (data ?? []).filter((item) => group.kinds.includes(item.kind)),
	})).filter((group) => group.items.length > 0);
	if (groups.length === 0)
		return (
			<p className="text-xs text-muted-foreground">{t('documents.details.statesNothing')}</p>
		);
	return (
		<ul aria-label={t('documents.details.whatItStates')} className="space-y-1">
			{groups.map((group) => (
				<li key={group.labelKey}>
					<details className="group rounded-md border border-border">
						<summary className="flex cursor-pointer items-center gap-2 px-2 py-1 text-xs font-medium text-foreground">
							<Icon
								name={IconName.ChevronRight}
								className="size-3.5 shrink-0 text-muted-foreground transition-transform group-open:rotate-90"
							/>
							{t(group.labelKey)}
							<span className="text-muted-foreground tabular-nums">
								{group.items.length}
							</span>
						</summary>
						<ul
							aria-label={t(group.labelKey)}
							className="space-y-1 border-t border-border px-2 py-1.5"
						>
							{group.items.map((item) => {
								const href = statementHref(item);
								const title = itemTitle(item) || item.id;
								return (
									<li
										key={`${item.kind}-${item.id}`}
										className="flex flex-wrap items-center gap-2 text-xs"
									>
										{href != null ? (
											<Link to={href} className={LINK_CLASS}>
												{title}
											</Link>
										) : (
											<span className="text-foreground">{title}</span>
										)}
										<ReviewStateChip state={item.state} />
									</li>
								);
							})}
						</ul>
					</details>
				</li>
			))}
		</ul>
	);
};

type DocumentDetailsProps = {
	document: DocumentSummary;
	/** The entry that owns it; null when none does. */
	entry: DocumentsEntryView | null;
	/** The kind filter its links to Data > Documents keep. */
	kind?: KindFilter;
	onClose?: () => void;
};

/**
 * One indexed file: where it is, its entry, how far it got into the
 * ontology and what it states there, each statement linking to where it is
 * shown; and, for a member who may, its kinds and a scan of its pages.
 */
export const DocumentDetails = ({ document, entry, kind, onClose }: DocumentDetailsProps) => {
	const queryClient = useQueryClient();
	const { can } = useMe();
	/** Its file is deleted, or about to be: nothing reads it again, so its kinds and scan are settled. */
	const fileGoing =
		document.state === DocumentState.Deleting || document.state === DocumentState.Deleted;
	const canDecide = can(Permission.CatalogEdit) && !fileGoing;
	const [busy, setBusy] = useState(false);
	const [refusal, setRefusal] = useState<string | null>(null);
	const name = document.name ?? fileName(document.path);
	const pages = pagesText(document);
	const statements = statementsText(document.items);

	const changed = (next: DocumentSummary) =>
		queryClient.setQueryData(documentQueries.list().queryKey, (current) =>
			current?.map((other) => (other.id === next.id ? next : other)),
		);

	const askForAScan = async () => {
		setBusy(true);
		const res = await documentsApi.scan(document.id);
		setBusy(false);
		if (res.error || res.data == null) {
			setRefusal(res.message ?? t('documents.details.scanNotAsked'));
			return;
		}
		setRefusal(null);
		changed(res.data);
		notify.success(
			t('documents.details.scanAskedTitle'),
			t('documents.details.scanAskedDetail', { name }),
		);
	};

	return (
		<section
			aria-label={t('documents.details.label', { name })}
			className="min-w-0 space-y-3 text-xs"
		>
			<header className="flex items-start gap-2">
				<div className="min-w-0 flex-1 space-y-1">
					<h3 className="text-sm font-semibold wrap-anywhere text-foreground">{name}</h3>
					<p className="font-mono text-[11px] wrap-anywhere text-muted-foreground">
						{document.path}
					</p>
				</div>
				{onClose != null && (
					<Button
						theme={ButtonTheme.IconNeutral}
						size={Size.SMALL}
						iconOnly
						type="button"
						aria-label={t('documents.details.close', { name })}
						onClick={onClose}
					>
						<Icon name={IconName.Close} />
					</Button>
				)}
			</header>
			{document.link && (
				<a
					href={document.link}
					target="_blank"
					rel="noopener noreferrer"
					className={`inline-flex items-center gap-1 ${LINK_CLASS}`}
				>
					{t('documents.file.openInFileBrowser')}
					<Icon name={IconName.ExternalLink} className="size-3 shrink-0" />
				</a>
			)}
			<dl className="grid grid-cols-[max-content_minmax(0,1fr)] gap-x-3 gap-y-1">
				<Field label={t('documents.details.readAs')}>
					{canDecide ? (
						<KindsEditor
							key={document.kinds.join(',')}
							document={document}
							onSaved={changed}
						/>
					) : (
						kindsLabel(document.kinds)
					)}
				</Field>
				<Field label={t('documents.details.entry')}>
					{entry != null ? (
						<Link
							to={documentsHref({
								tab: DocumentsTab.Entries,
								kind,
								entry: entry.path,
							})}
							className={`font-mono ${LINK_CLASS}`}
						>
							{entry.path}
						</Link>
					) : fileGoing ? (
						t('documents.orphans.title')
					) : (
						t('documents.details.noEntry')
					)}
				</Field>
				{document.state != null && (
					<Field label={t('documents.details.state')}>
						<StateBadge state={document.state} />
					</Field>
				)}
				{fileGoing && (
					<Field label={t('documents.details.file')}>
						{document.file_deleted_at != null
							? t('documents.details.fileDeleted', {
									date: formatDate(document.file_deleted_at, 'dateTime'),
									kept: keptLabel(document.kept ?? []),
								})
							: t('documents.details.deleteAsked', {
									name:
										document.delete_requested_by ??
										t('documents.details.someone'),
								})}
					</Field>
				)}
				{pages != null && <Field label={t('documents.details.pagesLabel')}>{pages}</Field>}
				{document.passages != null && (
					<Field label={t('documents.details.passages')}>
						{formatNumber(document.passages)}
					</Field>
				)}
				<Field label={t('documents.details.extracted')}>
					{document.extracted_at
						? t('documents.details.extractedAt', {
								date: formatDate(document.extracted_at, 'dateTime'),
								version: String(document.extraction_version ?? '?'),
							})
						: extractionNote(document)}
				</Field>
				{document.read_at != null && (
					<Field label={t('documents.details.read')}>
						{formatDate(document.read_at, 'dateTime')}
					</Field>
				)}
				<Field label={t('documents.details.scan')}>
					{document.scan_requested
						? document.scan_requested_at
							? t('documents.details.scanAskedOn', {
									name:
										document.scan_requested_by ??
										t('documents.details.someone'),
									date: formatDate(document.scan_requested_at, 'dateTime'),
								})
							: t('documents.details.scanAsked', {
									name:
										document.scan_requested_by ??
										t('documents.details.someone'),
								})
						: t('documents.details.scanNotAskedFor')}
				</Field>
				{statements !== '' && (
					<Field label={t('documents.details.statements')}>{statements}</Field>
				)}
			</dl>
			{document.kinds_set_by != null && (
				<p className="text-muted-foreground">
					{t('documents.details.kindsSetBy', { name: document.kinds_set_by })}
				</p>
			)}
			{document.app_classification != null && (
				<p
					className={
						document.app_classification.state === AppClassificationState.Unclassified
							? 'text-warning-foreground'
							: 'text-muted-foreground'
					}
				>
					{appClassificationText(document.app_classification)}
				</p>
			)}
			{document.error && (
				<p className="rounded-lg border border-destructive/30 bg-destructive/10 px-3 py-2 text-destructive-foreground">
					{document.error}
				</p>
			)}
			{canDecide && (hasPagesToScan(document) || refusal != null) && (
				<div className="space-y-2 border-t border-border pt-2">
					{hasPagesToScan(document) && (
						<div className="flex flex-wrap items-center gap-2">
							<Button
								theme={ButtonTheme.Outline}
								size={Size.SMALL}
								type="button"
								disabled={busy || document.scan_requested}
								aria-label={t('documents.details.askScanOf', { name })}
								onClick={askForAScan}
							>
								{t('documents.details.askScan')}
							</Button>
							<span className="text-muted-foreground">
								{t('documents.details.scanHelp')}
							</span>
						</div>
					)}
					{refusal && (
						<p
							role="alert"
							className="rounded-lg border border-warning/40 bg-warning/10 px-3 py-2 text-warning-foreground"
						>
							{refusal}
						</p>
					)}
				</div>
			)}
			<div className="space-y-1.5 border-t border-border pt-2">
				<h4 className="text-xs font-semibold text-foreground">
					{t('documents.details.whatItGave')}
				</h4>
				<Statements documentId={document.id} />
			</div>
		</section>
	);
};
