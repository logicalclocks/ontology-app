// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Link } from 'react-router';

import { documentsApi } from '@/api/documents';
import { Button } from '@/common/Button';
import { CHECKBOX_CLASS, SELECT_CLASS } from '@/common/fieldClasses';
import { formatDate } from '@/common/date';
import { EmptyState } from '@/common/EmptyState';
import { SkeletonRows } from '@/common/Skeleton';
import { Tab, TabList } from '@/common/Tabs';
import { notify } from '@/common/notifier';
import { DocumentItemView } from '@/components/documents/DocumentItemView';
import { Permission } from '@/enums/auth';
import { ButtonTheme, Size } from '@/enums/button';
import { DocumentKind, ReviewState } from '@/enums/documents';
import { EmptyStateVariant } from '@/enums/emptyState';
import { TabsVariant } from '@/enums/tabs';
import { useMe } from '@/hooks/useMe';
import { DOCUMENTS_VIEW, ITEM_KIND_LABEL } from '@/lib/documents';
import type { DocumentItem, DocumentSummary } from '@/types/documents';

const KIND_LABEL: Record<DocumentKind, string> = {
	[DocumentKind.Glossary]: 'Glossary',
	[DocumentKind.Guide]: 'Guide',
	[DocumentKind.Other]: 'Other',
};

/** `other` stands alone: choosing it clears the others, and choosing another clears it. */
const withKind = (current: string[], kind: string, checked: boolean): string[] => {
	if (!checked) return current.filter((other) => other !== kind);
	if (kind === DocumentKind.Other) return [kind];
	return [...current.filter((other) => other !== DocumentKind.Other), kind];
};

/** The kinds of statement the items view filters on, in the order it offers them. */
const ITEM_KINDS = [
	'Term',
	'Acronym',
	'Role',
	'System',
	'Process',
	'Step',
	'BusinessRule',
	'IS_A',
	'PART_OF',
	'RELATED_TO',
	'PERFORMS',
	'USES',
	'ABOUT',
	'SAME_AS',
	'addition',
];

const TIME = 'MMM DD YYYY HH:mm';

const readDocuments = async (): Promise<DocumentSummary[]> => {
	const res = await documentsApi.list();
	if (res.error) throw new Error(res.message ?? 'Failed to load documents.');
	return res.data ?? [];
};

const pagesText = (document: DocumentSummary): string | null => {
	if (document.pages == null) return null;
	if (document.pages === 0) return 'No pages';
	return [
		`${document.pages} ${document.pages === 1 ? 'page' : 'pages'}`,
		`${document.pages_with_text ?? 0} with text`,
		`${document.pages_scanned ?? 0} scanned`,
		`${document.pages_skipped ?? 0} skipped`,
		`${document.pages_failed ?? 0} failed`,
	].join(' · ');
};

/** A file without pages, or one whose pages all have text or were scanned, has nothing to scan. */
const hasPagesToScan = (document: DocumentSummary): boolean =>
	document.pages !== 0 && !(document.pages_skipped === 0 && document.pages_failed === 0);

const statementsText = (items: DocumentSummary['items']): string =>
	[ReviewState.Extracted, ReviewState.Certified, ReviewState.Rejected]
		.filter((state) => items[state] != null)
		.map((state) => `${items[state]} ${state}`)
		.join(' · ');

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
			setError(res.message ?? 'The kinds were not saved.');
			return;
		}
		setError(null);
		setKinds(res.data.kinds);
		onSaved(res.data);
		notify.success(
			'Kinds saved',
			`The next documents job reads ${res.data.name ?? 'the document'} as set.`,
		);
	};

	return (
		<div className="space-y-1">
			<div className="flex flex-wrap items-center gap-3">
				<span className="text-xs font-medium text-muted-foreground">Read as</span>
				{Object.values(DocumentKind).map((kind) => (
					<label
						key={kind}
						className="flex cursor-pointer items-center gap-1.5 text-sm text-foreground"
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
						{KIND_LABEL[kind]}
					</label>
				))}
				<Button
					theme={ButtonTheme.Soft}
					size={Size.SMALL}
					type="button"
					disabled={busy || !changed}
					aria-label={`Save the kinds of ${document.name ?? document.path}`}
					onClick={() => save(kinds)}
				>
					Save kinds
				</Button>
				{document.kinds_set_by != null && (
					<Button
						theme={ButtonTheme.Minimal}
						size={Size.SMALL}
						type="button"
						disabled={busy}
						onClick={() => save(null)}
					>
						Use the entry&apos;s kinds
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

type DocumentCardProps = {
	document: DocumentSummary;
	canDecide: boolean;
	onChanged: (document: DocumentSummary) => void;
};

const DocumentCard = ({ document, canDecide, onChanged }: DocumentCardProps) => {
	const [busy, setBusy] = useState(false);
	const [refusal, setRefusal] = useState<string | null>(null);
	const pages = pagesText(document);
	const statements = statementsText(document.items);
	const name = document.name ?? document.path;

	const askForAScan = async () => {
		setBusy(true);
		const res = await documentsApi.scan(document.id);
		setBusy(false);
		if (res.error || res.data == null) {
			setRefusal(res.message ?? 'The scan was not asked for.');
			return;
		}
		setRefusal(null);
		onChanged(res.data);
		notify.success('Scan asked for', `The next documents job scans ${name}.`);
	};

	return (
		<li className="space-y-2 rounded-lg border border-border bg-card p-4">
			<div className="flex flex-wrap items-center gap-2">
				<h2 className="text-sm font-semibold text-foreground">{name}</h2>
				{document.kinds.map((kind) => (
					<span
						key={kind}
						className="rounded-full border border-border bg-muted px-2 py-0.5 text-[11px] font-medium text-foreground"
					>
						{KIND_LABEL[kind as DocumentKind] ?? kind}
					</span>
				))}
				{document.status === 'failed' && (
					<span className="rounded-full border border-destructive/30 bg-destructive/10 px-2 py-0.5 text-[11px] font-medium text-destructive-foreground">
						Failed
					</span>
				)}
			</div>
			<p className="font-mono text-xs wrap-anywhere text-muted-foreground">{document.path}</p>
			{document.kinds_set_by != null && (
				<p className="text-xs text-muted-foreground">
					Kinds set by {document.kinds_set_by}; the next documents run extracts it again.
				</p>
			)}
			<dl className="grid grid-cols-[max-content_1fr] gap-x-3 gap-y-0.5 text-xs">
				{pages != null && (
					<>
						<dt className="text-muted-foreground">Pages</dt>
						<dd className="text-foreground">{pages}</dd>
					</>
				)}
				{document.passages != null && (
					<>
						<dt className="text-muted-foreground">Passages</dt>
						<dd className="text-foreground">{document.passages}</dd>
					</>
				)}
				{statements !== '' && (
					<>
						<dt className="text-muted-foreground">Statements</dt>
						<dd className="text-foreground">{statements}</dd>
					</>
				)}
				{document.read_at != null && (
					<>
						<dt className="text-muted-foreground">Read</dt>
						<dd className="text-foreground">{formatDate(document.read_at, TIME)}</dd>
					</>
				)}
				<dt className="text-muted-foreground">Scan</dt>
				<dd className="text-foreground">
					{document.scan_requested
						? `Asked for by ${document.scan_requested_by ?? 'someone'}${
								document.scan_requested_at
									? ` on ${formatDate(document.scan_requested_at, TIME)}`
									: ''
							}; the next documents run reads the pages without text`
						: 'Not asked for'}
				</dd>
			</dl>
			{document.error && (
				<p className="rounded-lg border border-destructive/30 bg-destructive/10 px-3 py-2 text-xs text-destructive-foreground">
					{document.error}
				</p>
			)}
			{canDecide && (
				<div className="space-y-2 border-t border-border pt-2">
					<KindsEditor
						key={document.kinds.join(',')}
						document={document}
						onSaved={onChanged}
					/>
					{hasPagesToScan(document) && (
						<div className="flex items-center gap-2">
							<Button
								theme={ButtonTheme.Outline}
								size={Size.SMALL}
								type="button"
								disabled={busy || document.scan_requested}
								aria-label={`Ask for a scan of ${name}`}
								onClick={askForAScan}
							>
								Ask for a scan
							</Button>
							<span className="text-xs text-muted-foreground">
								Reads its pages without text with the vision model; a page is
								scanned once.
							</span>
						</div>
					)}
					{refusal && (
						<p
							role="alert"
							className="rounded-lg border border-warning/40 bg-warning/10 px-3 py-2 text-xs text-warning-foreground"
						>
							{refusal}
						</p>
					)}
				</div>
			)}
		</li>
	);
};

type ItemsViewProps = {
	documents: DocumentSummary[];
	canDecide: boolean;
};

const ItemsView = ({ documents, canDecide }: ItemsViewProps) => {
	const queryClient = useQueryClient();
	const [kind, setKind] = useState('');
	const [state, setState] = useState('');
	const [documentId, setDocumentId] = useState('');
	const query = {
		kind: kind ? [kind] : undefined,
		state: state ? [state] : undefined,
		document_id: documentId || undefined,
	};
	const {
		data: items,
		error,
		isPending,
	} = useQuery({
		queryKey: ['document-items', query],
		queryFn: async (): Promise<DocumentItem[]> => {
			const res = await documentsApi.items(query);
			if (res.error)
				throw new Error(res.message ?? 'Failed to load what the documents state.');
			return res.data ?? [];
		},
	});
	const names = new Map(
		documents.map((document) => [document.id, document.name ?? document.path]),
	);
	const states = canDecide
		? [ReviewState.Extracted, ReviewState.Certified, ReviewState.Rejected]
		: [ReviewState.Extracted, ReviewState.Certified];

	const decided = (item: DocumentItem) => {
		queryClient.setQueryData<DocumentItem[]>(['document-items', query], (current) =>
			current?.map((other) =>
				other.id === item.id && other.kind === item.kind ? item : other,
			),
		);
		void queryClient.invalidateQueries({ queryKey: ['documents'] });
	};

	return (
		<div className="space-y-3">
			<div className="flex flex-wrap gap-2">
				<select
					className={SELECT_CLASS}
					value={kind}
					onChange={(event) => setKind(event.target.value)}
					aria-label="Kind"
				>
					<option value="">Every kind</option>
					{ITEM_KINDS.map((value) => (
						<option key={value} value={value}>
							{ITEM_KIND_LABEL[value] ?? value}
						</option>
					))}
				</select>
				<select
					className={SELECT_CLASS}
					value={state}
					onChange={(event) => setState(event.target.value)}
					aria-label="State"
				>
					<option value="">Every state</option>
					{states.map((value) => (
						<option key={value} value={value}>
							{value[0].toUpperCase() + value.slice(1)}
						</option>
					))}
				</select>
				<select
					className={SELECT_CLASS}
					value={documentId}
					onChange={(event) => setDocumentId(event.target.value)}
					aria-label="Document"
				>
					<option value="">Every document</option>
					{documents.map((document) => (
						<option key={document.id} value={document.id}>
							{document.name ?? document.path}
						</option>
					))}
				</select>
			</div>
			{isPending ? (
				<SkeletonRows rows={4} />
			) : error != null ? (
				<EmptyState
					variant={EmptyStateVariant.Inline}
					title="Could not load what the documents state"
					description={error.message}
				/>
			) : (items ?? []).length === 0 ? (
				<p className="text-sm text-muted-foreground">Nothing matches.</p>
			) : (
				<ul aria-label="Extracted items" className="space-y-2">
					{(items ?? []).map((item) => (
						<li
							key={`${item.kind}-${item.id}`}
							className="rounded-lg border border-border bg-card p-3"
						>
							<DocumentItemView
								item={item}
								canDecide={canDecide}
								onDecided={decided}
							/>
							{item.documents.length > 0 && item.citations.length === 0 && (
								<p className="mt-1 text-xs text-muted-foreground">
									From{' '}
									{item.documents.map((id) => names.get(id) ?? id).join(', ')}
								</p>
							)}
						</li>
					))}
				</ul>
			)}
		</div>
	);
};

/**
 * The system's documents: each with its kinds, pages and status, an owner's
 * scan and kinds; and what they state, with the review.
 */
export const DocumentsSettingsPage = () => {
	const queryClient = useQueryClient();
	const { can } = useMe();
	const canDecide = can(Permission.CatalogEdit);
	const [tab, setTab] = useState<'documents' | 'items'>('documents');
	const {
		data: documents,
		error,
		isPending,
	} = useQuery({ queryKey: ['documents'], queryFn: readDocuments });

	const changed = (document: DocumentSummary) =>
		queryClient.setQueryData<DocumentSummary[]>(['documents'], (current) =>
			current?.map((other) => (other.id === document.id ? document : other)),
		);

	return (
		<main className="min-h-0 min-w-0 flex-1 overflow-y-auto px-5 py-5">
			<div className="w-full max-w-5xl space-y-4">
				<div>
					<h2 className="text-base font-semibold text-foreground">Documents</h2>
					<p className="mt-1 text-sm text-muted-foreground">
						Documents are set in the system&apos;s <code>ontology.yaml</code> and read
						by its documents job. What they state is used at once, with its citation,
						until a person certifies or rejects it. Files are added for indexing, and
						what waits to be indexed is shown, in{' '}
						<Link to={DOCUMENTS_VIEW} className="text-primary-strong underline">
							Data &gt; Documents
						</Link>
						.
					</p>
				</div>
				<TabList label="Documents views" variant={TabsVariant.Segmented}>
					<Tab
						variant={TabsVariant.Segmented}
						selected={tab === 'documents'}
						onClick={() => setTab('documents')}
					>
						Documents
						{documents != null && (
							<span className="font-normal text-muted-foreground tabular-nums">
								{documents.length}
							</span>
						)}
					</Tab>
					<Tab
						variant={TabsVariant.Segmented}
						selected={tab === 'items'}
						onClick={() => setTab('items')}
					>
						Extracted items
					</Tab>
				</TabList>

				{isPending ? (
					<SkeletonRows rows={4} />
				) : error != null ? (
					<EmptyState
						variant={EmptyStateVariant.Inline}
						title="Could not load documents"
						description={error.message}
					/>
				) : tab === 'items' ? (
					<ItemsView documents={documents ?? []} canDecide={canDecide} />
				) : (documents ?? []).length === 0 ? (
					<EmptyState
						variant={EmptyStateVariant.Inline}
						title="No documents yet"
						description="Add files for indexing in Data > Documents."
					/>
				) : (
					<ul aria-label="Documents" className="space-y-3">
						{(documents ?? []).map((document) => (
							<DocumentCard
								key={document.id}
								document={document}
								canDecide={canDecide}
								onChanged={changed}
							/>
						))}
					</ul>
				)}
			</div>
		</main>
	);
};
