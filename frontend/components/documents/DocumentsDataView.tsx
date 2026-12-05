// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';

import { documentsApi } from '@/api/documents';
import { Button } from '@/common/Button';
import { formatDate } from '@/common/date';
import { EmptyState } from '@/common/EmptyState';
import { ConfirmModal } from '@/common/modal/ConfirmModal';
import { notify } from '@/common/notifier';
import { SkeletonRows } from '@/common/Skeleton';
import { AddDocumentsDialog } from '@/components/documents/AddDocumentsDialog';
import { Permission } from '@/enums/auth';
import { ButtonTheme, Size } from '@/enums/button';
import { DocumentState, FileChange } from '@/enums/documents';
import { EmptyStateVariant } from '@/enums/emptyState';
import { useMe } from '@/hooks/useMe';
import { CLASS_LABEL, classOf, fileName, jobErrorTitle } from '@/lib/documents';
import type { DocumentSummary, DocumentsEntryView, DocumentsJob } from '@/types/documents';

const TIME = 'MMM DD YYYY HH:mm';

const STATE_LABEL: Record<DocumentState, string> = {
	[DocumentState.Indexed]: 'Indexed',
	[DocumentState.Pending]: 'Indexed; extraction pending',
	[DocumentState.Failed]: 'Failed',
	[DocumentState.Removing]: 'Leaves at the next run',
};

const STATE_CLASS: Record<DocumentState, string> = {
	[DocumentState.Indexed]: 'border-primary/30 bg-primary/10 text-primary-strong',
	[DocumentState.Pending]: 'border-border bg-muted text-foreground',
	[DocumentState.Failed]: 'border-destructive/30 bg-destructive/10 text-destructive-foreground',
	[DocumentState.Removing]: 'border-warning/40 bg-warning/10 text-warning-foreground',
};

const kindsLabel = (kinds: readonly string[]): string => {
	const found = classOf(kinds);
	return found != null ? CLASS_LABEL[found] : kinds.join(', ');
};

const readEntries = async () => {
	const res = await documentsApi.entries();
	if (res.error || res.data == null)
		throw new Error(res.message ?? 'Failed to load the documents entries.');
	return { entries: res.data, job: res.job };
};

const readDocuments = async (): Promise<DocumentSummary[]> => {
	const res = await documentsApi.list();
	if (res.error) throw new Error(res.message ?? 'Failed to load documents.');
	return res.data ?? [];
};

/** When the files waiting are read, as the job's schedule says. */
export const jobText = (job: DocumentsJob | undefined): string => {
	if (job == null || !job.exists)
		return 'The system has no documents job yet; adding files or Index now makes one.';
	if (job.error) return `The documents job cannot be read: ${job.error}`;
	if (job.next_run)
		return `The documents job reads new and changed files at its next run, ${formatDate(job.next_run, TIME)}, or now with Index now.`;
	return 'The documents job is not scheduled: new and changed files are read when it is started.';
};

const StateBadge = ({ state }: { state: DocumentState | null | undefined }) =>
	state == null ? null : (
		<span
			className={`rounded-full border px-2 py-0.5 text-[11px] font-medium whitespace-nowrap ${STATE_CLASS[state]}`}
		>
			{STATE_LABEL[state]}
		</span>
	);

const DocumentRows = ({ documents }: { documents: DocumentSummary[] }) => (
	<table className="w-full text-left text-xs">
		<thead className="text-muted-foreground">
			<tr>
				<th className="py-1 pr-3 font-medium">File</th>
				<th className="py-1 pr-3 font-medium">Kind</th>
				<th className="py-1 pr-3 font-medium">State</th>
				<th className="py-1 pr-3 font-medium">Pages</th>
				<th className="py-1 pr-3 font-medium">Passages</th>
				<th className="py-1 font-medium">Extracted</th>
			</tr>
		</thead>
		<tbody>
			{documents.map((document) => (
				<tr key={document.id} className="border-t border-border align-top">
					<td className="py-1 pr-3 wrap-anywhere text-foreground" title={document.path}>
						{document.name ?? fileName(document.path)}
						{document.error && (
							<span className="block text-destructive-foreground">
								{document.error}
							</span>
						)}
					</td>
					<td className="py-1 pr-3">{kindsLabel(document.kinds)}</td>
					<td className="py-1 pr-3">
						<StateBadge state={document.state} />
					</td>
					<td className="py-1 pr-3 tabular-nums">{document.pages ?? ''}</td>
					<td className="py-1 pr-3 tabular-nums">{document.passages ?? ''}</td>
					<td className="py-1 tabular-nums">
						{document.extracted_at
							? `${formatDate(document.extracted_at, TIME)} (version ${document.extraction_version ?? '?'})`
							: ''}
					</td>
				</tr>
			))}
		</tbody>
	</table>
);

type EntryCardProps = {
	entry: DocumentsEntryView;
	documents: DocumentSummary[];
	canManage: boolean;
	onRemove: (entry: DocumentsEntryView) => void;
};

const EntryCard = ({ entry, documents, canManage, onRemove }: EntryCardProps) => {
	const owned = documents.filter((document) => entry.document_ids.includes(document.id));
	const chips = [
		...entry.include.map((pattern) => `only ${pattern}`),
		...entry.exclude.map((pattern) => `not ${pattern}`),
	];
	return (
		<li className="space-y-2 rounded-lg border border-border bg-card p-4">
			<div className="flex flex-wrap items-center gap-2">
				<h3 className="min-w-0 flex-1 font-mono text-sm wrap-anywhere text-foreground">
					{entry.path}
				</h3>
				<span className="rounded-full border border-border bg-muted px-2 py-0.5 text-[11px] font-medium">
					{kindsLabel(entry.kinds)}
				</span>
				{canManage && (
					<Button
						theme={ButtonTheme.DangerSubtle}
						size={Size.SMALL}
						type="button"
						aria-label={`Remove ${entry.path}`}
						onClick={() => onRemove(entry)}
					>
						Remove
					</Button>
				)}
			</div>
			<p className="text-xs text-muted-foreground">
				{entry.files == null
					? null
					: `${entry.files.toLocaleString('en')} files listed${
							entry.recursive ? ', with subdirectories' : ', this directory only'
						}`}
				{entry.truncated && '; the listing stopped at 10,000 files'}
				{chips.length > 0 && ` · ${chips.join(' · ')}`}
			</p>
			{entry.error && (
				<p role="alert" className="text-xs text-destructive-foreground">
					{entry.error}
				</p>
			)}
			{owned.length > 0 ? (
				<DocumentRows documents={owned} />
			) : (
				<p className="text-xs text-muted-foreground">No file of it is indexed yet.</p>
			)}
			{entry.available.length > 0 && (
				<div className="space-y-1">
					<h4 className="text-xs font-semibold text-foreground">
						Available for indexing ({entry.available.length})
					</h4>
					<ul
						aria-label={`Available for indexing in ${entry.path}`}
						className="space-y-0.5"
					>
						{entry.available.map((file) => (
							<li key={file.path} className="flex items-center gap-2 text-xs">
								<span className="rounded-full border border-border px-1.5 text-[10px] text-muted-foreground">
									{file.change === FileChange.New ? 'New' : 'Changed'}
								</span>
								<span className="font-mono wrap-anywhere text-foreground">
									{file.path.startsWith(`${entry.path}/`)
										? file.path.slice(entry.path.length + 1)
										: file.path}
								</span>
							</li>
						))}
					</ul>
				</div>
			)}
		</li>
	);
};

/**
 * The documents of the Data section: each `documents` entry of `ontology.yaml`
 * with the files indexed from it and the files waiting to be, and, for a
 * Data owner, adding files, removing an entry and starting the documents job.
 */
export const DocumentsDataView = () => {
	const queryClient = useQueryClient();
	const { can } = useMe();
	const canManage = can(Permission.DocumentManage);
	const [adding, setAdding] = useState(false);
	const [removing, setRemoving] = useState<DocumentsEntryView | null>(null);
	const [removeError, setRemoveError] = useState<string | null>(null);
	const [busy, setBusy] = useState(false);
	const entries = useQuery({ queryKey: ['document-entries'], queryFn: readEntries });
	const documents = useQuery({ queryKey: ['documents'], queryFn: readDocuments });

	const refresh = () => {
		void queryClient.invalidateQueries({ queryKey: ['document-entries'] });
		void queryClient.invalidateQueries({ queryKey: ['documents'] });
	};

	const indexNow = async () => {
		setBusy(true);
		const res = await documentsApi.run();
		setBusy(false);
		if (res.error || res.job == null) {
			notify.error('The documents job did not start', res.message);
			return;
		}
		if (res.job.error) notify.error(jobErrorTitle(res.job), res.job.error);
		else if (res.job.started) notify.success('The documents job started');
		else notify.success('A documents run is under way', 'The next one reads what is new.');
		refresh();
	};

	const remove = async () => {
		if (removing == null) return;
		setBusy(true);
		const res = await documentsApi.removeEntry(removing.path);
		setBusy(false);
		if (res.error) {
			setRemoveError(res.message ?? 'The entry was not removed.');
			return;
		}
		notify.success('Entry removed', `The next documents run takes ${removing.path} out.`);
		setRemoving(null);
		setRemoveError(null);
		refresh();
	};

	const all = documents.data ?? [];
	const owned = new Set((entries.data?.entries ?? []).flatMap((entry) => entry.document_ids));
	const orphans = all.filter(
		(document) => !owned.has(document.id) && document.state === DocumentState.Removing,
	);

	return (
		<div className="w-full max-w-5xl space-y-4 px-5 py-5">
			<div className="flex flex-wrap items-start gap-3">
				<div className="min-w-0 flex-1">
					<h2 className="text-base font-semibold text-foreground">Documents</h2>
					<p className="mt-1 text-sm text-muted-foreground">
						The files and directories of the system&apos;s documents entries. Every file
						is indexed for search; glossaries and guides are also read for terms,
						processes, roles and rules.
					</p>
				</div>
				{canManage && (
					<div className="flex gap-2">
						<Button
							theme={ButtonTheme.Outline}
							size={Size.SMALL}
							type="button"
							loading={busy}
							disabled={busy}
							onClick={indexNow}
						>
							Index now
						</Button>
						<Button
							theme={ButtonTheme.Primary}
							size={Size.SMALL}
							type="button"
							onClick={() => setAdding(true)}
						>
							Add files for indexing
						</Button>
					</div>
				)}
			</div>
			{entries.isPending || documents.isPending ? (
				<SkeletonRows rows={4} />
			) : entries.error != null ? (
				<EmptyState
					variant={EmptyStateVariant.Inline}
					title="Could not load the documents entries"
					description={entries.error.message}
				/>
			) : (
				<>
					<p className="text-xs text-muted-foreground">{jobText(entries.data?.job)}</p>
					{(entries.data?.entries ?? []).length === 0 ? (
						<EmptyState
							variant={EmptyStateVariant.Inline}
							title="No documents yet"
							description={
								canManage
									? 'Add files for indexing to have them searched and read into the ontology.'
									: 'A Data owner adds the files to index.'
							}
						/>
					) : (
						<ul aria-label="Documents entries" className="space-y-3">
							{(entries.data?.entries ?? []).map((entry) => (
								<EntryCard
									key={entry.path}
									entry={entry}
									documents={all}
									canManage={canManage}
									onRemove={setRemoving}
								/>
							))}
						</ul>
					)}
					{orphans.length > 0 && (
						<section className="space-y-2 rounded-lg border border-border bg-card p-4">
							<h3 className="text-sm font-semibold text-foreground">In no entry</h3>
							<p className="text-xs text-muted-foreground">
								The next documents run takes these out of the search and the
								ontology.
							</p>
							<DocumentRows documents={orphans} />
						</section>
					)}
				</>
			)}
			<AddDocumentsDialog open={adding} onClose={() => setAdding(false)} />
			<ConfirmModal
				open={removing != null}
				title="Remove the entry"
				message={`The next documents run takes the passages and statements of the files of ${removing?.path ?? ''} out, unless another entry covers them.`}
				confirmLabel="Remove"
				onConfirm={remove}
				onCancel={() => {
					setRemoving(null);
					setRemoveError(null);
				}}
				confirming={busy}
				error={removeError}
			/>
		</div>
	);
};
