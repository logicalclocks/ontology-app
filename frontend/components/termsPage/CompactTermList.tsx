// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useRef, useState } from 'react';

import { BULK_LIMIT, termsApi } from '@/api/terms';
import { Button } from '@/common/Button';
import { CertificationBadge } from '@/common/CertificationBadge';
import { CHECKBOX_CLASS } from '@/common/fieldClasses';
import { ConfirmModal } from '@/common/modal/ConfirmModal';
import { notify } from '@/common/notifier';
import { ButtonTheme, Size } from '@/enums/button';
import { BulkAction, TermSource } from '@/enums/terms';
import type { Term } from '@/types/terms';

type CompactTermListProps = {
	terms: Term[];
	/** Whether the caller may certify and remove: shows the checkboxes and the bar. */
	canEdit: boolean;
	onOpen: (term: Term) => void;
	/** After a bulk action changed Terms, so the list is read again. */
	onChanged: () => void;
};

const plural = (count: number, word: string) => `${count} ${word}${count === 1 ? '' : 's'}`;

const fromDocument = (term: Term) => term.source === TermSource.Document;

type Outcome = { done: string[]; skipped: { id: string; reason: string }[]; error?: string };

/** Sends the ids `BULK_LIMIT` at a time, stopping at the first failure. */
const sendInBatches = async (action: BulkAction, ids: string[]): Promise<Outcome> => {
	const outcome: Outcome = { done: [], skipped: [] };
	for (let start = 0; start < ids.length; start += BULK_LIMIT) {
		const res = await termsApi.bulk(action, ids.slice(start, start + BULK_LIMIT));
		if (res.error || res.data == null) {
			outcome.error = res.message ?? 'The Terms could not be changed.';
			break;
		}
		outcome.done.push(...res.data.done);
		outcome.skipped.push(...res.data.skipped);
	}
	return outcome;
};

const summary = (skipped: Outcome['skipped']): string => {
	const byReason = new Map<string, number>();
	for (const { reason } of skipped) byReason.set(reason, (byReason.get(reason) ?? 0) + 1);
	return [...byReason].map(([reason, count]) => `${count} skipped: ${reason}`).join(' ');
};

/** One row per Term, with a checkbox for certifying or removing many at once. */
export const CompactTermList = ({ terms, canEdit, onOpen, onChanged }: CompactTermListProps) => {
	const [selected, setSelected] = useState<Set<string>>(() => new Set());
	const [running, setRunning] = useState<BulkAction | null>(null);
	const [confirmingRemove, setConfirmingRemove] = useState(false);
	const headerRef = useRef<HTMLInputElement>(null);

	const chosen = terms.filter((term) => selected.has(term.id));
	const allChosen = terms.length > 0 && chosen.length === terms.length;
	const documentCount = chosen.filter(fromDocument).length;

	useEffect(() => {
		if (headerRef.current != null) {
			headerRef.current.indeterminate = chosen.length > 0 && !allChosen;
		}
	}, [chosen.length, allChosen]);

	const choose = (termId: string, on: boolean) =>
		setSelected((held) => {
			const next = new Set(held);
			if (on) next.add(termId);
			else next.delete(termId);
			return next;
		});

	const run = async (action: BulkAction) => {
		setRunning(action);
		const outcome = await sendInBatches(
			action,
			chosen.map((term) => term.id),
		);
		setRunning(null);
		setConfirmingRemove(false);
		if (outcome.done.length > 0 || outcome.skipped.length > 0) {
			setSelected(new Set());
			onChanged();
		}
		if (outcome.error != null) {
			notify.error('The Terms were not all changed', outcome.error);
			return;
		}
		const verb = action === BulkAction.Certify ? 'certified' : 'removed';
		notify.success(`${plural(outcome.done.length, 'Term')} ${verb}`, summary(outcome.skipped));
	};

	return (
		<div className="rounded-lg border border-border bg-card">
			{canEdit && (
				<div className="flex min-h-11 flex-wrap items-center gap-3 border-b border-border px-3 py-2 text-sm">
					<input
						ref={headerRef}
						type="checkbox"
						className={CHECKBOX_CLASS}
						aria-label="Select every Term loaded"
						checked={allChosen}
						onChange={(event) =>
							setSelected(
								event.target.checked
									? new Set(terms.map((term) => term.id))
									: new Set(),
							)
						}
					/>
					<span className="text-muted-foreground">
						{chosen.length > 0
							? `${chosen.length} selected`
							: `${plural(terms.length, 'Term')} loaded`}
					</span>
					{chosen.length > 0 && (
						<div className="ml-auto flex items-center gap-2">
							<Button
								theme={ButtonTheme.Primary}
								size={Size.SMALL}
								type="button"
								loading={running === BulkAction.Certify}
								disabled={running != null}
								onClick={() => void run(BulkAction.Certify)}
							>
								Certify
							</Button>
							<Button
								theme={ButtonTheme.DangerSubtle}
								size={Size.SMALL}
								type="button"
								disabled={running != null}
								onClick={() => setConfirmingRemove(true)}
							>
								Remove
							</Button>
						</div>
					)}
				</div>
			)}
			<ul aria-label="Terms">
				{terms.map((term) => (
					<li
						key={term.id}
						className="flex items-center gap-3 border-b border-border px-3 py-2 text-sm last:border-b-0"
					>
						{canEdit && (
							<input
								type="checkbox"
								className={CHECKBOX_CLASS}
								aria-label={`Select ${term.name}`}
								checked={selected.has(term.id)}
								onChange={(event) => choose(term.id, event.target.checked)}
							/>
						)}
						<button
							type="button"
							className="max-w-[40%] shrink-0 truncate text-left font-medium text-foreground hover:underline"
							onClick={() => onOpen(term)}
						>
							{term.name}
						</button>
						<span className="min-w-0 flex-1 truncate text-muted-foreground">
							{term.synonyms?.join(', ')}
						</span>
						<span className="shrink-0 text-xs text-muted-foreground">
							{fromDocument(term) ? 'From a document' : 'From data'}
						</span>
						<CertificationBadge status={term.certification} />
					</li>
				))}
			</ul>
			<ConfirmModal
				open={confirmingRemove}
				title={`Remove ${plural(chosen.length, 'Term')}?`}
				message={
					<>
						{documentCount > 0 &&
							`${plural(documentCount, 'Term')} from documents will be rejected: no longer listed, and not proposed again by their documents. `}
						{chosen.length - documentCount > 0 &&
							`${plural(chosen.length - documentCount, 'Term')} from data will be kept, since compile makes them again.`}
					</>
				}
				confirmLabel="Remove"
				confirming={running === BulkAction.Remove}
				onConfirm={() => run(BulkAction.Remove)}
				onCancel={() => setConfirmingRemove(false)}
			/>
		</div>
	);
};
