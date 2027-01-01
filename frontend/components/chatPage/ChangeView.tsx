// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { useParams } from 'react-router';

import { agentChangesApi } from '@/api/agentChanges';
import { Badge } from '@/common/Badge';
import { Button } from '@/common/Button';
import { Spinner } from '@/common/Spinner';
import { BadgeVariant } from '@/enums/badge';
import { ButtonTheme, Size } from '@/enums/button';
import { t, type TextKey } from '@/lib/i18n';
import type { AgentChange, ChangedFile } from '@/types/agentChanges';
import { ChangeLines } from './ChangeLines';

/** What the page tells the dialog around it: its height, what became of the change, and when to close. */
export const AGENT_CHANGE = 'ontology-agent-change';

const framed = () => window.parent !== window;

const tell = (what: {
	height?: number;
	state?: AgentChange['state'] | 'gone';
	close?: boolean;
}) => {
	if (framed()) window.parent.postMessage({ type: AGENT_CHANGE, ...what }, location.origin);
};
const close = () => tell({ close: true });

const ACTION: Record<ChangedFile['action'], { label: TextKey; variant: BadgeVariant }> = {
	create: { label: 'chat.change.newFile', variant: BadgeVariant.Success },
	replace: { label: 'chat.change.changedFile', variant: BadgeVariant.Info },
	delete: { label: 'chat.change.deletedFile', variant: BadgeVariant.Fail },
};

const TITLE: Record<AgentChange['state'], TextKey> = {
	waiting: 'chat.change.title',
	applying: 'chat.change.applying',
	applied: 'chat.change.applied',
	unchanged: 'chat.change.unchanged',
	discarded: 'chat.change.discarded',
};

const Alert = ({ children }: { children: ReactNode }) => (
	<p
		role="alert"
		className="rounded-md border border-destructive/30 bg-destructive/10 px-3 py-2 text-destructive-foreground"
	>
		{children}
	</p>
);

/**
 * A change the chat agent proposed to what every member's answers follow, for
 * the member it was proposed for: what it adds and removes, and the buttons
 * that make it or drop it. The agent's chat page shows it as a dialog, in a
 * frame sized to it; closed there, the change waits still.
 */
export const ChangeView = () => {
	const { changeId = '' } = useParams();
	return <Proposal key={changeId} changeId={changeId} />;
};

const Proposal = ({ changeId }: { changeId: string }) => {
	const [change, setChange] = useState<AgentChange | null>(null);
	const [error, setError] = useState<string | null>(null);
	const [deciding, setDeciding] = useState<'confirm' | 'discard' | null>(null);

	const show = useCallback((found: AgentChange) => {
		setChange(found);
		tell({ state: found.state });
	}, []);

	useEffect(() => {
		let active = true;
		void agentChangesApi.read(changeId).then((res) => {
			if (!active) return;
			if (!res.error) return show(res.data);
			setError(res.message ?? t('chat.answer.genericError'));
			if (res.status === 404) tell({ state: 'gone' });
		});
		return () => {
			active = false;
		};
	}, [changeId, show]);

	useEffect(() => {
		const onKey = (event: KeyboardEvent) => {
			if (event.key === 'Escape') close();
		};
		document.addEventListener('keydown', onKey);
		return () => document.removeEventListener('keydown', onKey);
	}, []);

	const root = useRef<HTMLElement>(null);
	useEffect(() => {
		const element = root.current;
		if (element == null || typeof ResizeObserver === 'undefined') return;
		const report = () => tell({ height: Math.ceil(element.getBoundingClientRect().height) });
		const observer = new ResizeObserver(report);
		observer.observe(element);
		report();
		return () => observer.disconnect();
	}, []);

	const decide = async (how: 'confirm' | 'discard') => {
		setDeciding(how);
		setError(null);
		const res = await agentChangesApi[how](changeId);
		if (res.error) {
			// Somebody may have written the file, or another page decided it.
			const now = await agentChangesApi.read(changeId);
			if (!now.error) show(now.data);
			else if (now.status === 404) tell({ state: 'gone' });
			setError(res.message ?? t('chat.answer.genericError'));
		} else {
			setChange(res.data);
			tell({ state: res.data.state, close: res.data.skipped.length === 0 });
		}
		setDeciding(null);
	};

	const waiting = change?.state === 'waiting';
	const changed = [
		...(change?.files.filter((file) => file.changed).map((file) => file.path) ?? []),
		...(change?.operations.filter((item) => item.changed).map((item) => item.summary) ?? []),
	];
	return (
		<main
			ref={root}
			aria-busy={change == null && error == null}
			className="mx-auto flex w-full max-w-4xl shrink-0 flex-col bg-background text-sm text-foreground"
		>
			<header className="sticky top-0 z-10 flex flex-col gap-1 border-b border-border bg-background px-4 pt-4 pb-3">
				<h1 className="text-base leading-snug font-medium">
					{t(change ? TITLE[change.state] : 'chat.change.title')}
				</h1>
				{waiting && <p className="text-muted-foreground">{t('chat.change.reach')}</p>}
				{change?.state === 'applied' && (
					<p className="text-muted-foreground">{t('chat.change.soon')}</p>
				)}
			</header>
			<div className="flex flex-col gap-4 p-4">
				{change == null && error == null && (
					<Spinner
						aria-label={t('common.spinner.loading')}
						className="size-5 self-center text-primary"
					/>
				)}
				{changed.length > 0 && (
					<Alert>{t('chat.change.changedSince', { what: changed.join('; ') })}</Alert>
				)}
				{error != null && <Alert>{error}</Alert>}
				{change?.files.map((file) => (
					<section key={file.path} className="flex flex-col gap-2">
						<h2 className="flex items-center gap-2 font-medium wrap-anywhere">
							{file.path}
							<Badge variant={ACTION[file.action].variant}>
								{t(ACTION[file.action].label)}
							</Badge>
						</h2>
						{file.lines.length > 0 && <ChangeLines lines={file.lines} />}
					</section>
				))}
				{change?.operations.map((item, index) => (
					<section key={index} className="flex flex-col gap-2">
						<h2 className="font-medium wrap-anywhere">{item.summary}</h2>
						{item.documents.length > 0 && (
							<p className="wrap-anywhere text-muted-foreground">
								{t('chat.change.rulesOf', { documents: item.documents.join(', ') })}
							</p>
						)}
						{item.restores && (
							<p>
								<Badge variant={BadgeVariant.Notice}>
									{t('chat.change.restores')}
								</Badge>
							</p>
						)}
						{item.lines.length > 0 && <ChangeLines lines={item.lines} />}
					</section>
				))}
				{change != null && change.done.length > 0 && (
					<ul className="list-disc pl-5">
						{change.done.map((done, index) => (
							<li key={index}>{done}</li>
						))}
					</ul>
				)}
				{change != null && change.skipped.length > 0 && (
					<div>
						<p>{t('chat.change.skipped')}</p>
						<ul className="list-disc pl-5">
							{change.skipped.map(({ summary, reason }, index) => (
								<li key={index}>{`${summary}: ${reason}`}</li>
							))}
						</ul>
					</div>
				)}
			</div>
			{(waiting || framed()) && (
				<footer className="sticky bottom-0 flex flex-wrap justify-end gap-2 border-t border-border bg-background px-4 pt-3 pb-4">
					{framed() && (
						<Button
							theme={ButtonTheme.Secondary}
							size={Size.REGULAR}
							disabled={deciding != null}
							onClick={close}
						>
							{t(waiting ? 'chat.change.later' : 'common.actions.close')}
						</Button>
					)}
					{waiting && (
						<>
							<Button
								theme={ButtonTheme.Danger}
								size={Size.REGULAR}
								disabled={deciding != null}
								loading={deciding === 'discard'}
								onClick={() => void decide('discard')}
							>
								{t('chat.change.discard')}
							</Button>
							<Button
								theme={ButtonTheme.Primary}
								size={Size.REGULAR}
								disabled={deciding != null || changed.length > 0}
								loading={deciding === 'confirm'}
								onClick={() => void decide('confirm')}
							>
								{t('chat.change.confirm')}
							</Button>
						</>
					)}
				</footer>
			)}
		</main>
	);
};
