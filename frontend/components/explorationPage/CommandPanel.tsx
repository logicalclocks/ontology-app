// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import {
	useCallback,
	useEffect,
	useRef,
	useState,
	type FormEvent,
	type KeyboardEvent,
} from 'react';

import { commandsApi } from '@/api/commands';
import { LOCKED } from '@/api/requests';
import { Button } from '@/common/Button';
import { Icon, IconName } from '@/common/icons';
import { ConfirmModal } from '@/common/modal/ConfirmModal';
import { AnswerCard } from '@/components/chatPage/AnswerCard';
import { MessageBubble } from '@/components/chatPage/MessageBubble';
import { ThinkingMessage } from '@/components/chatPage/ThinkingMessage';
import { ButtonTheme, Size } from '@/enums/button';
import { CommandState, CommandTab } from '@/enums/commands';
import type { CommandHistoryEntry } from '@/types/commands';

/** Commands over the wwi order desk's handbook that show what each view takes. */
export const COMMAND_EXAMPLES: Record<CommandTab, string[]> = {
	[CommandTab.Taxonomy]: [
		'Backorder is a kind of Order line',
		'Pick wave is part of Order',
		'certify all',
	],
	[CommandTab.Processes]: [
		'rename the role Picker to Order picker',
		'add step 2 to Picking: Check the stock',
		'certify all in Picking',
	],
};

const TAB_NAME: Record<CommandTab, string> = {
	[CommandTab.Taxonomy]: 'Taxonomy',
	[CommandTab.Processes]: 'Processes',
};

export const OPEN_KEY = 'ontology.commands.open';
/** Entries read at a time; the server keeps a member's newest 200 per view. */
const PAGE = 50;

const initiallyOpen = (): boolean => {
	try {
		return window.localStorage.getItem(OPEN_KEY) !== 'false';
	} catch {
		return true;
	}
};

const plural = (count: number, word: string) => `${count} ${word}${count === 1 ? '' : 's'}`;

/**
 * The newest page as the server has it, then the older entries read before
 * it: an Apply or a Cancel reads the newest page again without losing the
 * earlier ones the member opened.
 */
const merged = (fresh: CommandHistoryEntry[], held: CommandHistoryEntry[]) => {
	const oldest = fresh.at(-1)?.created_at;
	if (oldest == null) return fresh;
	const ids = new Set(fresh.map((entry) => entry.id));
	return [...fresh, ...held.filter((entry) => !ids.has(entry.id) && entry.created_at < oldest)];
};

const stateLine = (entry: CommandHistoryEntry): string => {
	switch (entry.state) {
		case CommandState.Applied:
			return entry.generation == null
				? 'Applied'
				: `Applied in generation ${entry.generation}`;
		case CommandState.Cancelled:
			return 'Cancelled';
		case CommandState.Expired:
			return 'Expired: ask again to see what the command would do now.';
		case CommandState.Stale:
			return `Not applied: ${entry.reason ?? 'something it read changed since.'}`;
		default:
			return `Refused: ${entry.reason ?? 'nothing was changed.'}`;
	}
};

type EntryProps = {
	entry: CommandHistoryEntry;
	busy: boolean;
	/** What an Apply that left the entry proposed was told: a job's lease, a failure. */
	note?: string;
	onApply: (entry: CommandHistoryEntry) => void;
	onCancel: (entry: CommandHistoryEntry) => void;
};

const CommandEntry = ({ entry, busy, note, onApply, onCancel }: EntryProps) => {
	const at = Date.parse(entry.created_at);
	const proposed = entry.state === CommandState.Proposed && entry.preview != null;
	const preview =
		entry.operations.length > 0 ? (
			<AnswerCard
				label="Preview"
				icon={IconName.Check}
				meta={
					<span className="shrink-0 text-muted-foreground">
						{plural(entry.count, 'object')}
					</span>
				}
				tone={proposed || entry.state === CommandState.Applied ? 'default' : 'notice'}
			>
				<ul className="list-disc space-y-0.5 pl-4 text-foreground">
					{entry.operations.map((operation, index) => (
						<li key={index}>{operation.summary}</li>
					))}
				</ul>
				{proposed ? (
					<div className="flex items-center gap-2">
						<Button
							theme={ButtonTheme.Primary}
							size={Size.SMALL}
							type="button"
							loading={busy}
							onClick={() => onApply(entry)}
						>
							Apply
						</Button>
						<Button
							theme={ButtonTheme.Secondary}
							size={Size.SMALL}
							type="button"
							disabled={busy}
							onClick={() => onCancel(entry)}
						>
							Cancel
						</Button>
					</div>
				) : (
					<p className="text-muted-foreground">{stateLine(entry)}</p>
				)}
			</AnswerCard>
		) : null;
	return (
		<li className="flex flex-col gap-3">
			<MessageBubble
				message={{
					id: `${entry.id}-command`,
					role: 'user',
					content: entry.command,
					timestamp: at,
				}}
			/>
			<MessageBubble
				message={{
					id: `${entry.id}-answer`,
					role: 'assistant',
					content: entry.answer,
					timestamp: at,
				}}
				footer={
					<>
						{preview}
						{entry.state === CommandState.Applied && (
							<div className="text-sm text-foreground">
								<p>
									{entry.done.length > 0
										? `Done: ${entry.done.join('; ')}.`
										: 'Nothing was changed.'}
								</p>
								{entry.skipped.map((skipped, index) => (
									<p key={index} className="text-muted-foreground">
										Skipped {skipped.summary}: {skipped.reason}
									</p>
								))}
							</div>
						)}
						{proposed && note != null && (
							<p role="alert" className="text-sm text-destructive-foreground">
								{note}
							</p>
						)}
					</>
				}
			/>
		</li>
	);
};

type CommandPanelProps = {
	tab: CommandTab;
	/** The process open in the Processes view, which a command names by default. */
	processId?: string | null;
	processName?: string | null;
	/** After a command changed the ontology, so the view is read again. */
	onApplied?: () => void;
};

/**
 * The chat on the right of the Taxonomy and Processes views in which a
 * member changes the view with text commands, each previewed before it is
 * applied, and the member's history of the view as the server keeps it.
 * Collapses to a handle; open or closed is remembered by the browser.
 */
export const CommandPanel = ({
	tab,
	processId = null,
	processName = null,
	onApplied,
}: CommandPanelProps) => {
	const [open, setOpen] = useState(initiallyOpen);
	const [entries, setEntries] = useState<CommandHistoryEntry[]>([]);
	const [total, setTotal] = useState(0);
	const [loading, setLoading] = useState(true);
	const [loadError, setLoadError] = useState<string | null>(null);
	const [draft, setDraft] = useState('');
	const [pending, setPending] = useState<{ command: string; at: number } | null>(null);
	const [failed, setFailed] = useState<{ command: string; message: string; at: number } | null>(
		null,
	);
	const [busy, setBusy] = useState<string | null>(null);
	const [notes, setNotes] = useState<Record<string, string>>({});
	const [clearing, setClearing] = useState(false);
	const [clearBusy, setClearBusy] = useState(false);
	const [clearError, setClearError] = useState<string | null>(null);
	const listRef = useRef<HTMLOListElement>(null);
	const inputRef = useRef<HTMLTextAreaElement>(null);

	const show = useCallback(
		(res: Awaited<ReturnType<typeof commandsApi.history>>) => {
			setLoading(false);
			if (res.error) {
				setLoadError(res.message ?? 'The commands could not be read.');
				return;
			}
			setLoadError(null);
			setEntries((held) =>
				merged(
					res.data,
					held.filter((entry) => entry.tab === tab),
				),
			);
			setTotal(res.total);
		},
		[tab],
	);

	const load = async () => show(await commandsApi.history(tab, { limit: PAGE }));

	useEffect(() => {
		let gone = false;
		void commandsApi.history(tab, { limit: PAGE }).then((res) => {
			if (!gone) show(res);
		});
		return () => {
			gone = true;
		};
	}, [tab, show]);

	useEffect(() => {
		listRef.current?.scrollTo?.({ top: listRef.current.scrollHeight });
	}, [entries.length, pending, failed]);

	const toggle = () =>
		setOpen((shown) => {
			try {
				window.localStorage.setItem(OPEN_KEY, String(!shown));
			} catch {
				// The choice lasts until the page is reloaded.
			}
			return !shown;
		});

	const loadEarlier = async () => {
		const res = await commandsApi.history(tab, { skip: entries.length, limit: PAGE });
		if (res.error) return;
		setEntries((held) => {
			const ids = new Set(held.map((entry) => entry.id));
			return [...held, ...res.data.filter((entry) => !ids.has(entry.id))];
		});
		setTotal(res.total);
	};

	const send = async (event?: FormEvent) => {
		event?.preventDefault();
		const text = draft.trim();
		if (text === '' || pending != null) return;
		const at = Date.now();
		setDraft('');
		setFailed(null);
		setPending({ command: text, at });
		const res = await commandsApi.interpret(tab, text, processId);
		setPending(null);
		if (res.error) {
			setFailed({ command: text, message: res.message ?? 'The command failed.', at });
			return;
		}
		setEntries((held) => [res.entry, ...held]);
		setTotal((count) => count + 1);
	};

	const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
		if (event.key === 'Enter' && !event.shiftKey) {
			event.preventDefault();
			void send();
		}
	};

	const note = (entry: CommandHistoryEntry, text?: string) =>
		setNotes((held) => {
			const next = { ...held };
			if (text == null) delete next[entry.id];
			else next[entry.id] = text;
			return next;
		});

	const apply = async (entry: CommandHistoryEntry) => {
		if (entry.preview == null) return;
		setBusy(entry.id);
		note(entry);
		const res = await commandsApi.apply(tab, entry.preview);
		if (res.error) {
			note(
				entry,
				res.status === LOCKED
					? `${res.message} The preview is kept: apply it again then.`
					: (res.message ?? 'Nothing was changed.'),
			);
		}
		await load();
		setBusy(null);
		if (!res.error) onApplied?.();
	};

	const cancel = async (entry: CommandHistoryEntry) => {
		if (entry.preview == null) return;
		setBusy(entry.id);
		note(entry);
		await commandsApi.cancel(tab, entry.preview);
		await load();
		setBusy(null);
	};

	const clear = async () => {
		setClearBusy(true);
		const res = await commandsApi.clear(tab);
		setClearBusy(false);
		if (res.error) {
			setClearError(res.message ?? 'The commands could not be cleared.');
			return;
		}
		setEntries([]);
		setTotal(0);
		setNotes({});
		setFailed(null);
		setClearing(false);
	};

	if (!open) {
		return (
			<button
				type="button"
				aria-expanded={false}
				aria-label="Show commands"
				onClick={toggle}
				className="flex h-full w-9 shrink-0 flex-col items-center gap-2 rounded-lg border border-border bg-card py-3 text-xs font-medium text-foreground transition-colors hover:border-primary hover:bg-primary/5"
			>
				<Icon name={IconName.ChatBubble} className="size-4 shrink-0 text-primary" />
				<span className="[writing-mode:vertical-rl]">Commands</span>
			</button>
		);
	}

	const empty = entries.length === 0 && pending == null && failed == null;
	return (
		<aside
			aria-label="Commands"
			className="flex h-full w-[380px] shrink-0 flex-col rounded-lg border border-border bg-card"
		>
			<header className="flex h-11 shrink-0 items-center gap-2 border-b border-border px-3">
				<Icon name={IconName.ChatBubble} className="size-4 shrink-0 text-primary" />
				<h2 className="min-w-0 flex-1 truncate text-sm font-semibold text-foreground">
					Commands
				</h2>
				<Button
					theme={ButtonTheme.Minimal}
					size={Size.SMALL}
					type="button"
					disabled={entries.length === 0}
					onClick={() => {
						setClearError(null);
						setClearing(true);
					}}
				>
					Clear
				</Button>
				<Button
					theme={ButtonTheme.IconNeutral}
					size={Size.SMALL}
					iconOnly
					type="button"
					aria-expanded
					aria-label="Hide commands"
					onClick={toggle}
				>
					<Icon name={IconName.ChevronRight} />
				</Button>
			</header>
			<ol
				ref={listRef}
				aria-label="Command messages"
				className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto px-3 py-3"
			>
				{total > entries.length && (
					<li className="self-center">
						<Button
							theme={ButtonTheme.Minimal}
							size={Size.SMALL}
							type="button"
							onClick={() => void loadEarlier()}
						>
							Earlier commands
						</Button>
					</li>
				)}
				{loading && (
					<li className="text-xs text-muted-foreground">Reading the commands...</li>
				)}
				{loadError != null && (
					<li role="alert" className="text-sm text-destructive-foreground">
						{loadError}
					</li>
				)}
				{!loading && empty && (
					<li className="flex flex-col gap-2 text-sm text-muted-foreground">
						<p>
							Write what to change in the {TAB_NAME[tab]} view. Each command is shown
							first and changes nothing until you apply it.
						</p>
						<ul aria-label="Example commands" className="flex flex-wrap gap-1.5">
							{COMMAND_EXAMPLES[tab].map((example) => (
								<li key={example}>
									<button
										type="button"
										onClick={() => {
											setDraft(example);
											inputRef.current?.focus();
										}}
										className="rounded-full border border-border bg-background px-2.5 py-1 text-left text-xs text-foreground transition-colors hover:border-primary hover:bg-primary/5"
									>
										{example}
									</button>
								</li>
							))}
						</ul>
					</li>
				)}
				{[...entries].reverse().map((entry) => (
					<CommandEntry
						key={entry.id}
						entry={entry}
						busy={busy === entry.id}
						note={notes[entry.id]}
						onApply={(chosen) => void apply(chosen)}
						onCancel={(chosen) => void cancel(chosen)}
					/>
				))}
				{failed != null && (
					<li className="flex flex-col gap-3">
						<MessageBubble
							message={{
								id: 'failed',
								role: 'user',
								content: failed.command,
								timestamp: failed.at,
							}}
						/>
						<p role="alert" className="text-sm text-destructive-foreground">
							{failed.message}
						</p>
					</li>
				)}
				{pending != null && (
					<li className="flex flex-col gap-3">
						<MessageBubble
							message={{
								id: 'pending',
								role: 'user',
								content: pending.command,
								timestamp: pending.at,
							}}
						/>
						<ThinkingMessage steps={[]} />
					</li>
				)}
			</ol>
			<form onSubmit={(event) => void send(event)} className="shrink-0 px-3 pb-3">
				<p className="flex items-center gap-1.5 pb-1.5 text-xs text-muted-foreground">
					<Icon name={IconName.Exploration} className="size-3.5 shrink-0" />
					<span className="min-w-0 truncate">
						Applies to {TAB_NAME[tab]}
						{processName != null ? `, ${processName}` : ''}
					</span>
				</p>
				<div className="flex flex-col rounded-2xl border border-border bg-card p-2 transition-colors focus-within:border-primary">
					<textarea
						ref={inputRef}
						rows={2}
						aria-label="Command"
						value={draft}
						placeholder="Such as: certify all"
						onChange={(event) => setDraft(event.target.value)}
						onKeyDown={onKeyDown}
						className="min-h-12 w-full resize-none bg-transparent px-2 py-1.5 text-sm text-foreground outline-none placeholder:text-muted-foreground"
					/>
					<div className="flex items-center justify-between gap-2 pt-1">
						<span className="pl-2 text-xs text-muted-foreground">
							{pending != null
								? 'Reading the command'
								: 'Enter to send, Shift+Enter for a new line'}
						</span>
						<Button
							theme={ButtonTheme.Primary}
							size={Size.SMALL}
							iconOnly
							rounded
							type="submit"
							disabled={pending != null || draft.trim() === ''}
							aria-label="Send command"
						>
							<Icon name={IconName.Send} className="size-4" />
						</Button>
					</div>
				</div>
			</form>
			<ConfirmModal
				open={clearing}
				title="Clear the commands"
				message={`Your commands in the ${TAB_NAME[tab]} view and their answers are deleted, and a preview not yet applied can no longer be. What they changed stays.`}
				confirmLabel="Clear"
				onConfirm={clear}
				onCancel={() => setClearing(false)}
				confirming={clearBusy}
				error={clearError}
			/>
		</aside>
	);
};
