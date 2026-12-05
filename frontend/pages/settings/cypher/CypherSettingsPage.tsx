// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { useState, type KeyboardEvent } from 'react';
import { useQuery } from '@tanstack/react-query';

import { graphApi } from '@/api/graph';
import { Button } from '@/common/Button';
import { SELECT_CLASS, TEXTAREA_CLASS } from '@/common/fieldClasses';
import { Table } from '@/common/Table';
import { SettingsLoading } from '@/components/settings/SettingsLoading';
import { ButtonTheme, Size } from '@/enums/button';
import { GraphStore } from '@/enums/graph';
import type { CypherAnswer, CypherStore } from '@/types/graph';

/** Statements over the wwi order desk's ontology that show what the graph holds. */
export const EXAMPLES = [
	{
		label: 'Terms',
		statement: 'MATCH (t:Term) RETURN t.name, t.description ORDER BY t.name LIMIT 25',
	},
	{
		label: 'Process steps',
		statement:
			'MATCH (p:Process)-[:HAS_STEP]->(s:Step) RETURN p.name, s.position, s.text ORDER BY p.name, s.position LIMIT 50',
	},
	{
		label: 'Terms and their tables',
		statement: 'MATCH (t:Term)<-[:REPRESENTS]-(x:Table) RETURN t.name, x.name LIMIT 50',
	},
];

const ROW_LIMIT = 200;

const storeLabel = ({ store, generation }: CypherStore): string => {
	if (store === GraphStore.Graph) return `Graph store, generation ${generation} (served)`;
	return generation == null
		? 'Project’s copy: not built yet, a job builds it when it ends'
		: `Project’s copy, generation ${generation}`;
};

const cellText = (value: unknown): string => {
	if (value === null) return 'null';
	if (typeof value === 'string') return value;
	if (typeof value === 'object') return JSON.stringify(value);
	return String(value);
};

const Results = ({ answer }: { answer: CypherAnswer }) => (
	<div className="mt-4">
		<p className="mb-2 text-xs text-muted-foreground">
			{answer.truncated
				? `First ${answer.rows.length} rows, some values cut`
				: `${answer.rows.length} ${answer.rows.length === 1 ? 'row' : 'rows'}`}
			{` in ${answer.ms} ms, from ${storeLabel(answer)}`}
		</p>
		<Table
			columns={answer.columns.map((column, index) => ({
				key: `${index}`,
				header: column,
				cell: (row: unknown[]) => (
					<span
						className={`font-mono text-xs whitespace-pre-wrap ${row[index] === null ? 'text-muted-foreground' : ''}`}
					>
						{cellText(row[index])}
					</span>
				),
			}))}
			rows={answer.rows}
			rowKey={(_, index) => `${index}`}
			layout="auto"
			scrollClassName="max-h-[60vh] overflow-auto"
			emptyMessage="No rows"
		/>
	</div>
);

/** Settings, Cypher: one read-only statement on the ontology graph. */
export const CypherSettingsPage = () => {
	const { data: stores, error: storesError } = useQuery({
		queryKey: ['graph', 'stores'],
		queryFn: async () => {
			const res = await graphApi.stores();
			if (res.error) throw new Error(res.message ?? 'Failed to read the graph stores.');
			return res;
		},
		staleTime: 0,
	});
	const [statement, setStatement] = useState(EXAMPLES[0].statement);
	const [store, setStore] = useState<GraphStore | null>(null);
	const [running, setRunning] = useState(false);
	const [answer, setAnswer] = useState<CypherAnswer | null>(null);
	const [error, setError] = useState<string | null>(null);

	if (stores == null) return <SettingsLoading error={storesError} />;
	const chosen = store ?? stores.stores[0]?.store ?? GraphStore.Copy;

	const run = async () => {
		if (running || statement.trim() === '') return;
		setRunning(true);
		setError(null);
		const res = await graphApi.query({ query: statement, store: chosen, limit: ROW_LIMIT });
		setRunning(false);
		if (res.error) {
			setAnswer(null);
			setError(res.message ?? 'The statement failed.');
			return;
		}
		setAnswer(res);
	};

	const runOnShortcut = (event: KeyboardEvent<HTMLTextAreaElement>) => {
		if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
			event.preventDefault();
			void run();
		}
	};

	return (
		<div className="h-full overflow-auto p-6">
			<div className="w-full max-w-5xl">
				<h2 className="mb-1 text-base font-semibold text-foreground">Cypher</h2>
				<p className="mb-4 text-sm text-muted-foreground">
					Read the ontology graph with one Cypher statement. Nothing is written: the
					statement runs read-only, for at most 10 seconds, and shows its first{' '}
					{ROW_LIMIT} rows.
				</p>

				<div className="mb-3 flex items-center gap-2 text-sm text-foreground">
					<span className="font-medium">Reads</span>
					{stores.owner ? (
						<select
							className={SELECT_CLASS}
							aria-label="Store"
							value={chosen}
							onChange={(event) => setStore(event.target.value as GraphStore)}
						>
							{stores.stores.map((found) => (
								<option key={found.store} value={found.store}>
									{storeLabel(found)}
								</option>
							))}
						</select>
					) : (
						<span>{stores.stores.map(storeLabel).join(', ')}</span>
					)}
				</div>
				{!stores.owner && (
					<p className="mb-3 text-xs text-muted-foreground">
						The project’s copy leaves out what an Observer may not see, such as the
						tagging rules and the columns’ sample values; only the system’s owner reads
						the graph store.
					</p>
				)}

				<textarea
					className={`min-h-32 resize-y font-mono ${TEXTAREA_CLASS}`}
					aria-label="Cypher statement"
					spellCheck={false}
					value={statement}
					onChange={(event) => setStatement(event.target.value)}
					onKeyDown={runOnShortcut}
				/>
				<div className="mt-2 flex flex-wrap items-center gap-2">
					<Button
						theme={ButtonTheme.Primary}
						size={Size.REGULAR}
						type="button"
						loading={running}
						disabled={statement.trim() === ''}
						onClick={() => void run()}
					>
						Run
					</Button>
					<span className="text-xs text-muted-foreground">Ctrl+Enter</span>
					<span className="ml-4 text-xs text-muted-foreground">Examples:</span>
					{EXAMPLES.map((example) => (
						<Button
							key={example.label}
							theme={ButtonTheme.Secondary}
							size={Size.SMALL}
							type="button"
							title={example.statement}
							onClick={() => setStatement(example.statement)}
						>
							{example.label}
						</Button>
					))}
				</div>

				{error != null && (
					<pre
						role="alert"
						className="mt-4 overflow-x-auto rounded-lg border border-destructive/30 bg-destructive/10 p-3 text-xs whitespace-pre-wrap text-destructive-foreground"
					>
						{error}
					</pre>
				)}
				{answer != null && error == null && <Results answer={answer} />}
			</div>
		</div>
	);
};
