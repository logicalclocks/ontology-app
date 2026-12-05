// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';

import { documentsApi } from '@/api/documents';
import { Button } from '@/common/Button';
import { CHECKBOX_CLASS } from '@/common/fieldClasses';
import { Icon, IconName } from '@/common/icons';
import { ButtonTheme, Size } from '@/enums/button';
import type { ProjectFile } from '@/types/documents';

/** Items a directory shows at first, and how many more each "Show more" adds. */
const PAGE = 200;
/** The most items of one directory the app lists in one request. */
const MOST = 1000;

const rowClassName =
	'flex min-h-8 items-center gap-2 rounded-lg px-2 text-sm text-foreground hover:bg-muted/90';

type PickerProps = {
	/** Chosen files and directories, by path. */
	selected: ReadonlySet<string>;
	onToggle: (item: ProjectFile) => void;
};

const indent = (depth: number) => ({ paddingLeft: 8 + depth * 16 });

const Directory = ({
	path,
	depth,
	selected,
	onToggle,
}: PickerProps & { path: string; depth: number }) => {
	const [limit, setLimit] = useState(PAGE);
	const [open, setOpen] = useState<Record<string, boolean>>({});
	const { data, error, isPending } = useQuery({
		queryKey: ['project-files', path, limit],
		queryFn: async () => {
			const res = await documentsApi.projectFiles(path, 0, limit);
			if (res.error) throw new Error(res.message ?? 'Could not list this directory.');
			return { items: res.data ?? [], count: res.count ?? null, more: !!res.has_more };
		},
	});
	const note = (text: string, alert = false) => (
		<li
			role={alert ? 'alert' : undefined}
			className={`px-2 text-xs ${alert ? 'text-destructive-foreground' : 'text-muted-foreground'}`}
			style={indent(depth + 1)}
		>
			{text}
		</li>
	);

	if (isPending) return <ul>{note('Loading…')}</ul>;
	if (error != null) return <ul>{note(error.message, true)}</ul>;
	return (
		<ul className="space-y-0.5" role={depth === 0 ? 'tree' : 'group'}>
			{data.items.map((item) => (
				<li
					key={item.path}
					role="treeitem"
					aria-expanded={item.dir ? !!open[item.path] : undefined}
				>
					<div className={rowClassName} style={indent(depth)}>
						{item.dir ? (
							<button
								type="button"
								className="inline-flex w-4 shrink-0 items-center justify-center text-muted-foreground"
								aria-label={`${open[item.path] ? 'Close' : 'Open'} ${item.name}`}
								onClick={() =>
									setOpen((current) => ({
										...current,
										[item.path]: !current[item.path],
									}))
								}
							>
								<Icon
									name={IconName.ChevronRight}
									className={`size-3.5 transition-transform ${open[item.path] ? 'rotate-90' : ''}`}
								/>
							</button>
						) : (
							<span className="w-4 shrink-0" aria-hidden />
						)}
						<input
							type="checkbox"
							className={CHECKBOX_CLASS}
							checked={selected.has(item.path)}
							onChange={() => onToggle(item)}
							aria-label={`Choose ${item.path}`}
						/>
						<Icon
							name={item.dir ? IconName.Folder : IconName.Document}
							className="size-4 shrink-0 text-muted-foreground"
						/>
						<span className="min-w-0 truncate">{item.name}</span>
					</div>
					{item.dir && open[item.path] && (
						<Directory
							path={item.path}
							depth={depth + 1}
							selected={selected}
							onToggle={onToggle}
						/>
					)}
				</li>
			))}
			{data.items.length === 0 && note('Empty')}
			{data.more &&
				(limit < MOST ? (
					<li style={indent(depth + 1)}>
						<Button
							theme={ButtonTheme.Minimal}
							size={Size.SMALL}
							type="button"
							onClick={() => setLimit((current) => Math.min(current + PAGE, MOST))}
						>
							{data.count == null
								? 'Show more'
								: `Show more (${data.count - data.items.length} left)`}
						</Button>
					</li>
				) : (
					note(
						`The first ${MOST}${data.count == null ? '' : ` of ${data.count}`}: choose the directory to read every file in it.`,
					)
				))}
		</ul>
	);
};

/**
 * The project's files and directories as the app lists them, one directory
 * at a time when it is opened, each with a checkbox: a file is read alone, a
 * directory with the files in it. Another member's home and the system's own
 * directory are not listed.
 */
export const ProjectFilePicker = ({ selected, onToggle }: PickerProps) => (
	<div
		className="max-h-72 overflow-y-auto rounded-lg border border-border bg-card p-2"
		aria-label="Project files"
	>
		<Directory path="" depth={0} selected={selected} onToggle={onToggle} />
	</div>
);
