// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { t } from '@/lib/i18n';
import type { ChangeLine } from '@/types/agentChanges';

const LOOK = {
	added: { mark: '+', className: 'bg-success/10 text-success-foreground' },
	removed: { mark: '-', className: 'bg-destructive/10 text-destructive-foreground' },
	same: { mark: ' ', className: 'text-muted-foreground' },
} as const;

const TAG = { added: 'ins', removed: 'del', same: 'div' } as const;

/** The lines a change adds and removes, with those beside them. */
export const ChangeLines = ({ lines }: { lines: ChangeLine[] }) => (
	<div className="overflow-hidden rounded-md border border-border font-mono text-xs leading-relaxed">
		{lines.map((line, index) => {
			if (line.op === 'skipped') {
				return (
					<div key={index} className="bg-muted px-3 py-0.5 text-muted-foreground">
						{t('chat.change.sameLines', { count: line.count ?? 0 })}
					</div>
				);
			}
			const Line = TAG[line.op];
			const { mark, className } = LOOK[line.op];
			return (
				<Line key={index} className={`flex gap-2 px-3 py-0.5 no-underline ${className}`}>
					<span aria-hidden className="w-2 shrink-0 select-none">
						{mark}
					</span>
					<span className="min-w-0 whitespace-pre-wrap wrap-anywhere">
						{line.text || ' '}
					</span>
				</Line>
			);
		})}
	</div>
);
