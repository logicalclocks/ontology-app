// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { Icon, IconName } from '@/common/icons';
import { ReviewState } from '@/enums/documents';
import { t, type TextKey } from '@/lib/i18n';
import { reviewStateLabel } from './ReviewStateChip';

const MARK: Record<ReviewState, { icon: IconName; color: string; legend: TextKey }> = {
	[ReviewState.Certified]: {
		icon: IconName.Check,
		color: 'text-success-foreground',
		legend: 'documents.review.certified',
	},
	[ReviewState.Extracted]: {
		icon: IconName.ToReview,
		color: 'text-warning',
		legend: 'exploration.review.toReview',
	},
	[ReviewState.Rejected]: {
		icon: IconName.Close,
		color: 'text-destructive-foreground',
		legend: 'documents.review.rejected',
	},
};

const STATES = [ReviewState.Certified, ReviewState.Extracted, ReviewState.Rejected];

/** How a line of a graph is drawn for the review state of the statement it stands for. */
export const reviewStroke = (
	state: ReviewState | null | undefined,
): { lineClass: string; textClass: string; dash?: string; opacity: number } => {
	if (state === ReviewState.Extracted)
		return {
			lineClass: 'stroke-warning',
			textClass: 'fill-warning-foreground',
			dash: '5 4',
			opacity: 0.95,
		};
	if (state === ReviewState.Rejected)
		return {
			lineClass: 'stroke-muted-foreground',
			textClass: 'fill-muted-foreground line-through',
			dash: '2 3',
			opacity: 0.5,
		};
	return { lineClass: 'stroke-primary', textClass: 'fill-muted-foreground', opacity: 0.85 };
};

/**
 * The border of a box for the review state of its statement: `certified`,
 * the box's own border colour, also for what no document states.
 */
export const reviewBorder = (state: ReviewState | null | undefined, certified: string): string => {
	if (state === ReviewState.Extracted) return 'border-dashed border-warning';
	if (state === ReviewState.Rejected) return 'border-dotted border-muted-foreground';
	return certified;
};

/**
 * A statement's review state as a mark beside it. Nothing for a state of
 * null, which is what no document states, such as a Term from data.
 */
export const ReviewStateMark = ({
	state,
	className = 'h-3.5 w-3.5',
}: {
	state: ReviewState | null | undefined;
	className?: string;
}) => {
	const mark = state == null ? undefined : MARK[state];
	if (state == null || mark == null) return null;
	const label = reviewStateLabel(state);
	return (
		<span role="img" aria-label={label} title={label} className="inline-flex">
			<Icon name={mark.icon} aria-hidden className={`shrink-0 ${mark.color} ${className}`} />
		</span>
	);
};

/** What the marks, borders and lines of a view of statements stand for. */
export const ReviewLegend = () => (
	<ul
		aria-label={t('exploration.review.legend')}
		className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground"
	>
		{STATES.map((state) => {
			const stroke = reviewStroke(state);
			return (
				<li key={state} className="flex items-center gap-1.5">
					<Icon
						name={MARK[state].icon}
						aria-hidden
						className={`h-3.5 w-3.5 shrink-0 ${MARK[state].color}`}
					/>
					<svg width="22" height="6" aria-hidden>
						<line
							x1="0"
							y1="3"
							x2="22"
							y2="3"
							className={stroke.lineClass}
							strokeOpacity={stroke.opacity}
							strokeDasharray={stroke.dash}
							strokeWidth={1.5}
						/>
					</svg>
					{t(MARK[state].legend)}
				</li>
			);
		})}
	</ul>
);
