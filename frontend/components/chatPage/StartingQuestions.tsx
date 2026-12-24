// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from 'react';

import { analyses } from '@/api/analyses';
import { CertificationBadge } from '@/common/CertificationBadge';
import { Icon, IconName } from '@/common/icons';
import { AnalysisState } from '@/enums/analysis';
import { CertificationStatus } from '@/enums/certification';
import { t } from '@/lib/i18n';
import type { CustomAnalysis } from '@/types/analysis';

type StartingQuestionsProps = {
	disabled: boolean;
	onPick: (question: CustomAnalysis) => void;
};

/** Certified questions first, each group in the order the backend gave. */
const byCertification = (a: CustomAnalysis, b: CustomAnalysis) =>
	Number(b.state === AnalysisState.Certified) - Number(a.state === AnalysisState.Certified);

/**
 * The certified and suggested questions, each answered by its query of the
 * semantic layer when picked. Renders nothing while they load, when there
 * are none, and when they cannot be read.
 */
export const StartingQuestions = ({ disabled, onPick }: StartingQuestionsProps) => {
	const [questions, setQuestions] = useState<CustomAnalysis[]>([]);

	useEffect(() => {
		let cancelled = false;
		void analyses
			.suggestions([AnalysisState.Certified, AnalysisState.Suggested])
			.then((res) => {
				if (cancelled) return;
				setQuestions(res.error ? [] : [...(res.data ?? [])].sort(byCertification));
			});
		return () => {
			cancelled = true;
		};
	}, []);

	if (questions.length === 0) return null;

	return (
		<section aria-label={t('chat.starting.label')} className="flex flex-col gap-2">
			<h2 className="text-xs font-medium text-muted-foreground">
				{t('chat.starting.heading')}
			</h2>
			<ul className="grid gap-1.5 sm:grid-cols-2">
				{questions.map((question) => {
					const certified = question.state === AnalysisState.Certified;
					return (
						<li key={question.id} className="flex">
							<button
								type="button"
								disabled={disabled}
								onClick={() => onPick(question)}
								className="flex w-full items-start gap-2.5 rounded-md border border-border bg-background px-3 py-2 text-left text-sm text-foreground transition-colors outline-none hover:border-primary hover:bg-primary/5 focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50 disabled:pointer-events-none disabled:opacity-50 dark:bg-input/30"
							>
								<span className="mt-0.5 shrink-0">
									{certified ? (
										<CertificationBadge
											status={CertificationStatus.Certified}
											iconOnly
											decorative
										/>
									) : (
										<Icon
											name={IconName.Lightning}
											aria-hidden
											className="size-4 text-warning"
										/>
									)}
								</span>
								<span className="flex min-w-0 flex-col">
									<span className="line-clamp-2 font-medium">
										{question.structured_query?.question ?? question.name}
									</span>
									<span className="text-xs text-muted-foreground">
										{certified
											? t('chat.starting.certified')
											: t('chat.starting.suggested')}
									</span>
								</span>
							</button>
						</li>
					);
				})}
			</ul>
		</section>
	);
};
