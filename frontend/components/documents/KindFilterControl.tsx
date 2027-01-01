// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { tabClass } from '@/common/Tabs';
import { KindFilter } from '@/enums/documents';
import { TabsVariant } from '@/enums/tabs';
import { t, type TextKey } from '@/lib/i18n';

const LABEL: Record<KindFilter, TextKey> = {
	[KindFilter.All]: 'documents.kindFilter.all',
	[KindFilter.Glossary]: 'documents.kind.glossary',
	[KindFilter.Guide]: 'documents.kind.guide',
	[KindFilter.Policy]: 'documents.kind.policy',
	[KindFilter.Other]: 'documents.kind.other',
};

type KindFilterControlProps = {
	value: KindFilter;
	onChange: (filter: KindFilter) => void;
};

/** All, Glossary, Guide, Policy or Other: which documents the views beside it show. */
export const KindFilterControl = ({ value, onChange }: KindFilterControlProps) => (
	<div
		role="group"
		aria-label={t('documents.kindFilter.label')}
		className="inline-flex h-8 w-fit max-w-full items-center overflow-x-auto rounded-lg border border-border bg-muted p-[3px]"
	>
		{Object.values(KindFilter).map((filter) => (
			<button
				key={filter}
				type="button"
				aria-pressed={value === filter}
				onClick={() => onChange(filter)}
				className={tabClass(value === filter, TabsVariant.Segmented)}
			>
				{t(LABEL[filter])}
			</button>
		))}
	</div>
);
