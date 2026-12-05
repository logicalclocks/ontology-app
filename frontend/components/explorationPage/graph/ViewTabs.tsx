// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { Icon, IconName } from '@/common/icons';
import { Tab, TabList } from '@/common/Tabs';
import { ExplorationLayer } from '@/enums/exploration';
import { TabsVariant } from '@/enums/tabs';

const VIEWS: { view: ExplorationLayer; label: string; icon: IconName }[] = [
	{ view: ExplorationLayer.Semantic, label: 'Semantic objects', icon: IconName.Terms },
	{ view: ExplorationLayer.Data, label: 'Data objects', icon: IconName.Database },
	{ view: ExplorationLayer.Taxonomy, label: 'Taxonomy', icon: IconName.Schema },
	{ view: ExplorationLayer.Processes, label: 'Processes', icon: IconName.Exploration },
];

type ViewTabsProps = {
	layer: ExplorationLayer;
	/** The document views offered (`documentViews`); the two layers always are. */
	offered: ExplorationLayer[];
	onChange: (view: ExplorationLayer) => void;
};

/**
 * The Exploration page's views when the system has documents or a document
 * view is offered; `ViewToggle` otherwise.
 */
export const ViewTabs = ({ layer, offered, onChange }: ViewTabsProps) => (
	<TabList label="Exploration views" variant={TabsVariant.Segmented}>
		{VIEWS.filter(
			({ view }) =>
				view === ExplorationLayer.Semantic ||
				view === ExplorationLayer.Data ||
				offered.includes(view),
		).map(({ view, label, icon }) => (
			<Tab
				key={view}
				variant={TabsVariant.Segmented}
				selected={layer === view}
				onClick={() => onChange(view)}
			>
				<Icon name={icon} />
				{label}
			</Tab>
		))}
	</TabList>
);
