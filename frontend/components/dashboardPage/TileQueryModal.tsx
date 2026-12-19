// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { Link } from 'react-router';

import { formatDate } from '@/common/date';
import { Icon, IconName } from '@/common/icons';
import { Modal, ModalBody, ModalTitle } from '@/common/modal';
import { SemanticQuerySection } from '@/components/chatPage/SemanticQuerySection';
import { useMe } from '@/hooks/useMe';
import { t } from '@/lib/i18n';
import type { DashboardTile } from '@/types/dashboard';
import type { SemanticQuery } from '@/types/semanticQuery';

type TileQueryModalProps = {
	/** The tile whose query is shown; null closes the dialog. */
	tile: DashboardTile | null;
	onClose: () => void;
};

/** Where the tile came from, and the way back to it for the member who can open it. */
const TileSource = ({ tile }: { tile: DashboardTile }) => {
	const { me } = useMe();
	const { source } = tile;
	if (source == null) return null;
	if (source.available && source.conversation_id != null) {
		const to =
			`/chat?focus=${encodeURIComponent(source.conversation_id)}` +
			(source.message_id != null ? `&message=${encodeURIComponent(source.message_id)}` : '');
		return (
			<Link
				to={to}
				className="inline-flex w-fit items-center gap-1.5 text-sm text-primary-strong underline underline-offset-2 outline-none hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50"
			>
				<Icon name={IconName.ChatBubble} className="size-4" aria-hidden />
				{t('dashboard.query.openConversation')}
			</Link>
		);
	}
	return (
		<p className="text-xs text-muted-foreground">
			{tile.created_by === me?.username
				? t('dashboard.query.conversationDeleted')
				: t('dashboard.query.othersConversation', { user: tile.created_by })}
		</p>
	);
};

/**
 * What produced a tile: its semantic query with the MetricFlow SQL sent for it
 * and the SQL the semantic layer compiled, as the chat shows an answer's, and
 * the conversation it came from.
 */
export const TileQueryModal = ({ tile, onClose }: TileQueryModalProps) => {
	if (tile == null) return null;
	// A tile the member has no result of still has the request it runs.
	const query: SemanticQuery = tile.result?.semantic_query ?? {
		project: '',
		build: null,
		kind: tile.kind,
		request: tile.request,
	};
	return (
		<Modal open onClose={onClose} className="w-full max-w-2xl">
			<ModalTitle
				onClose={onClose}
				description={t('dashboard.query.addedBy', {
					user: tile.created_by,
					date: formatDate(tile.created_at),
				})}
			>
				{tile.title}
			</ModalTitle>
			<ModalBody>
				<SemanticQuerySection query={query} />
				<TileSource tile={tile} />
			</ModalBody>
		</Modal>
	);
};
