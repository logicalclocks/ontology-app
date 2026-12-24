// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useRef, type ReactNode } from 'react';
import type { ChatMessage, GraphStep } from '@/types/chat';
import type { DashboardTile } from '@/types/dashboard';
import { Icon, IconName } from '@/common/icons';
import { SkeletonBlock } from '@/common/Skeleton';
import { columnLabels, showsPart, tileAnswerId } from '@/lib/answerMessages';
import { showsGraphItems } from '@/lib/graphItems';
import { t } from '@/lib/i18n';
import { AddToDashboard } from './AddToDashboard';
import { MessageBubble, messageElementId } from './MessageBubble';
import { ThinkingMessage } from './ThinkingMessage';

/** What lets an answer's chart or table be saved as a tile of the dashboard. */
export type MessageListDashboard = {
	conversationId: string;
	/** The answers that are tiles already, by the id the server keeps their message under. */
	tiles: ReadonlySet<string>;
	onAdded: (tile: DashboardTile) => void;
};

type MessageListProps = {
	messages: ChatMessage[];
	isLoading: boolean;
	steps: GraphStep[];
	/** SQL the running agent has produced but not finished executing. */
	liveSql?: string | null;
	messageListLoading?: boolean;
	/** Shown under the welcome while the conversation is empty. */
	starter?: ReactNode;
	/** Absent where nothing can be added: no conversation to name the answer by. */
	dashboard?: MessageListDashboard;
	/** A message a link led to, by the id the server keeps it under: shown first, and marked. */
	focusMessageId?: string | null;
};

export const MessageList = ({
	messages,
	isLoading,
	steps,
	liveSql,
	messageListLoading = false,
	starter,
	dashboard,
	focusMessageId = null,
}: MessageListProps) => {
	const bottomRef = useRef<HTMLDivElement>(null);
	const shownFocusRef = useRef<string | null>(null);

	// Re-pin to the bottom whenever the rendered content grows. `steps` is
	// tracked by identity rather than length because a step event that only
	// attaches a node's thought keeps the list the same length while making it
	// taller, and `liveSql` because the SQL block lands between step events —
	// neither would scroll into view otherwise.
	useEffect(() => {
		// Once, when its conversation has loaded: what grows the list after
		// that is a new turn, which is at the bottom.
		if (focusMessageId != null && shownFocusRef.current !== focusMessageId) {
			const focused = document.getElementById(messageElementId(focusMessageId));
			if (focused != null) {
				shownFocusRef.current = focusMessageId;
				focused.scrollIntoView({ block: 'center' });
				return;
			}
		}
		bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
	}, [messages.length, isLoading, steps, liveSql, focusMessageId]);

	if (messageListLoading) {
		return (
			<div
				className="mx-auto flex w-full max-w-3xl flex-1 flex-col gap-4 px-4 py-6"
				role="status"
				aria-label={t('chat.messages.loading')}
			>
				<SkeletonBlock className="ml-auto h-10 w-1/2" />
				<SkeletonBlock className="h-16 w-4/5" />
				<SkeletonBlock className="h-24 w-full" />
			</div>
		);
	}

	if (messages.length === 0 && !isLoading) {
		return (
			<div className="flex min-h-0 flex-1 flex-col overflow-y-auto">
				<div className="mx-auto flex w-full max-w-3xl flex-1 flex-col justify-center gap-6 px-4 py-10">
					<div className="flex flex-col gap-2">
						<Icon name={IconName.Logo} className="size-8 text-primary" aria-hidden />
						<h1 className="text-lg font-medium text-foreground">
							{t('chat.messages.emptyTitle')}
						</h1>
						<p className="max-w-xl text-sm text-muted-foreground">
							{t('chat.messages.emptyDescription')}
						</p>
					</div>
					{starter}
				</div>
			</div>
		);
	}

	return (
		<div className="min-h-0 flex-1 overflow-y-auto">
			<div className="mx-auto flex w-full max-w-3xl flex-col gap-5 px-4 py-6">
				{messages.map((msg, index) => {
					const answerId = dashboard != null ? tileAnswerId(messages, index) : null;
					return (
						<MessageBubble
							key={msg.id}
							message={msg}
							highlighted={
								focusMessageId != null && msg.persistedId === focusMessageId
							}
							graphItems={showsGraphItems(messages, index)}
							part={showsPart(messages, index)}
							labels={columnLabels(messages, index)}
							footer={
								dashboard != null && answerId != null ? (
									<AddToDashboard
										conversationId={dashboard.conversationId}
										messageId={answerId}
										added={dashboard.tiles.has(answerId)}
										onAdded={dashboard.onAdded}
									/>
								) : undefined
							}
						/>
					);
				})}
				{isLoading && <ThinkingMessage steps={steps} liveSql={liveSql} />}
				<div ref={bottomRef} />
			</div>
		</div>
	);
};
