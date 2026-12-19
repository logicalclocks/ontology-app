// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useMemo, useRef, useState, type MouseEvent } from 'react';
import { useParams } from 'react-router';

import { conversationsApi, toConversation } from '@/api/conversations';
import { dashboardApi } from '@/api/dashboard';
import { Notifier } from '@/common/notifier';
import { columnLabels, showsPart, tileAnswerId } from '@/lib/answerMessages';
import { showsGraphItems } from '@/lib/graphItems';
import { t } from '@/lib/i18n';
import type { ChatMessage } from '@/types/chat';
import type { DashboardTile } from '@/types/dashboard';
import { AddToDashboard } from './AddToDashboard';
import { MessageBubble } from './MessageBubble';

/** What the page tells the frame around it of its height, to be sized to it. */
export const ANSWER_HEIGHT = 'ontology-answer-height';

/** The page that shows this one: the app, around the agent's chat page. */
const appFrame = (): Window | null => {
	try {
		const frame = window.parent?.parent;
		return frame != null && frame !== window && frame.location.origin === location.origin
			? frame
			: null;
	} catch {
		return null;
	}
};

/**
 * One kept answer without its text: its query, its rows as the chart or
 * table the member was shown, a drafted metric, its citations and sources.
 * The agent's chat page shows it under the reply it belongs to, in a frame
 * sized to it, so a link here opens in the app around that page.
 */
export const AnswerView = () => {
	const { conversationId = '', messageId = '' } = useParams();
	const [messages, setMessages] = useState<ChatMessage[] | null | undefined>(undefined);
	const [tiles, setTiles] = useState<ReadonlySet<string>>(new Set());

	useEffect(() => {
		let active = true;
		conversationsApi
			.get(conversationId)
			.then((detail) => {
				if (active) setMessages(toConversation(detail).messages);
			})
			.catch(() => {
				if (active) setMessages(null);
			});
		void dashboardApi.get(false).then((res) => {
			if (!active || res.error) return;
			setTiles(
				new Set(
					res.data.tiles.flatMap((tile) =>
						tile.source?.message_id ? [tile.source.message_id] : [],
					),
				),
			);
		});
		return () => {
			active = false;
		};
	}, [conversationId]);

	// The answer and what was kept after it, up to the next question.
	const range = useMemo(() => {
		if (messages == null) return null;
		const start = messages.findIndex((message) => message.persistedId === messageId);
		if (start < 0) return null;
		let end = start + 1;
		while (end < messages.length && messages[end].role === 'assistant') end += 1;
		return { start, end };
	}, [messages, messageId]);

	const root = useRef<HTMLDivElement>(null);
	useEffect(() => {
		const element = root.current;
		if (element == null || window.parent === window || typeof ResizeObserver === 'undefined')
			return;
		const report = () =>
			window.parent.postMessage(
				{ type: ANSWER_HEIGHT, height: Math.ceil(element.getBoundingClientRect().height) },
				location.origin,
			);
		const observer = new ResizeObserver(report);
		observer.observe(element);
		report();
		return () => observer.disconnect();
	}, [messages, range]);

	const openInApp = (event: MouseEvent<HTMLDivElement>) => {
		const link = (event.target as HTMLElement).closest?.('a[href^="#/"]');
		const frame = appFrame();
		if (link == null || frame == null) return;
		if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
		event.preventDefault();
		frame.location.hash = link.getAttribute('href') ?? '';
	};

	const added = (tile: DashboardTile) => {
		const id = tile.source?.message_id;
		if (id) setTiles((prev) => new Set(prev).add(id));
	};

	if (messages === undefined) return null;
	if (messages == null || range == null) {
		return (
			<div ref={root}>
				<p className="p-2 text-xs text-muted-foreground">{t('chat.agent.answerGone')}</p>
			</div>
		);
	}
	return (
		<div
			ref={root}
			className="flex flex-col gap-2 bg-background p-1"
			onClickCapture={openInApp}
		>
			{messages.slice(range.start, range.end).map((message, offset) => {
				const index = range.start + offset;
				const answerId = tileAnswerId(messages, index);
				return (
					<MessageBubble
						key={message.id}
						message={message}
						hideText={offset === 0}
						hideTime
						graphItems={showsGraphItems(messages, index)}
						part={showsPart(messages, index)}
						labels={columnLabels(messages, index)}
						footer={
							answerId != null ? (
								<AddToDashboard
									conversationId={conversationId}
									messageId={answerId}
									added={tiles.has(answerId)}
									onAdded={added}
								/>
							) : undefined
						}
					/>
				);
			})}
			<Notifier />
		</div>
	);
};
