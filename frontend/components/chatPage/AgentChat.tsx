// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from 'react';

import { agentChatApi } from '@/api/agentChat';
import { Spinner } from '@/common/Spinner';
import { t } from '@/lib/i18n';

/**
 * Milliseconds between two requests that have the app keep the member's
 * semantic-layer token: the token lives five minutes, so the one the app
 * holds always has most of that left when the agent asks.
 */
export const KEEP_TURN_MS = 60_000;

type AgentChatProps = {
	/** The chat page, relative to the app. */
	page: string;
	/** A question it asks when it opens. */
	ask?: string | null;
};

/**
 * The chat of the system's agent deployment, in a frame: the agent SDK's
 * page, which the app builds and serves beside this one. It keeps each
 * member's conversations, shows the agent's steps and records feedback on
 * its traces.
 *
 * The agent asks the app each question for the member, and the app runs its
 * queries as that member with a token only this page's own requests carry.
 * So while the page is shown it has the app keep that token, once before the
 * frame opens, since `ask` is asked as it does, then every minute and when
 * the member comes back to the page, whose timers the browser may have
 * stopped. A request that fails is not said here: the agent's reply says why
 * it could not query.
 */
export const AgentChat = ({ page, ask = null }: AgentChatProps) => {
	const [asked, setAsked] = useState(false);

	useEffect(() => {
		let active = true;
		const keep = () => agentChatApi.keepTurn();
		const keepWhenShown = () => {
			if (document.visibilityState === 'visible') void keep();
		};
		void keep().finally(() => {
			if (active) setAsked(true);
		});
		const timer = window.setInterval(() => void keep(), KEEP_TURN_MS);
		document.addEventListener('visibilitychange', keepWhenShown);
		return () => {
			active = false;
			window.clearInterval(timer);
			document.removeEventListener('visibilitychange', keepWhenShown);
		};
	}, []);

	if (!asked) {
		return (
			<div className="flex h-full items-center justify-center">
				<Spinner aria-label={t('common.spinner.loading')} className="size-6 text-primary" />
			</div>
		);
	}
	return (
		<iframe
			title={t('chat.agent.frameTitle')}
			src={ask ? `${page}?ask=${encodeURIComponent(ask)}` : page}
			className="h-full w-full border-0 bg-background"
		/>
	);
};
