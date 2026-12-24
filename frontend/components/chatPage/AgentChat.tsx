// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { t } from '@/lib/i18n';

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
 * its traces, and has this app keep the member's token for the agent's
 * questions under a session of its own (`POST api/agent-chat/turn`).
 */
export const AgentChat = ({ page, ask = null }: AgentChatProps) => (
	<iframe
		title={t('chat.agent.frameTitle')}
		src={ask ? `${page}?ask=${encodeURIComponent(ask)}` : page}
		className="h-full w-full border-0 bg-background"
	/>
);
