// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { requests } from './requests';
import type { ResponseWithError } from './types';

/** Whether the app serves the chat of the system's agent deployment, and where. */
export type AgentChatStatus = {
	enabled: boolean;
	/** The chat page, relative to the app; null when it is off. */
	page: string | null;
};

export const agentChatApi = {
	status: (): Promise<ResponseWithError<AgentChatStatus>> =>
		requests.get<AgentChatStatus>('agent-chat'),
	/**
	 * Has the app keep the member's semantic-layer token, which Hopsworks
	 * sends with this request and which lives five minutes, for the questions
	 * the agent asks the app for this member: of `conversationId`, the app's
	 * conversation, or of any when it is not given.
	 */
	keepTurn: (conversationId: string | null = null): Promise<ResponseWithError<unknown>> =>
		requests.post<unknown>(
			'agent-chat/turn',
			conversationId != null ? { conversation_id: conversationId } : {},
		),
};
