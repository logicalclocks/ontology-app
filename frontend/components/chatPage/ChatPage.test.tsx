// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { cleanup, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { agentChatApi } from '@/api/agentChat';
import { EDITOR, renderWithMe } from '@/test/renderWithMe';
import { ChatPage } from './ChatPage';

vi.mock('./ChatView', () => ({
	ChatView: ({ readOnly = false }: { readOnly?: boolean }) => (
		<output data-testid="own-chat">{readOnly ? 'kept conversation' : 'own chat'}</output>
	),
}));

const served = (enabled: boolean) => {
	vi.spyOn(agentChatApi, 'keepTurn').mockResolvedValue({});
	return vi
		.spyOn(agentChatApi, 'status')
		.mockResolvedValue({ enabled, page: enabled ? 'agent-chat/' : null });
};

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
});

describe('the Chat page', () => {
	it("frames the agent's chat where the app serves it", async () => {
		served(true);
		renderWithMe(<ChatPage />, EDITOR, '/chat');

		const frame = await screen.findByTitle('Chat with the ontology agent');
		expect(frame.getAttribute('src')).toBe('agent-chat/');
		expect(screen.queryByTestId('own-chat')).toBeNull();
		expect(agentChatApi.keepTurn).toHaveBeenCalledTimes(1);
	});

	it('hands a question from the search panel to it', async () => {
		served(true);
		renderWithMe(<ChatPage />, EDITOR, '/chat?ask=How%20many%20orders%3F&n=1');

		const frame = await screen.findByTitle('Chat with the ontology agent');
		expect(frame.getAttribute('src')).toBe('agent-chat/?ask=How%20many%20orders%3F');
	});

	it('opens a linked conversation as the app kept it, to read', async () => {
		served(true);
		renderWithMe(<ChatPage />, EDITOR, '/chat?focus=c-1&message=m-1');

		await waitFor(() =>
			expect(screen.getByTestId('own-chat').textContent).toBe('kept conversation'),
		);
		expect(screen.queryByTitle('Chat with the ontology agent')).toBeNull();
	});

	it("is the app's own chat without an agent", async () => {
		served(false);
		renderWithMe(<ChatPage />, EDITOR, '/chat');

		await waitFor(() => expect(screen.getByTestId('own-chat').textContent).toBe('own chat'));
		// The app's own chat sends the member's token with each question itself.
		expect(agentChatApi.keepTurn).not.toHaveBeenCalled();
	});

	it("is the app's own chat when the app cannot say", async () => {
		vi.spyOn(agentChatApi, 'status').mockResolvedValue({
			error: true,
			message: 'Not Found',
		} as never);
		renderWithMe(<ChatPage />, EDITOR, '/chat');

		await waitFor(() => expect(screen.getByTestId('own-chat').textContent).toBe('own chat'));
	});
});
