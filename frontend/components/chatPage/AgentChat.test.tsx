// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { act, cleanup, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { agentChatApi } from '@/api/agentChat';
import { AgentChat, KEEP_TURN_MS } from './AgentChat';

const FRAME = 'Chat with the ontology agent';

beforeEach(() => {
	vi.useFakeTimers();
});

afterEach(() => {
	cleanup();
	vi.useRealTimers();
	vi.restoreAllMocks();
});

const pass = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms));

describe("the agent's chat", () => {
	it("opens once the app keeps the member's token, which it keeps again every minute", async () => {
		let kept = () => {};
		const keep = vi
			.spyOn(agentChatApi, 'keepTurn')
			.mockImplementationOnce(() => new Promise((resolve) => (kept = () => resolve({}))))
			.mockResolvedValue({});
		render(<AgentChat page="agent-chat/" ask="How many orders?" />);

		// The frame asks `ask` as it opens, and the agent then needs the token.
		expect(keep).toHaveBeenCalledTimes(1);
		expect(keep).toHaveBeenCalledWith();
		expect(screen.queryByTitle(FRAME)).toBeNull();
		kept();
		await pass(0);
		expect(screen.getByTitle(FRAME).getAttribute('src')).toBe(
			'agent-chat/?ask=How%20many%20orders%3F',
		);

		await pass(KEEP_TURN_MS - 1);
		expect(keep).toHaveBeenCalledTimes(1);
		await pass(1);
		expect(keep).toHaveBeenCalledTimes(2);
		await pass(2 * KEEP_TURN_MS);
		expect(keep).toHaveBeenCalledTimes(4);
	});

	it('keeps it again when the member comes back to the page', async () => {
		const keep = vi.spyOn(agentChatApi, 'keepTurn').mockResolvedValue({});
		const shown = vi.spyOn(document, 'visibilityState', 'get');
		render(<AgentChat page="agent-chat/" />);
		await pass(0);

		shown.mockReturnValue('hidden');
		act(() => void document.dispatchEvent(new Event('visibilitychange')));
		expect(keep).toHaveBeenCalledTimes(1);
		shown.mockReturnValue('visible');
		act(() => void document.dispatchEvent(new Event('visibilitychange')));
		expect(keep).toHaveBeenCalledTimes(2);
	});

	it('stops once it is closed', async () => {
		const keep = vi.spyOn(agentChatApi, 'keepTurn').mockResolvedValue({});
		const { unmount } = render(<AgentChat page="agent-chat/" />);
		await pass(0);

		unmount();
		document.dispatchEvent(new Event('visibilitychange'));
		vi.advanceTimersByTime(3 * KEEP_TURN_MS);

		expect(keep).toHaveBeenCalledTimes(1);
	});

	it('opens the chat when the app refuses to keep the token', async () => {
		const keep = vi.spyOn(agentChatApi, 'keepTurn').mockResolvedValue({
			error: true,
			status: 401,
			message: 'The request carries no member token for the semantic layer',
		});
		render(<AgentChat page="agent-chat/" />);
		await pass(KEEP_TURN_MS);

		expect(screen.getByTitle(FRAME).getAttribute('src')).toBe('agent-chat/');
		expect(screen.queryByRole('alert')).toBeNull();
		expect(keep).toHaveBeenCalledTimes(2);
	});
});
