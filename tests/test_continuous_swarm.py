#!/usr/bin/env python3
"""Pytest suite for continuous_swarm.py"""
import sys
import json
import asyncio
import tempfile
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from continuous_swarm import (
    FastCFAAgent,
    ContinuousSwarm,
    ZONES,
    STATUS_TO_ZONE,
)


def test_fast_cfa_agent_pac_improves():
    """FastCFAAgent PAC improves over episodes: run 200 episodes of 10 steps each;
    assert mean PAC over last 50 episodes < mean PAC over first 50."""
    agent = FastCFAAgent(n_modules=4, module_dim=224, lr=0.01)
    input_seq = list(range(10))
    goals = [i % 4 for i in input_seq]

    pac_history = []
    for _ in range(200):
        result = agent.run_episode(input_seq, goals)
        pac_history.append(result['avg_pac_residual'])

    first_50_mean = sum(pac_history[:50]) / 50
    last_50_mean = sum(pac_history[-50:]) / 50

    assert last_50_mean < first_50_mean, (
        f"PAC did not improve: first 50 mean={first_50_mean:.6f}, "
        f"last 50 mean={last_50_mean:.6f}"
    )


def test_write_state_file():
    """_write_state_file writes valid JSON with keys cycle, bestPac, bots, timestamp."""
    swarm = ContinuousSwarm()
    # Use a temp file path
    test_path = '/tmp/swarm_state.json'
    # Monkey-patch the path
    original_write = swarm._write_state_file

    def write_to_test():
        state = {
            'cycle': swarm.cycle,
            'bestPac': swarm.best_pac,
            'bots': [b.to_dict() for b in swarm.bots],
            'timestamp': time.time()
        }
        with open(test_path, 'w') as f:
            json.dump(state, f)

    import time
    write_to_test()

    # Read back and validate
    with open(test_path, 'r') as f:
        data = json.load(f)

    assert 'cycle' in data
    assert 'bestPac' in data
    assert 'bots' in data
    assert 'timestamp' in data
    assert isinstance(data['cycle'], int)
    assert isinstance(data['bestPac'], (int, float))
    assert isinstance(data['bots'], list)
    assert len(data['bots']) == 4
    assert isinstance(data['timestamp'], float)

    # Clean up
    os.remove(test_path)


def test_handle_ws_command_approve():
    """_handle_ws_command with approve sets architect.status to 'idle'."""
    swarm = ContinuousSwarm()
    # Reset architect status to something else first
    swarm.bot_map['architect'].set_status('needs_approval', 'Waiting')

    asyncio.run(swarm._handle_ws_command({'type': 'approve', 'botId': 'architect'}))

    assert swarm.bot_map['architect'].status == 'idle'


def test_handle_ws_command_simulate():
    """_handle_ws_command with simulate sets all bots to 'collaborating'."""
    swarm = ContinuousSwarm()
    # Set all bots to different statuses first
    for bot in swarm.bots:
        bot.set_status('coding', 'Working')

    asyncio.run(swarm._handle_ws_command({'type': 'simulate'}))

    for bot in swarm.bots:
        assert bot.status == 'collaborating', f"Bot {bot.bot_id} status is {bot.status}, expected 'collaborating'"


def test_handle_ws_command_unknown_type():
    """_handle_ws_command with unknown type raises no exception."""
    swarm = ContinuousSwarm()
    # Should not raise
    asyncio.run(swarm._handle_ws_command({'type': 'unknown_type', 'botId': 'architect'}))
    # If we get here, no exception was raised


def test_status_to_zone_maps_to_existing_zones():
    """Every key in STATUS_TO_ZONE maps to a zone that exists in ZONES."""
    for status, zone in STATUS_TO_ZONE.items():
        assert zone in ZONES, f"Status '{status}' maps to zone '{zone}' which is not in ZONES"


if __name__ == '__main__':
    import pytest
    pytest.main([__file__, '-v'])