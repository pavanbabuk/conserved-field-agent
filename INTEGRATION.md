# SwarmDesk × CFA Integration Plan

Status: plan v1 — 2026-12-04. Phases P1–P4 are executed by dedicated agents on disjoint branches; P0 items are already merged or open as PRs.

## P0 — Foundations (open PRs)

| PR | Branch | Contents |
|----|--------|----------|
| #1 | `feat/continuous-swarm` | `continuous_swarm.py` (FastCFAAgent + 4-bot swarm loop + WebSocket sender/receiver to `ws://localhost:8090/ws`), 50-ep runners, Kaggle scale tests, dashboards, scale results |
| #2 | `feat/swarm-desk-submodule` | SwarmDesk (`pavanbabuk/swarm-desk`) as git submodule at `swarm_desk/`, pinned at 3c988d5 |

## P1 — Orchestrator (CFA repo, new file only: `swarm_orchestrator.py`)

Single launcher that wires the two repos together:
- start SwarmDesk `app.py` (port 8090), then `continuous_swarm.py`
- health-check the WebSocket link, report office URL + log tail
- `--stop` to tear down both cleanly

## P2 — SwarmDesk hardening (SwarmDesk repo, disjoint files: `app.py` additions + new files)

- REST: `GET /api/state`, `GET /api/bots/{id}`, `POST /api/bots/{id}/command`
- state persistence: `state_store.py` (JSON snapshot per second, 1h rolling)
- `README.md` (setup, run, API reference, WS message schema)

## P3 — Live metrics dashboard (CFA repo, new file only: `swarm_dashboard_v2.html`)

- live PAC chart (mean + best), episode counter, per-module sparsity
- polls `GET /api/state` (P2) with fallback to `/tmp/swarm_state.json`
- alerts strip for breakthroughs (PAC ≤ 0.001)

## P4 — CI + tests (CFA repo, new paths only: `.github/`, `tests/`)

- `tests/test_continuous_swarm.py`: FastCFAAgent convergence (PAC decreasing over N episodes), `ContinuousSwarm` state-file bridge writes, `_handle_ws_command` approve/reset paths
- `tests/test_smoke.py` (moved from root smoke test)
- GitHub Actions `ci.yaml`: pytest on push, both Python 3.9/3.11

## Merge order & conflict policy

P1–P4 touch disjoint files; merge in any order. P2 lives in the SwarmDesk repo — bump the submodule pointer after it lands.
