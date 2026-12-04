#!/usr/bin/env python3
"""
SwarmDesk x CFA Orchestrator — P1 one-command launcher.

Starts SwarmDesk (swarm_desk/app.py on port 8090) and continuous_swarm.py,
health-checks the WebSocket link, prints the office URL + state tail.

Submodule note
--------------
The `swarm_desk/` directory is a git submodule. If missing, run:
    git submodule update --init

Path note for continuous_swarm.py
---------------------------------
continuous_swarm.py has a hardcoded `sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')`.
Either:
  • Ensure the repo is checked out at that exact path, OR
  • Export CFA_REPO_ROOT=/path/to/conserved_field_agent before running this orchestrator.
    The orchestrator will inject CFA_REPO_ROOT into the subprocess environment.
"""
import sys
import os
import subprocess
import time
import signal
import json
import argparse
import urllib.request
import urllib.error
from pathlib import Path

# Optional websockets import for health-check
try:
    import websockets
except ImportError:
    websockets = None


REPO_ROOT = Path(__file__).parent.resolve()
SWARM_DESK_DIR = REPO_ROOT / "swarm_desk"
SWARM_DESK_APP = SWARM_DESK_DIR / "app.py"
CONTINUOUS_SWARM = REPO_ROOT / "continuous_swarm.py"
STATE_FILE = Path("/tmp/swarm_state.json")
DEFAULT_PORT = 8090
HEALTH_TIMEOUT = 15  # seconds
WS_PROBE_TIMEOUT = 10  # seconds
STATE_FILE_POLL_TIMEOUT = 10  # seconds
STOP_GRACE = 5  # seconds before SIGKILL


class Orchestrator:
    def __init__(self, port=DEFAULT_PORT):
        self.port = port
        self.office_proc = None
        self.swarm_proc = None
        self.office_url = f"http://localhost:{port}/"
        self.ws_url = f"ws://localhost:{port}/ws"

    def _check_submodule(self):
        """Verify swarm_desk/app.py exists; if not, print instructions and exit."""
        if not SWARM_DESK_APP.exists():
            print(f"❌ SwarmDesk submodule not found at {SWARM_DESK_APP}")
            print("   Run: git submodule update --init")
            sys.exit(1)

    def _start_office(self):
        """Start SwarmDesk app.py on the configured port."""
        env = os.environ.copy()
        env["PORT"] = str(self.port)
        print(f"🚀 Starting SwarmDesk on {self.office_url} ...")
        self.office_proc = subprocess.Popen(
            [sys.executable, str(SWARM_DESK_APP)],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

    def _wait_for_office(self):
        """Wait up to HEALTH_TIMEOUT for HTTP / to respond."""
        print(f"⏳ Waiting for SwarmDesk to respond on {self.office_url} ...")
        start = time.time()
        while time.time() - start < HEALTH_TIMEOUT:
            try:
                with urllib.request.urlopen(self.office_url, timeout=2) as resp:
                    if resp.status == 200:
                        print(f"✅ SwarmDesk is up (HTTP {resp.status})")
                        return True
            except urllib.error.URLError:
                pass
            time.sleep(0.5)
        print(f"❌ SwarmDesk did not respond within {HEALTH_TIMEOUT}s")
        return False

    def _start_swarm(self):
        """Start continuous_swarm.py as a subprocess with CFA_REPO_ROOT injected."""
        env = os.environ.copy()
        # Inject CFA_REPO_ROOT so continuous_swarm can find the repo if not at hardcoded path
        if "CFA_REPO_ROOT" not in env:
            env["CFA_REPO_ROOT"] = str(REPO_ROOT)
        print(f"🚀 Starting continuous_swarm.py (CFA_REPO_ROOT={env['CFA_REPO_ROOT']}) ...")
        self.swarm_proc = subprocess.Popen(
            [sys.executable, str(CONTINUOUS_SWARM)],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

    def _health_check_link(self):
        """
        Health-check the SwarmDesk ↔ continuous_swarm link.
        If websockets is available, open ws://localhost:8090/ws once and send a probe state_update.
        Else fall back to watching /tmp/swarm_state.json mtime updating within STATE_FILE_POLL_TIMEOUT.
        """
        if websockets is not None:
            return self._health_check_ws()
        else:
            return self._health_check_state_file()

    def _health_check_ws(self):
        """Probe the WebSocket with a single state_update message."""
        import asyncio

        async def probe():
            try:
                async with websockets.connect(self.ws_url, open_timeout=WS_PROBE_TIMEOUT) as ws:
                    probe_msg = json.dumps({
                        "type": "state_update",
                        "cycle": 0,
                        "best_pac": None,
                        "status": "probe",
                        "bots": {}
                    })
                    await ws.send(probe_msg)
                    # Wait briefly for any response (not required)
                    try:
                        await asyncio.wait_for(ws.recv(), timeout=1.0)
                    except asyncio.TimeoutError:
                        pass
                print(f"✅ WebSocket probe sent to {self.ws_url}")
                return True
            except Exception as e:
                print(f"❌ WebSocket probe failed: {e}")
                return False

        try:
            return asyncio.run(probe())
        except Exception as e:
            print(f"❌ WebSocket probe error: {e}")
            return False

    def _health_check_state_file(self):
        """Fallback: watch /tmp/swarm_state.json mtime for updates within STATE_FILE_POLL_TIMEOUT."""
        print(f"🔍 websockets not installed — watching {STATE_FILE} for updates...")
        if not STATE_FILE.exists():
            print(f"   State file not yet created, waiting...")
        start_mtime = STATE_FILE.stat().st_mtime if STATE_FILE.exists() else 0
        start = time.time()
        while time.time() - start < STATE_FILE_POLL_TIMEOUT:
            if STATE_FILE.exists():
                mtime = STATE_FILE.stat().st_mtime
                if mtime > start_mtime:
                    print(f"✅ State file updated (mtime changed)")
                    return True
            time.sleep(0.5)
        print(f"❌ State file did not update within {STATE_FILE_POLL_TIMEOUT}s")
        return False

    def _print_status(self):
        """Print office URL + tail of /tmp/swarm_state.json."""
        print(f"\n🌐 Office URL: {self.office_url}")
        print(f"🔌 WebSocket:  {self.ws_url}")
        print(f"\n📄 State file ({STATE_FILE}):")
        if STATE_FILE.exists():
            try:
                with open(STATE_FILE) as f:
                    state = json.load(f)
                # Pretty-print a compact summary
                print(f"   cycle: {state.get('cycle')}")
                print(f"   bestPac: {state.get('bestPac')}")
                bots = state.get('bots', [])
                for b in bots:
                    print(f"   - {b.get('name')} ({b.get('role')}): {b.get('status')} — {b.get('taskText')}")
            except Exception as e:
                print(f"   (error reading state: {e})")
        else:
            print("   (not yet created)")

    def run(self):
        """Main run mode: start both, health-check, print status, then wait."""
        self._check_submodule()
        self._start_office()
        if not self._wait_for_office():
            self.stop()
            sys.exit(1)
        self._start_swarm()
        # Give continuous_swarm a moment to connect
        time.sleep(2)
        self._health_check_link()
        self._print_status()

        print("\n🎯 Orchestrator running. Press Ctrl+C to stop.")
        try:
            # Wait on either process to exit
            while True:
                if self.office_proc.poll() is not None:
                    print("⚠️ SwarmDesk process exited")
                    break
                if self.swarm_proc.poll() is not None:
                    print("⚠️ continuous_swarm process exited")
                    break
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n🛑 Interrupted")
        finally:
            self.stop()

    def status(self):
        """--status: print current /tmp/swarm_state.json state."""
        self._print_status()

    def stop(self):
        """--stop: SIGTERM both subprocesses, SIGKILL after STOP_GRACE seconds."""
        for name, proc in [("SwarmDesk", self.office_proc), ("continuous_swarm", self.swarm_proc)]:
            if proc and proc.poll() is None:
                print(f"🛑 Stopping {name} (PID {proc.pid})...")
                proc.terminate()
        # Wait for graceful termination
        start = time.time()
        while time.time() - start < STOP_GRACE:
            all_dead = True
            for _, proc in [("SwarmDesk", self.office_proc), ("continuous_swarm", self.swarm_proc)]:
                if proc and proc.poll() is None:
                    all_dead = False
                    break
            if all_dead:
                print("✅ All processes stopped gracefully")
                return
            time.sleep(0.2)
        # Force kill
        for name, proc in [("SwarmDesk", self.office_proc), ("continuous_swarm", self.swarm_proc)]:
            if proc and proc.poll() is None:
                print(f"⚡ Force killing {name} (PID {proc.pid})")
                proc.kill()
        print("✅ All processes stopped")


def main():
    parser = argparse.ArgumentParser(
        description="SwarmDesk x CFA Orchestrator — P1 one-command launcher",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 swarm_orchestrator.py           # Run (default)
  python3 swarm_orchestrator.py --status  # Print current state
  python3 swarm_orchestrator.py --stop    # Stop running processes
  python3 swarm_orchestrator.py --port 8091  # Custom port
        """
    )
    parser.add_argument("--status", action="store_true", help="Print current state and exit")
    parser.add_argument("--stop", action="store_true", help="Stop running processes and exit")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Port for SwarmDesk (default: {DEFAULT_PORT})")
    args = parser.parse_args()

    orch = Orchestrator(port=args.port)

    if args.status:
        orch.status()
    elif args.stop:
        orch.stop()
    else:
        orch.run()


if __name__ == "__main__":
    main()