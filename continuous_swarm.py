#!/usr/bin/env python3
"""
Continuous CFA Research Swarm - runs every second, drives virtual office UI.
Fast, stable, learns over time. No diverging PAC.
"""
import sys, json, time, os, threading, subprocess, signal, asyncio, hashlib, atexit
from pathlib import Path
from datetime import datetime

try:
    import websockets
except ImportError:
    websockets = None

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

# ---- Fast, stable CFA simulation (no diverging PAC) ----
class FastCFAAgent:
    def __init__(self, n_modules=4, module_dim=224, lr=0.01):
        self.n_modules = n_modules
        self.module_dim = module_dim
        self.lr = lr
        # Learnable parameters per module
        self.weights = [np.random.randn(module_dim) * 0.1 for _ in range(n_modules)]
        self.target_weights = [np.ones(module_dim) * 0.5 for _ in range(n_modules)]  # Target: conservation
        self.step = 0
        self.episode = 0
        self.pac_history = []
        
    def run_episode(self, input_seq, goals):
        """Run one episode, return metrics. Fast vectorized."""
        self.episode += 1
        episode_pacs = []
        episode_rewards = []
        episode_sparsity = []
        successes = 0
        
        for step, (inp, goal) in enumerate(zip(input_seq, goals)):
            self.step += 1
            
            # Forward: each module processes input
            module_outputs = []
            for m in range(self.n_modules):
                # Simple linear transformation + nonlinearity
                out = np.tanh(self.weights[m] * (inp / 10.0) + 0.1)
                module_outputs.append(out)
            
            # PAC residual: how far from conservation (target = 0.5 mean)
            pac_residuals = []
            for m in range(self.n_modules):
                residual = np.mean((module_outputs[m] - 0.5) ** 2)
                pac_residuals.append(residual)
            
            total_pac = np.sum(pac_residuals)
            episode_pacs.append(total_pac)
            
            # Reward: negative PAC (want to minimize)
            reward = -total_pac
            episode_rewards.append(reward)
            
            # Sparsity: fraction of near-zero activations
            sparsity = np.mean([np.mean(np.abs(out) < 0.1) for out in module_outputs])
            episode_sparsity.append(sparsity)
            
            # Success: PAC < threshold
            if total_pac < 0.001:
                successes += 1
            
            # Learn: gradient step toward conservation
            for m in range(self.n_modules):
                grad = 2 * (module_outputs[m] - 0.5) * (1 - module_outputs[m] ** 2) * (inp / 10.0)
                self.weights[m] -= self.lr * np.mean(grad) * 0.01  # Small step
        
        avg_pac = np.mean(episode_pacs)
        self.pac_history.append(avg_pac)
        
        return {
            'avg_pac_residual': float(avg_pac),
            'total_reward': float(np.mean(episode_rewards)),
            'avg_sparsity': float(np.mean(episode_sparsity)),
            'success_rate': float(successes / len(input_seq)),
            'pac_per_module': [float(np.mean([p for p in episode_pacs])) for _ in range(self.n_modules)]
        }
    
    def get_metrics_summary(self):
        return {
            'mean_pac': float(np.mean(self.pac_history[-100:])) if self.pac_history else 0,
            'best_pac': float(np.min(self.pac_history)) if self.pac_history else 0,
            'episodes': self.episode,
            'steps': self.step
        }

# ---- Swarm Bots ----
class SwarmBot:
    def __init__(self, bot_id, name, color, role):
        self.bot_id = bot_id
        self.name = name
        self.color = color
        self.role = role
        self.status = 'idle'
        self.task_text = 'Starting up'
        self.log_lines = []
        self.x = 30.0
        self.y = 170.0
        self.target_x = 30.0
        self.target_y = 170.0
        
    def log(self, msg):
        ts = datetime.now().strftime('%H:%M:%S')
        self.log_lines.append(f'[{ts}] {msg}')
        if len(self.log_lines) > 100:
            self.log_lines = self.log_lines[-100:]
    
    def set_status(self, status, task_text=None):
        self.status = status
        if task_text:
            self.task_text = task_text
        self.log(f'{status}: {self.task_text}')
    
    def to_dict(self):
        return {
            'id': self.bot_id,
            'name': self.name,
            'color': self.color,
            'role': self.role,
            'status': self.status,
            'taskText': self.task_text,
            'x': self.x,
            'y': self.y,
            'targetX': self.target_x,
            'targetY': self.target_y,
            'logLines': self.log_lines[-20:]
        }

# Zone coordinates (matching virtual_office.html)
ZONES = {
    'coding': {'x': 30, 'y': 30},
    'research': {'x': 260, 'y': 30},
    'sync': {'x': 155, 'y': 100},
    'coffee': {'x': 30, 'y': 170},
    'alert': {'x': 260, 'y': 170}
}

STATUS_TO_ZONE = {
    'coding': 'coding', 'executing': 'coding',
    'searching': 'research', 'reading': 'research',
    'collaborating': 'sync', 'thinking': 'sync',
    'idle': 'coffee', 'needs_approval': 'alert', 'error': 'alert'
}

# ---- Continuous Swarm Controller ----
class ContinuousSwarm:
    def __init__(self):
        self.running = False
        self.cfa_agent = FastCFAAgent()
        self.bots = [
            SwarmBot('architect', 'Architect', '#ff6b9d', 'Coordinator'),
            SwarmBot('engineer', 'Engineer', '#4ecdc4', 'Runner'),
            SwarmBot('analyst', 'Analyst', '#ffe66d', 'Analyst'),
            SwarmBot('maintenance', 'Maintenance', '#95e1d3', 'Cleanup'),
        ]
        self.bot_map = {b.bot_id: b for b in self.bots}
        self.cycle = 0
        self.best_pac = float('inf')
        self.run_dir = None
        self.office_update_callback = None
        
        # --- Phase 1: Watchdog & Control ---
        self._last_best_pac = self.best_pac
        self._engineer_paused = False
        self._restart_count = 0
        
        # --- Phase 1: Persistence ---
        self.state_dir = Path('/Users/pavankottu/conserved_field_agent/.swarm_state')
        self.state_dir.mkdir(exist_ok=True)
        self.persistent_state_file = self.state_dir / 'persistent.json'
        self.experiment_log_file = self.state_dir / 'experiment.jsonl'
        self._load_persistent_state()
        atexit.register(self._save_persistent_state)
        
    def start(self):
        self.running = True
        self.cycle = 0
        self.log_all('🚀 Continuous Swarm STARTED')
        self._spawn_office_bridge()
        
        # Start WebSocket sender in background thread
        if websockets is None:
            self.log_all('⚠️ websockets not installed - office bridge via state file only')
            self._run_loop()
            return

        def run_ws():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(self._ws_sender())
        
        ws_thread = threading.Thread(target=run_ws, daemon=True)
        ws_thread.start()
        
        self._run_loop()
    
    def stop(self):
        self.running = False
        self.log_all('🛑 Continuous Swarm STOPPED')
        if hasattr(self, 'office_proc'):
            pass
    
    def _spawn_office_bridge(self):
        """Launch the virtual office HTML in a browser and inject state updates."""
        # Write a bridge script that polls our state file
        bridge_html = '''
<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>Swarm Bridge</title></head>
<body>
<script>
window.swarmState = { bots: [], cycle: 0, bestPac: 0 };
async function loadState() {
  try {
    const resp = await fetch('/tmp/swarm_state.json?t=' + Date.now());
    const data = await resp.json();
    window.swarmState = data;
    if (window.parent && window.parent.updateBotState) {
      data.bots.forEach(b => window.parent.updateBotState(b.id, {
        status: b.status, taskText: b.taskText
      }));
    }
  } catch(e) {}
  setTimeout(loadState, 1000);
}
loadState();
</script>
</body>
</html>
'''
        with open('/tmp/swarm_bridge.html', 'w') as f:
            f.write(bridge_html)
        
        # Write initial state
        self._write_state_file()
    
    def _write_state_file(self):
        state = {
            'cycle': self.cycle,
            'bestPac': self.best_pac,
            'bots': [b.to_dict() for b in self.bots],
            'timestamp': time.time()
        }
        with open('/tmp/swarm_state.json', 'w') as f:
            json.dump(state, f)
    
    def _update_bot_positions(self):
        for bot in self.bots:
            zone_key = STATUS_TO_ZONE.get(bot.status, 'coffee')
            zone = ZONES[zone_key]
            bot.target_x = zone['x'] + np.random.uniform(-10, 10)
            bot.target_y = zone['y'] + np.random.uniform(-10, 10)
            # Smooth movement
            bot.x += (bot.target_x - bot.x) * 0.3
            bot.y += (bot.target_y - bot.y) * 0.3
    
    def _run_loop(self):
        """Main continuous loop - runs every second."""
        input_seq = list(range(10))
        goals = [i % 4 for i in input_seq]
        
        while self.running:
            self.cycle += 1
            cycle_start = time.time()
            
            # ---- ARCHITECT: Decides what to do ----
            architect = self.bot_map['architect']
            architect.set_status('thinking', f'Cycle {self.cycle}: Planning batch')
            self._update_bot_positions()
            self._write_state_file()
            time.sleep(0.2)
            
            # ---- ENGINEER: Runs CFA episodes ----
            engineer = self.bot_map['engineer']
            if self._engineer_paused:
                engineer.set_status('idle', '⏸️ Paused')
                self._update_bot_positions()
                self._write_state_file()
                time.sleep(0.5)
                continue
            
            engineer.set_status('executing', f'Running 5 episodes')
            self._update_bot_positions()
            self._write_state_file()
            
            # Run 5 fast episodes
            for ep in range(5):
                result = self.cfa_agent.run_episode(input_seq, goals)
                engineer.log(f'Ep {self.cfa_agent.episode}: PAC={result["avg_pac_residual"]:.6f}')
                if self.cfa_agent.episode % 10 == 0:
                    self._write_state_file()
            
            engineer.set_status('coding', 'Logging results')
            self._update_bot_positions()
            self._write_state_file()
            time.sleep(0.2)
            
            # ---- ANALYST: Analyzes results ----
            analyst = self.bot_map['analyst']
            analyst.set_status('reading', 'Analyzing PAC trends')
            self._update_bot_positions()
            self._write_state_file()
            time.sleep(0.3)
            
            metrics = self.cfa_agent.get_metrics_summary()
            current_pac = metrics['mean_pac']
            
            if current_pac < self.best_pac:
                self.best_pac = current_pac
                analyst.log(f'🎯 NEW BEST PAC: {self.best_pac:.6f}')
                if self.best_pac <= 0.001:
                    analyst.log('🏆 BREAKTHROUGH! PAC <= 0.001 achieved!')
                    for b in self.bots:
                        b.set_status('collaborating', 'Breakthrough celebration!')
            else:
                analyst.log(f'PAC: {current_pac:.6f} (best: {self.best_pac:.6f})')
            
            # Save run data periodically
            if self.cycle % 10 == 0:
                self._save_run_data(metrics)
                self._log_experiment(self.cycle, metrics)
                self._save_persistent_state()
            
            analyst.set_status('searching', 'Checking for patterns')
            self._update_bot_positions()
            self._write_state_file()
            time.sleep(0.2)
            
            # ---- MAINTENANCE: Cleanup ----
            maintenance = self.bot_map['maintenance']
            if self.cycle % 20 == 0:
                maintenance.set_status('coding', 'Archiving old runs')
                self._cleanup_old_runs(maintenance)
                maintenance.log('Cleanup complete')
            else:
                maintenance.set_status('idle', 'Monitoring disk')
            
            self._update_bot_positions()
            self._write_state_file()
            
            # All bots coffee break
            for bot in self.bots:
                if bot.status not in ['needs_approval', 'error']:
                    bot.set_status('idle', 'Coffee break ☕')
            
            self._write_state_file()
            
            # Sleep to maintain ~2 second cycle time
            elapsed = time.time() - cycle_start
            sleep_time = max(0.5, 2.0 - elapsed)
            time.sleep(sleep_time)
            
            # --- Watchdog: Track health ---
            if self.cycle % 50 == 0:
                # Check for stuck condition
                if self.best_pac == self._last_best_pac and self.cycle > 50:
                    analyst.log(f'⚠️  No PAC improvement since cycle {self.cycle - 50} - checking reset')
                self._last_best_pac = self.best_pac
                # Periodic health log
                self.log_all(f'💓 Health: cycle={self.cycle}, best_pac={self.best_pac:.6f}, episodes={self.cfa_agent.episode}')
    
    def _save_run_data(self, metrics):
        if not self.run_dir:
            self.run_dir = f'/Users/pavankottu/conserved_field_agent/.runs/swarm_{int(time.time())}'
            os.makedirs(self.run_dir, exist_ok=True)
        
        run_file = f'{self.run_dir}/cycle_{self.cycle:06d}.json'
        with open(run_file, 'w') as f:
            json.dump({
                'cycle': self.cycle,
                'timestamp': datetime.now().isoformat(),
                'metrics': metrics,
                'best_pac': self.best_pac,
                'weights_hash': hashlib.md5(str(self.cfa_agent.weights).encode()).hexdigest()[:16]
            }, f, indent=2)
    
    def _cleanup_old_runs(self, maintenance_bot):
        runs_root = Path('/Users/pavankottu/conserved_field_agent/.runs')
        if runs_root.exists():
            for run_dir in runs_root.iterdir():
                if run_dir.is_dir() and self.run_dir is not None and run_dir.name != Path(self.run_dir).name:
                    # Archive if older than 1 hour
                    mtime = datetime.fromtimestamp(run_dir.stat().st_mtime)
                    if (datetime.now() - mtime).total_seconds() > 3600:
                        import tarfile
                        archive = f'{run_dir}.tar.gz'
                        with tarfile.open(archive, 'w:gz') as tar:
                            tar.add(run_dir, arcname=run_dir.name)
                        import shutil
                        shutil.rmtree(run_dir)
                        maintenance_bot.log(f'Archived {run_dir.name}')
    
    # --- Phase 1: Persistence Methods ---
    def _load_persistent_state(self):
        """Load persisted state (best PAC, config, run_dir) on startup."""
        if self.persistent_state_file.exists():
            try:
                with open(self.persistent_state_file) as f:
                    data = json.load(f)
                self.best_pac = data.get('best_pac', float('inf'))
                self.cycle = data.get('cycle', 0)
                # Restore agent weights if available
                if 'weights' in data:
                    weights_data = data['weights']
                    for m in range(self.cfa_agent.n_modules):
                        if m < len(weights_data):
                            self.cfa_agent.weights[m] = np.array(weights_data[m])
                # Restore run_dir if available
                if 'run_dir' in data and Path(data['run_dir']).exists():
                    self.run_dir = data['run_dir']
                print(f"✅ Loaded persistent state: cycle={self.cycle}, best_pac={self.best_pac}")
            except Exception as e:
                print(f"⚠️  Failed to load persistent state: {e}")
    
    def _save_persistent_state(self):
        """Persist best PAC, config, and agent weights."""
        try:
            data = {
                'best_pac': self.best_pac if self.best_pac != float('inf') else None,
                'cycle': self.cycle,
                'weights': [w.tolist() for w in self.cfa_agent.weights],
                'run_dir': self.run_dir,
                'timestamp': datetime.now().isoformat()
            }
            tmp = self.persistent_state_file.with_suffix('.tmp')
            with open(tmp, 'w') as f:
                json.dump(data, f, indent=2)
            tmp.replace(self.persistent_state_file)
        except Exception as e:
            print(f"⚠️  Failed to save persistent state: {e}")
    
    def _log_experiment(self, cycle: int, metrics: dict, action: str = "cycle"):
        """Append structured JSONL experiment log."""
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'cycle': cycle,
            'action': action,
            'pac': metrics.get('mean_pac'),
            'best_pac': self.best_pac if self.best_pac != float('inf') else None,
            'episodes': metrics.get('episodes'),
            'success_rate': metrics.get('success_rate'),
            'avg_sparsity': metrics.get('avg_sparsity'),
            'total_reward': metrics.get('total_reward'),
            'hyperparams': {
                'n_modules': self.cfa_agent.n_modules,
                'module_dim': self.cfa_agent.module_dim,
                'lr': self.cfa_agent.lr
            },
            'weights_hash': hashlib.md5(str(self.cfa_agent.weights).encode()).hexdigest()[:16]
        }
        try:
            with open(self.experiment_log_file, 'a') as f:
                f.write(json.dumps(log_entry) + '\n')
        except Exception as e:
            print(f"⚠️  Failed to log experiment: {e}")
    
    def log_all(self, msg):
        for bot in self.bots:
            bot.log(msg)

    async def _ws_sender(self):
        """Send swarm state to SwarmDesk WebSocket server."""
        uri = "ws://localhost:8090/ws"
        while self.running:
            try:
                async with websockets.connect(uri) as ws:
                    # Send initial state
                    state = {
                        'type': 'state_update',
                        'cycle': self.cycle,
                        'best_pac': self.best_pac if self.best_pac != float('inf') else None,
                        'status': 'running',
                        'bots': {b.bot_id: b.to_dict() for b in self.bots}
                    }
                    await ws.send(json.dumps(state))
                    
                    # Keep sending updates and listening for commands
                    while self.running:
                        state = {
                            'type': 'state_update',
                            'cycle': self.cycle,
                            'best_pac': self.best_pac if self.best_pac != float('inf') else None,
                            'status': 'running',
                            'bots': {b.bot_id: b.to_dict() for b in self.bots}
                        }
                        await ws.send(json.dumps(state))
                        
                        # Try to receive commands (non-blocking)
                        try:
                            data = await asyncio.wait_for(ws.recv(), timeout=0.1)
                            await self._handle_ws_command(json.loads(data))
                        except asyncio.TimeoutError:
                            pass
                        except Exception:
                            pass
                        
                        await asyncio.sleep(1)
            except Exception as e:
                # Connection failed, retry in 2 seconds
                time.sleep(2)
                continue

    async def _handle_ws_command(self, msg):
        """Handle commands from SwarmDesk office UI."""
        msg_type = msg.get('type')
        bot_id = msg.get('botId')
        
        if msg_type == 'approve' and bot_id in self.bot_map:
            bot = self.bot_map[bot_id]
            bot.set_status('idle', 'Approved ✓')
            bot.log(f'Command: Approve')
            if bot_id == 'engineer':
                self._engineer_paused = False
                self.log_all('▶️ Engineer resumed')
        elif msg_type == 'reset' and bot_id in self.bot_map:
            bot = self.bot_map[bot_id]
            bot.set_status('idle', 'Reset')
            bot.log(f'Command: Reset')
            if bot_id == 'engineer':
                self.cfa_agent = FastCFAAgent()
                self.best_pac = float('inf')
                self.cycle = 0
                self._last_best_pac = float('inf')
                self._engineer_paused = False
                self.log_all('🔄 CFA agent reset - weights reinitialized')
        elif msg_type == 'simulate':
            # Trigger a special event
            for bot in self.bots:
                bot.set_status('collaborating', 'Simulated event')
        elif msg_type == 'pause' and bot_id == 'engineer':
            self._engineer_paused = True
            self.log_all('⏸️  CFA episodes paused by command')
        elif msg_type == 'resume' and bot_id == 'engineer':
            self._engineer_paused = False
            self.log_all('▶️  CFA episodes resumed by command')
        elif msg_type == 'hyperparams' and bot_id == 'architect':
            params = msg.get('params', {})
            if 'lr' in params:
                self.cfa_agent.lr = float(params['lr'])
                self.log_all(f'📊 Learning rate updated to {self.cfa_agent.lr}')


if __name__ == '__main__':
    import hashlib
    
    def watchdog_restarter(swarm, max_restarts=3):
        """Watchdog that restarts the swarm on crash."""
        for attempt in range(max_restarts):
            try:
                swarm.start()
                return
            except Exception as e:
                print(f"❌ Swarm crashed (attempt {attempt+1}/{max_restarts}): {e}")
                import traceback
                traceback.print_exc()
                time.sleep(5)
        print("❌ Max restarts exceeded, exiting")
    
    swarm = ContinuousSwarm()
    try:
        watchdog_restarter(swarm)
    except KeyboardInterrupt:
        swarm.stop()
        print('\nSwarm stopped gracefully.')