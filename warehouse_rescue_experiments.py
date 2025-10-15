"""
Extended Warehouse Rescue single-file experiment script
Adds: DFS, A*/BFS comparison plots, PPO vs DQN training & chunked evaluations
Reward-shaping ablation (shaped vs unshaped envs), random/greedy baselines,
hyperparameter logging, compute time, learning curves, and policy/value heatmaps.

Run examples:
 python warehouse_rescue_experiments.py --mode run_search
 python warehouse_rescue_experiments.py --mode train --algo PPO --timesteps 50000
 python warehouse_rescue_experiments.py --mode compare_reward_ablation --algo PPO --timesteps 50000
 python warehouse_rescue_experiments.py --mode evaluate --algo PPO

Requirements:
 pip install gym==0.26.5 numpy matplotlib imageio stable-baselines3[extra]==2.0.2 torch==2.2.0

Note: training is split into `n_chunks` so we can evaluate periodically and plot learning curves.
Keep total timesteps small to respect 30 minute limit.
"""
import gymnasium as gym
from gymnasium import spaces

import argparse
import random
import time


import json
import os



from collections import deque, namedtuple
from copy import deepcopy

import numpy as np
import matplotlib.pyplot as plt
import imageio



try:
    import torch
    from stable_baselines3 import PPO, DQN
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.callbacks import BaseCallback
except Exception:
    PPO = None
    DQN = None
    DummyVecEnv = None
    torch = None


    
# ----------------------------- Reproducibility helpers -----------------------------
DEFAULT_SEED = 42

def set_global_seeds(seed=DEFAULT_SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass

# ----------------------------- Environment -----------------------------------------
class WarehouseRescueEnv(gym.Env):
    """
    Grid-world warehouse rescue environment (discrete). Default size 12x12.
    Observation: flattened vector: [robot_x, robot_y, rescued_flag, fire_mask_flat, obs_mask_flat]
    Action: 0-up,1-down,2-left,3-right,4-interact/stay
    Supports shaped_rewards flag that adds smaller shaping rewards for progress.
    """
    metadata = {"render.modes": ["human"]}

    def __init__(self, size=12, max_steps=200, p_fire_spread=0.12, n_obstacles=3, seed=DEFAULT_SEED,
                 shaped_rewards=True, freeze_dynamics=False):
        super().__init__()
        self.size = size
        self.max_steps = max_steps
        self.p_fire_spread = p_fire_spread
        self.n_obstacles = n_obstacles
        self.shaped_rewards = shaped_rewards
        self.freeze_dynamics = freeze_dynamics
        self.seed = seed
        self.rng = np.random.RandomState(seed)

        # actions
        self.action_space = spaces.Discrete(5)

        obs_len = 2 + 1 + (self.size * self.size) + (self.size * self.size)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(obs_len,), dtype=np.float32)

        self._init_layout()
        self.reset()

    def _init_layout(self):
        self.start_pos = (0, 0)
        self.exit_pos = (self.size - 1, self.size - 1)
        self.trapped_pos = (self.size // 2, self.size // 3)

    def _encode_obs(self):
        flat_fire = self.fire_mask.flatten().astype(np.float32)
        flat_obs = self.obs_mask.flatten().astype(np.float32)
        arr = np.concatenate([
            np.array([self.robot_pos[0] / (self.size - 1), self.robot_pos[1] / (self.size - 1)], dtype=np.float32),
            np.array([1.0 if self.rescued else 0.0], dtype=np.float32),
            flat_fire,
            flat_obs
        ])
        return arr

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
           self.seed = seed
           self.rng = np.random.RandomState(seed)
        set_global_seeds(self.seed)

        self.robot_pos = self.start_pos
        self.rescued = False
        self.steps = 0
        self.time_remaining = self.max_steps

       # Initialize fire and obstacles
        self.fire_mask = np.zeros((self.size, self.size), dtype=np.uint8)
        for _ in range(max(1, self.size // 8)):
            x = self.rng.randint(0, self.size)
            y = self.rng.randint(0, self.size)
            self.fire_mask[x, y] = 1

        self.obs_mask = np.zeros((self.size, self.size), dtype=np.uint8)
        self.obstacles = []
        attempts = 0
        while len(self.obstacles) < self.n_obstacles and attempts < 200:
            attempts += 1
            x = self.rng.randint(0, self.size)
            y = self.rng.randint(0, self.size)
            if (x, y) not in [self.robot_pos, self.exit_pos, self.trapped_pos] and self.fire_mask[x, y] == 0:
                self.obstacles.append((x, y))
                self.obs_mask[x, y] = 1

    # Optionally freeze dynamics for search experiments
        if self.freeze_dynamics:
            self._frozen_fire = self.fire_mask.copy()
            self._frozen_obs = self.obs_mask.copy()

        obs = self._encode_obs()
        info = {}  # Gymnasium requires an info dict
        return obs, info


    def step(self, action):
        """
        Returns Gymnasium-style: obs, reward, terminated, truncated, info
        """
        terminated = False
        truncated = False
        reward = 0.0
        info = {}

        dxdy = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
        if action in dxdy:
            dx, dy = dxdy[action]
            nx = np.clip(self.robot_pos[0] + dx, 0, self.size - 1)
            ny = np.clip(self.robot_pos[1] + dy, 0, self.size - 1)
            if self.obs_mask[nx, ny] == 0:
                self.robot_pos = (nx, ny)
        elif action == 4:
            if (self.robot_pos == self.trapped_pos) or (self.robot_pos == tuple(self.trapped_pos)):
                if not self.rescued:
                    self.rescued = True
                    reward += 5.0

        reward -= 1.0  # step penalty

        if not self.freeze_dynamics:
            self._move_obstacles()
            self._spread_fire()

        x, y = self.robot_pos
        if self.fire_mask[x, y] == 1:
            reward -= 50.0
            terminated = True
            info["reason"] = "burned"

        if self.rescued and (self.robot_pos == self.exit_pos):
            bonus = 100.0
            efficiency = 10.0 * (self.time_remaining / float(self.max_steps))
            reward += bonus + efficiency
            terminated = True
            info["reason"] = "success"

        # shaped reward
        if self.shaped_rewards and not (terminated or truncated):
            target = self.exit_pos if self.rescued else self.trapped_pos
            prev_dist = getattr(self, "_prev_dist", None)
            cur_dist = abs(self.robot_pos[0]-target[0]) + abs(self.robot_pos[1]-target[1])
            if prev_dist is not None:
                if cur_dist < prev_dist:
                    reward += 0.2
                elif cur_dist > prev_dist:
                    reward -= 0.1
            self._prev_dist = cur_dist

        self.steps += 1
        self.time_remaining -= 1
        if self.time_remaining <= 0:
            truncated = True
            info["reason"] = "timeout"

        obs = self._encode_obs()
        return obs, float(reward), terminated, truncated, info

    def _move_obstacles(self):
        new_obs = []
        self.obs_mask.fill(0)
        for (x, y) in self.obstacles:
            if self.rng.rand() < 0.4:
                nx, ny = x, y
            else:
                dirs = [(-1,0),(1,0),(0,-1),(0,1),(0,0)]
                dx,dy = dirs[self.rng.randint(0, len(dirs))]
                nx = np.clip(x + dx, 0, self.size-1)
                ny = np.clip(y + dy, 0, self.size-1)
            if (nx, ny) in [self.robot_pos, self.exit_pos, self.trapped_pos]:
                nx, ny = x, y
            new_obs.append((nx, ny))
            self.obs_mask[nx, ny] = 1
        self.obstacles = new_obs

    def _spread_fire(self):
        new_fire = self.fire_mask.copy()
        for x in range(self.size):
            for y in range(self.size):
                if self.fire_mask[x, y] == 1:
                    for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                        nx, ny = x+dx, y+dy
                        if 0 <= nx < self.size and 0 <= ny < self.size:
                            if self.fire_mask[nx, ny] == 0:
                                if self.rng.rand() < self.p_fire_spread:
                                    new_fire[nx, ny] = 1
        self.fire_mask = new_fire

    # ----------------------------- Render & GIF improvements --------------------------
def render_grid(env):
    """
    Returns RGB array of the current grid
    """
    size = env.size
    grid = np.ones((size, size, 3), dtype=np.uint8) * 255
    grid[env.fire_mask == 1] = np.array([255, 120, 120], dtype=np.uint8)
    grid[env.obs_mask == 1] = np.array([160, 160, 160], dtype=np.uint8)
    tx, ty = env.trapped_pos
    if not env.rescued:
        grid[tx, ty] = np.array([120, 120, 255], dtype=np.uint8)
    ex, ey = env.exit_pos
    grid[ex, ey] = np.array([120, 255, 120], dtype=np.uint8)
    rx, ry = env.robot_pos
    grid[rx, ry] = np.array([0, 0, 0], dtype=np.uint8)
    return grid


# ----------------------------- Search algorithms -----------------------------------
Node = namedtuple('Node', ['pos', 'parent', 'g', 'h'])

def manhattan(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])

def reconstruct_path(node):
    path = []
    while node is not None:
        path.append(node.pos)
        node = node.parent
    return list(reversed(path))


def dfs_plan(env, start, goal, forbidden_mask=None, max_nodes=200000):
    if forbidden_mask is None:
        forbidden_mask = np.zeros((env.size, env.size), dtype=np.uint8)
    visited = np.zeros_like(forbidden_mask)
    stack = [Node(pos=start, parent=None, g=0, h=0)]
    nodes = 0
    while stack and nodes < max_nodes:
        node = stack.pop()
        nodes += 1
        if node.pos == goal:
            return reconstruct_path(node), nodes
        x,y = node.pos
        if visited[x,y]:
            continue
        visited[x,y] = 1
        for dx,dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            nx,ny = x+dx,y+dy
            if 0 <= nx < env.size and 0 <= ny < env.size and forbidden_mask[nx,ny] == 0 and not visited[nx,ny]:
                stack.append(Node(pos=(nx,ny), parent=node, g=node.g+1, h=0))
    return None, nodes


def bfs_plan(env, start, goal, forbidden_mask=None, max_nodes=200000):
    if forbidden_mask is None:
        forbidden_mask = np.zeros((env.size, env.size), dtype=np.uint8)
    visited = np.zeros_like(forbidden_mask)
    q = deque()
    q.append(Node(pos=start, parent=None, g=0, h=0))
    visited[start] = 1
    nodes_expanded = 0
    while q and nodes_expanded < max_nodes:
        node = q.popleft()
        nodes_expanded += 1
        if node.pos == goal:
            return reconstruct_path(node), nodes_expanded
        x,y = node.pos
        for dx,dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            nx,ny = x+dx,y+dy
            if 0 <= nx < env.size and 0 <= ny < env.size:
                if visited[nx,ny] == 0 and forbidden_mask[nx,ny] == 0:
                    visited[nx,ny] = 1
                    q.append(Node(pos=(nx,ny), parent=node, g=node.g+1, h=0))
    return None, nodes_expanded


def astar_plan(env, start, goal, forbidden_mask=None, heuristic='manhattan', max_nodes=200000, risk_alpha=0.0):
    if forbidden_mask is None:
        forbidden_mask = np.zeros((env.size, env.size), dtype=np.uint8)
    open_set = []
    import heapq
    h0 = manhattan(start, goal)
    start_node = Node(pos=start, parent=None, g=0, h=h0)
    heapq.heappush(open_set, (start_node.g + start_node.h, start_node))
    closed = set()
    nodes_expanded = 0
    while open_set and nodes_expanded < max_nodes:
        _, node = heapq.heappop(open_set)
        nodes_expanded += 1
        if node.pos == goal:
            return reconstruct_path(node), nodes_expanded
        closed.add(node.pos)
        x,y = node.pos
        for dx,dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            nx,ny = x+dx,y+dy
            if 0 <= nx < env.size and 0 <= ny < env.size and forbidden_mask[nx,ny] == 0:
                if (nx,ny) in closed: continue
                g = node.g + 1
                if heuristic == 'manhattan':
                    h = manhattan((nx,ny), goal)
                elif heuristic == 'risk':
                    nearby_fire = np.sum(env.fire_mask[max(0,nx-1):min(env.size,nx+2), max(0,ny-1):min(env.size,ny+2)])
                    h = manhattan((nx,ny), goal) + risk_alpha * nearby_fire
                else:
                    h = manhattan((nx,ny), goal)
                child = Node(pos=(nx,ny), parent=node, g=g, h=h)
                heapq.heappush(open_set, (child.g + child.h, child))
    return None, nodes_expanded

# ----------------------------- Policies (greedy/random) ----------------------------

def greedy_policy_from_path(env, path):
    actions = []
    for i in range(len(path)-1):
        (x,y) = path[i]
        (nx,ny) = path[i+1]
        if nx == x-1:
            actions.append(0)
        elif nx == x+1:
            actions.append(1)
        elif ny == y-1:
            actions.append(2)
        elif ny == y+1:
            actions.append(3)
    return actions


def run_greedy(env, path, render=False):
    obs = env.reset()
    frames = []
    actions = greedy_policy_from_path(env, path)
    done = False
    total_reward = 0
    step = 0
    prev_pos = env.robot_pos
    for a in actions:
        obs, r, terminated, truncated, info = env.step(a)
        total_reward += r
        step += 1
        done = terminated or truncated

        if render:
            cur_pos = env.robot_pos
            # Interpolate between prev and current position for smoother robot movement
            num_inter_frames = 3
            for i in range(1, num_inter_frames + 1):
                interp_env = deepcopy(env)
                interp_env.robot_pos = (
                    int(prev_pos[0] + (cur_pos[0]-prev_pos[0])*i/num_inter_frames),
                    int(prev_pos[1] + (cur_pos[1]-prev_pos[1])*i/num_inter_frames)
                )
                frames.append(render_grid(interp_env))
            prev_pos = cur_pos

        if done:
            break
    return total_reward, done, info, frames


# ----------------------------- RL Training Wrappers --------------------------------
class TimeLimitCallback(BaseCallback):
    def __init__(self, max_seconds=1800, verbose=0):
        super().__init__(verbose)
        self.start_time = None
        self.max_seconds = max_seconds

    def _on_training_start(self) -> None:
        self.start_time = time.time()

    def _on_step(self) -> bool:
        if time.time() - self.start_time > self.max_seconds:
            print("[Callback] Time limit reached, stopping training.")
            return False
        return True


def train_in_chunks(env_fn, algo='PPO', total_timesteps=100_000, seed=DEFAULT_SEED, time_limit_seconds=1800, save_path='models', n_chunks=10, eval_episodes=5):
    """
    Train model in `n_chunks` pieces, evaluate after each chunk to produce learning curve.
    Returns: model, dict with 'timesteps' and 'mean_returns'
    """
    set_global_seeds(seed)
    os.makedirs(save_path, exist_ok=True)
    env = DummyVecEnv([env_fn])
    if algo.upper() == 'PPO':
        model = PPO('MlpPolicy', env, verbose=0, seed=seed, batch_size=64, learning_rate=3e-4, gamma=0.99)
    elif algo.upper() == 'DQN':
        model = DQN('MlpPolicy', env, verbose=0, seed=seed, buffer_size=50000, learning_rate=1e-3, learning_starts=1000)
    else:
        raise ValueError('Unsupported algo')

    callback = TimeLimitCallback(max_seconds=time_limit_seconds)
    chunk_steps = max(1, total_timesteps // n_chunks)
    logs = {'timesteps': [], 'mean_returns': []}
    start_time = time.time()
    timesteps_done = 0
    for i in range(n_chunks):
        # train chunk
        model.learn(total_timesteps=chunk_steps, reset_num_timesteps=False, callback=callback)
        timesteps_done += chunk_steps
        # evaluate
        stats, _ = evaluate_model(env_fn(), model, n_episodes=eval_episodes, render=False)
        mean_ret = float(np.mean(stats['returns'])) if stats['returns'] else 0.0
        logs['timesteps'].append(timesteps_done)
        logs['mean_returns'].append(mean_ret)
        print(f"Chunk {i+1}/{n_chunks}: timesteps={timesteps_done}, mean_return={mean_ret:.2f}")
        # time check
        if time.time() - start_time > time_limit_seconds:
            print("Reached total time limit during chunked training")
            break

    elapsed = time.time() - start_time
    model_file = os.path.join(save_path, f'{algo}_model_seed{seed}.zip')
    model.save(model_file)
    print(f"Training finished in {elapsed:.2f}s; model saved to {model_file}")
    meta = {'algo': algo, 'seed': seed, 'total_timesteps_done': timesteps_done, 'elapsed_sec': elapsed}
    with open(os.path.join(save_path, f'{algo}_train_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    return model, logs

# ----------------------------- Evaluation & Visualization --------------------------

def evaluate_model(env, model, n_episodes=50, render=False):
    stats = {'returns': [], 'lengths': [], 'reasons': {}}
    frames_example = []
    for ep in range(n_episodes):
        obs, info = env.reset()
        done = False
        total = 0
        length = 0
        frames = []
        prev_pos = env.robot_pos
        while not done and length < env.max_steps:
            action, _states = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, info = env.step(int(action))
            total += r
            length += 1
            done = terminated or truncated
            if render and ep == 0:
                cur_pos = env.robot_pos
                # interpolate robot movement
                num_inter_frames = 3
                for i in range(1, num_inter_frames + 1):
                    interp_env = deepcopy(env)
                    interp_env.robot_pos = (
                        int(prev_pos[0] + (cur_pos[0]-prev_pos[0])*i/num_inter_frames),
                        int(prev_pos[1] + (cur_pos[1]-prev_pos[1])*i/num_inter_frames)
                    )
                    frames.append(render_grid(interp_env))
                prev_pos = cur_pos
        stats['returns'].append(total)
        stats['lengths'].append(length)
        reason = info.get('reason', 'unknown')
        stats['reasons'][reason] = stats['reasons'].get(reason, 0) + 1
        if ep == 0:
            frames_example = frames
    return stats, frames_example



def plot_learning_curve(logs, title='Learning Curve', filename=None):
    steps = logs['timesteps']
    rewards = logs['mean_returns']
    plt.figure()
    plt.plot(steps, rewards, marker='o')
    plt.xlabel('Timesteps')
    plt.ylabel('Mean return (eval)')
    plt.title(title)
    plt.grid(True)
    if filename:
        plt.savefig(filename)
        print('Saved learning curve to', filename)
    else:
        plt.show()
    plt.close()


def plot_search_efficiency(results, filename=None):
    # results: dict with algo -> list of nodes_expanded across trials
    plt.figure()
    labels = list(results.keys())
    data = [results[l] for l in labels]
    plt.boxplot(data, labels=labels)
    plt.ylabel('Nodes expanded')
    plt.title('Search efficiency (nodes expanded)')
    if filename:
        plt.savefig(filename)
        print('Saved search efficiency plot to', filename)
    else:
        plt.show()
    plt.close()


def save_gif(frames, filename='demo.gif', fps=4, scale_factor=4):
    """
    Save a GIF with smoother motion and high quality.
    frames: list of numpy RGB arrays
    fps: frames per second (smaller = slower animation)
    scale_factor: upscale frames
    """
    import cv2
    import imageio
    import numpy as np

    # Upscale frames
    frames_resized = [
        cv2.resize(f, (f.shape[1]*scale_factor, f.shape[0]*scale_factor),
                   interpolation=cv2.INTER_LINEAR)
        for f in frames
    ]
    
    # Longer duration: repeat each frame to slow down
    repeated_frames = []
    for f in frames_resized:
        repeated_frames.extend([f]*2)  # duplicate frames for smoother/slower animation

    imageio.mimsave(filename, repeated_frames, fps=fps)
    print(f"Saved high-quality GIF {filename}, {len(repeated_frames)} frames, fps={fps}")

def policy_heatmap(env_template, model, filename=None, title=None):
    # For each possible robot cell, set env start to cell, run deterministic policy until end and record return.
    size = env_template.size
    heat = np.zeros((size, size), dtype=np.float32)
    for x in range(size):
        for y in range(size):
            env = deepcopy(env_template)
            env.robot_pos = (x, y)
            # reset prev dist
            env._prev_dist = None
            total = 0.0
            done = False
            steps = 0
            obs = env._encode_obs()
            while not done and steps < env.max_steps:
                action, _ = model.predict(obs, deterministic=True)
                obs, r, terminated, truncated, info = env.step(int(action))
                done = terminated or truncated
                total += r
                steps += 1
            heat[x, y] = total
    plt.figure(figsize=(6,5))
    plt.imshow(heat, origin='lower')
    plt.colorbar(label='Return from cell')
    if title:
        plt.title(title)
    if filename:
        plt.savefig(filename)
        print('Saved policy heatmap to', filename)
    else:
        plt.show()
    plt.close()

# ----------------------------- Utilities ------------------------------------------

def log_env_and_versions(save_dir='logs'):
    os.makedirs(save_dir, exist_ok=True)
    info = {
        'python_version': f'{os.sys.version_info.major}.{os.sys.version_info.minor}.{os.sys.version_info.micro}',
        'numpy': np.__version__,
        'gym': getattr(gym, '__version__', 'unknown'),
        'torch': getattr(torch, '__version__', 'not_installed') if torch is not None else 'not_installed'
    }
    with open(os.path.join(save_dir, 'env_versions.json'), 'w') as f:
        json.dump(info, f, indent=2)
    print('Saved env and library versions to', os.path.join(save_dir, 'env_versions.json'))

# ----------------------------- Experiments and CLI --------------------------------

def run_search_baselines(env, save_dir='outputs', n_trials=8):
    os.makedirs(save_dir, exist_ok=True)
    results = {'BFS': [], 'A*_manhattan': [], 'A*_risk': [], 'DFS': []}
    for t in range(n_trials):
        env.reset()
        base_env = env.env if hasattr(env, "env") else env
        forbidden = base_env.fire_mask | base_env.obs_mask

        start = env.start_pos
        trapped = env.trapped_pos
        exitp = env.exit_pos
        # BFS
        _, n_bfs = bfs_plan(env, start, trapped, forbidden_mask=forbidden)
        results['BFS'].append(n_bfs)
        # DFS
        _, n_dfs = dfs_plan(env, start, trapped, forbidden_mask=forbidden)
        results['DFS'].append(n_dfs)
        # A* manhattan
        _, n_a1 = astar_plan(env, start, trapped, forbidden_mask=forbidden, heuristic='manhattan')
        results['A*_manhattan'].append(n_a1)
        # A* risk (alpha tuned)
        _, n_a2 = astar_plan(env, start, trapped, forbidden_mask=forbidden, heuristic='risk', risk_alpha=2.0)
        results['A*_risk'].append(n_a2)
    plot_search_efficiency(results, filename=os.path.join(save_dir, 'search_efficiency.png'))
    return results


def run_full_training_pipeline(algo='PPO', shaped=True, timesteps=50000, save_dir='outputs', seed=DEFAULT_SEED):
    os.makedirs(save_dir, exist_ok=True)
    def make_env():
        return WarehouseRescueEnv(size=12, max_steps=200, p_fire_spread=0.12, n_obstacles=3, seed=seed, shaped_rewards=shaped)
    model, logs = train_in_chunks(make_env, algo=algo, total_timesteps=timesteps, seed=seed, time_limit_seconds=1800, save_path=save_dir, n_chunks=8, eval_episodes=6)
    # Save logs and hyperparams
    meta = {
        'algo': algo,
        'shaped_rewards': shaped,
        'timesteps': timesteps,
        'chunks': len(logs['timesteps']),
        'logs': logs
    }
    with open(os.path.join(save_dir, f'{algo}_meta_shaped{int(shaped)}.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    plot_learning_curve(logs, title=f'{algo} learning curve (shaped={shaped})', filename=os.path.join(save_dir, f'{algo}_learning_shaped{int(shaped)}.png'))
    return model, logs


def compare_reward_ablation(algo='PPO', timesteps=40000, save_dir='outputs'):
    os.makedirs(save_dir, exist_ok=True)
    # unshaped
    print('Training on unshaped rewards...')
    model_u, logs_u = run_full_training_pipeline(algo=algo, shaped=False, timesteps=timesteps, save_dir=save_dir, seed=DEFAULT_SEED)
    # shaped
    print('Training on shaped rewards...')
    model_s, logs_s = run_full_training_pipeline(algo=algo, shaped=True, timesteps=timesteps, save_dir=save_dir, seed=DEFAULT_SEED+1)
    # plot together
    plt.figure()
    plt.plot(logs_u['timesteps'], logs_u['mean_returns'], marker='o', label='unshaped')
    plt.plot(logs_s['timesteps'], logs_s['mean_returns'], marker='o', label='shaped')
    plt.xlabel('Timesteps')
    plt.ylabel('Mean return (eval)')
    plt.title(f'Reward shaping ablation ({algo})')
    plt.legend()
    fname = os.path.join(save_dir, f'reward_ablation_{algo}.png')
    plt.grid(True)
    plt.savefig(fname)
    plt.close()
    print('Saved reward ablation plot to', fname)
    return (model_u, logs_u), (model_s, logs_s)

# ----------------------------- Main runner ----------------------------------------

def main_cli():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, choices=['run_search','train','evaluate','make_gif','compare_reward_ablation','all'], default='run_search')
    parser.add_argument('--algo', type=str, choices=['PPO','DQN'], default='PPO')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--timesteps', type=int, default=50000)
    parser.add_argument('--save', type=str, default='outputs')
    args = parser.parse_args()

    set_global_seeds(args.seed)
    log_env_and_versions(args.save)

    # default env used for search/eval
    env = WarehouseRescueEnv(size=12, max_steps=200, p_fire_spread=0.12, n_obstacles=3, seed=args.seed)
    

    if args.mode in ['run_search','all']:
        print('Running search baselines and plotting BFS/A*/DFS comparison...')
        results = run_search_baselines(env, save_dir=args.save, n_trials=12)
        print('Search baseline results (nodes expanded samples):')
        for k,v in results.items():
            print(k, v[:5])

    if args.mode in ['train','all']:
        if PPO is None:
            print('Stable-baselines3 or torch not installed. Skipping RL training.')
        else:
            print(f'Training {args.algo} with shaped rewards...')
            model_s, logs_s = run_full_training_pipeline(algo=args.algo, shaped=True, timesteps=args.timesteps, save_dir=args.save, seed=args.seed)
            print(f'Training {args.algo} with unshaped rewards...')
            model_u, logs_u = run_full_training_pipeline(algo=args.algo, shaped=False, timesteps=args.timesteps, save_dir=args.save, seed=args.seed+1)

    if args.mode in ['compare_reward_ablation']:
        if PPO is None:
            print('Stable-baselines3 or torch not installed. Skipping RL training.')
        else:
            compare_reward_ablation(algo=args.algo, timesteps=args.timesteps, save_dir=args.save)

    if args.mode in ['evaluate','all']:
        if PPO is None:
            print('Stable-baselines3 not available for evaluation of pre-trained models. Use search baselines instead.')
        else:
            model_file = os.path.join(args.save, f'{args.algo}_model_seed{args.seed}.zip')
            if not os.path.exists(model_file):
                print('Model file not found:', model_file)
            else:
                if args.algo == 'PPO':
                    model = PPO.load(model_file)
                else:
                    model = DQN.load(model_file)
                stats, frames = evaluate_model(env, model, n_episodes=10, render=True)
                print('Eval stats (returns mean,std):', np.mean(stats['returns']), np.std(stats['returns']))
                if frames:
                    giffile = os.path.join(args.save, f'{args.algo}_demo.gif')
                    save_gif(frames, giffile)
                # policy heatmap
                policy_heatmap(env, model, filename=os.path.join(args.save, f'{args.algo}_policy_heatmap.png'), title=f'{args.algo} policy heatmap')

    if args.mode == 'make_gif':
        base_env = env.env if hasattr(env, "env") else env
        forbidden = base_env.fire_mask | base_env.obs_mask

        path1, _ = astar_plan(env, env.start_pos, env.trapped_pos, forbidden_mask=forbidden)
        path2, _ = astar_plan(env, env.trapped_pos, env.exit_pos, forbidden_mask=forbidden)
        if path1 and path2:
            full_path = path1 + path2[1:]
            rew, done, info, frames = run_greedy(env, full_path, render=True)
            giffile = os.path.join(args.save, 'demo_greedy.gif')
            save_gif(frames, giffile)

    print('Done.')

if __name__ == "__main__":
     main_cli()
g