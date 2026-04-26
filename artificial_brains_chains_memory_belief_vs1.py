# -*- coding: utf-8 -*-
"""
Created on Sat Apr 25 15:55:32 2026

This matches your original hypothesis:

chains → internal computation
memory → experience
belief → reasoning layer

Core System
Chain-based cognition (unchanged)
Shared brain (logic + maze)
Trajectory memory

🧭 New (Critical)
Belief maps (per maze)
Visit counts (exploration tracking)
Policy layer (belief + exploration + chain signal)
Maze recognition via env_id

📊 Visualization
Maze learning curve
Belief map heatmap (publication-ready)

@author: malka
"""

import numpy as np
import random
import matplotlib.pyplot as plt

# =========================
# CONFIG
# =========================
RUN_LOGIC = True
RUN_MAZE = True

HIDDEN_DIM = 4
CHAIN_LENGTH = 8
NUM_AGENTS = 20  # I can ramp as high as I want, but 10-20 seems solid for logic gates and the maze runner
MEMORY_SIZE = 500
RECALL_PROB = 0.5
NUM_MAZES = 10

LOGIC_EPISODES = 200
MAZE_EPISODES = 200

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

ACTIONS = [(1,0),(-1,0),(0,1),(0,-1)]

# =========================
# NODE
# =========================
class AgentNode:
    def __init__(self):
        self.bias = np.random.randn(HIDDEN_DIM)

    def transform(self, x):
        W = np.outer(self.bias, self.bias)
        return np.tanh(W @ x)

# =========================
# ENVIRONMENTS
# =========================
class MazeEnv:
    def __init__(self, size=10, seed=0, difficulty='medium'):
        random.seed(seed)
        self.size = size
        self.grid = np.zeros((size,size))
        self.start = (0,0)
        self.goal = (size-1,size-1)
        
        while True: # randomize the goal's location, avoid learning that the goal is always in one spot
            gx = random.randint(0, size-1)
            gy = random.randint(0, size-1)
        
            if (gx, gy) != self.start:
                self.goal = (gx, gy)
                break

        while True: # randomize the starting location as well, again avoid learning to always go in one direction
            sx = random.randint(0, size-1)
            sy = random.randint(0, size-1)
        
            if (sx, sy) != self.goal:
                self.start = (sx, sy)
                break

        density = {'easy':0.1,'medium':0.2,'hard':0.3}[difficulty] # medium and hard mazes have more obstacles

        for i in range(size):
            for j in range(size):
                if random.random() < density and (i,j)!=self.start and (i,j)!=self.goal:
                    self.grid[i,j] = 1

        while not self.is_solvable(): # ensures the maze is solvable
            self.__init__(self.size, random.randint(0,10000), difficulty)
            
    def reset(self):
        self.pos = self.start
        return (self.pos, self.goal)

    def step(self, action):
        x,y = self.pos
        dx,dy = action
        nx_,ny_ = x+dx, y+dy

        if 0 <= nx_ < self.size and 0 <= ny_ < self.size:
            if self.grid[nx_,ny_] == 0:
                self.pos = (nx_,ny_)

        if self.pos == self.goal:
            return 10, True

        return -1, False

    def is_solvable(self): # assists the maze construction, can it be solved, otherwise the agent could be doomed
        from collections import deque
    
        visited = set()
        q = deque([self.start])
    
        while q:
            x, y = q.popleft()
    
            if (x, y) == self.goal:
                return True
    
            for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]:
                nx, ny = x+dx, y+dy
    
                if (0 <= nx < self.size and 0 <= ny < self.size and
                    self.grid[nx, ny] == 0 and (nx, ny) not in visited):
    
                    visited.add((nx, ny))
                    q.append((nx, ny))
    
        return False

# =========================
# BRAIN
# =========================
class Brain:
    def __init__(self):
        self.nodes = [AgentNode() for _ in range(NUM_AGENTS)]
        self.chain_memory = {}

        # NEW
        self.beliefs = {}
        self.visit_counts = {}

    # ---------- Encoding ----------
    def encode(self, state, visited_flag=0):
        (x,y),(gx,gy)=state
        v = np.array([gx-x, gy-y, visited_flag, 1.0])
        return v/(np.linalg.norm(v)+1e-6)

    # ---------- Chains ----------
    def grow_chain(self):
        return random.sample(range(len(self.nodes)), CHAIN_LENGTH)

    def run_chain(self, chain, signal):
        for n in chain:
            signal = self.nodes[n].transform(signal)
        return signal

    # ---------- Belief Policy ----------
    def policy_action(self, signal, env, pos):
        px, py = pos
        belief = self.beliefs[env.env_id]
        visits = self.visit_counts[env.env_id]

        candidates = []

        for dx, dy in ACTIONS:
            nx, ny = px + dx, py + dy

            if 0 <= nx < env.size and 0 <= ny < env.size:
                if env.grid[nx, ny] == 0:

                    belief_term = belief[nx, ny]
                    explore_term = 1 / (1 + visits[nx, ny])
                    signal_term = signal[0]*dx + signal[1]*dy

                    score = (
                        0.5 * signal_term +
                        1.0 * belief_term +
                        0.8 * explore_term
                    )

                    candidates.append((score, (dx, dy)))

        if not candidates:
            return random.choice(ACTIONS)

        return max(candidates, key=lambda x: x[0])[1]

    # ---------- Maze ----------
    def act_maze(self, env):
        state = env.reset()
        env_id = env.env_id

        # INIT BELIEF
        if env_id not in self.beliefs:
            self.beliefs[env_id] = np.ones((env.size, env.size)) * 0.5
            self.visit_counts[env_id] = np.zeros((env.size, env.size))

        belief = self.beliefs[env_id]
        visits = self.visit_counts[env_id]

        total_reward = 0
        steps = 0
        visited = set()

        done = False

        while not done and steps < 200:
            visited_flag = 1 if state[0] in visited else 0
            signal = self.encode(state, visited_flag)

            chain = self.grow_chain()
            signal = self.run_chain(chain, signal)

            dx, dy = self.policy_action(signal, env, env.pos)

            r, done = env.step((dx,dy))

            px, py = env.pos
            gx, gy = env.goal

            # UPDATE VISITS
            visits[px, py] += 1

            # BELIEF UPDATE
            belief[px, py] *= 0.95

            dist = abs(px-gx) + abs(py-gy)
            belief[px, py] += 0.1 * (1/(dist+1))

            total_reward += r

            visited.add((px,py))
            state = (env.pos, env.goal)

            steps += 1

        return total_reward, steps, int(done)

# =========================
# ENV BANK
# =========================
def generate_env_bank():
    envs=[]
    for i in range(NUM_MAZES):
        diff = 'easy' if i<3 else 'medium' if i<7 else 'hard'
        e = MazeEnv(seed=i, difficulty=diff)
        e.env_id = i
        envs.append(e)
    return envs

# =========================
# RUN MAZE
# =========================
def run_maze():
    envs = generate_env_bank()
    brain = Brain()

    rewards=[]

    for ep in range(MAZE_EPISODES):
        env = random.choice(envs)
        r,_,_ = brain.act_maze(env)
        rewards.append(r)

    smooth = np.convolve(rewards, np.ones(20)/20, mode='valid')

    plt.figure()
    plt.plot(smooth)
    plt.title("Maze Learning Curve")
    plt.savefig("maze_learning.png")
    plt.close()

    # -------- SAVE MAZE + BELIEF PAIRS --------
    for i, env in enumerate(envs[:NUM_MAZES]):  # save the mazes
        belief = brain.beliefs[env.env_id]
        plot_maze_and_belief(env, belief, f"maze_belief_env_{i}.png")
        plot_overlay(env, belief, f"overlay_env_{i}.png")
    
#
# Plots
#
def plot_maze_and_belief(env, belief, filename):
    grid = env.grid
    start = env.start
    goal = env.goal

    fig, axs = plt.subplots(1, 2, figsize=(10, 5))

    # ---- Maze ----
    axs[0].imshow(grid, cmap='gray_r', origin='lower')
    axs[0].scatter(start[1], start[0], marker='o', label='Start')
    axs[0].scatter(goal[1], goal[0], marker='*', s=100, label='Goal')
    axs[0].set_title("Maze")
    axs[0].legend()

    # ---- Belief ----
    im = axs[1].imshow(belief, origin='lower')
    axs[1].scatter(start[1], start[0], marker='o')
    axs[1].scatter(goal[1], goal[0], marker='*', s=100)
    axs[1].set_title("Belief Map")

    fig.colorbar(im, ax=axs[1])
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    
    
def plot_overlay(env, belief, filename):
    plt.figure(figsize=(5,5))
    plt.imshow(env.grid, cmap='gray_r', origin='lower')
    plt.imshow(belief, cmap='hot', alpha=0.6, origin='lower')

    plt.scatter(env.start[1], env.start[0], marker='o')
    plt.scatter(env.goal[1], env.goal[0], marker='*', s=100)

    plt.title("Maze + Belief Overlay")
    plt.savefig(filename)
    plt.close()
    
# =========================
# MAIN
# =========================
if __name__ == "__main__":
    run_maze()