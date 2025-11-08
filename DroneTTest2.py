# smart_drone_lidar2.py
import pygame
import numpy as np
import random
import time
import math

pygame.init()

# ---------- Window / grid ----------
WIDTH, HEIGHT = 600, 600
ROWS, COLS = 10, 10
CELL_SIZE = WIDTH // ROWS
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Smart Drone - LIDAR-2 + Reward Shaping (Q-Learning)")
font = pygame.font.SysFont("Arial", 18, bold=True)

# ---------- Colors ----------
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (0, 200, 0)
RED = (200, 0, 0)
BLUE = (30, 144, 255)
GREY = (200, 200, 200)
YELLOW = (255, 215, 0)
ORANGE = (255, 140, 0)

# ---------- Environment ----------
start = (0, 0)
goal = (ROWS - 1, COLS - 1)

# initial obstacle positions (not on start/goal)
initial_obstacle_positions = [(3, 3), (3, 4), (4, 4), (5, 2), (6, 6), (1, 5), (7, 3)]

def random_dir():
    # include standstill to make obstacles sometimes pause
    return random.choice([(0, 1), (0, -1), (1, 0), (-1, 0), (0, 0)])

# obstacle objects: dict with pos and vel
obstacles = []
for p in initial_obstacle_positions:
    if p == start or p == goal:
        continue
    obstacles.append({"pos": p, "vel": random_dir()})

# ---------- Actions & Q-table ----------
actions = ['up', 'down', 'left', 'right']
n_actions = len(actions)

# LIDAR-2 sensors: up1, up2, down1, down2, left1, left2, right1, right2 -> 8 bits -> 256 combos
sensor_states = 256
Q = np.zeros((ROWS, COLS, sensor_states, n_actions), dtype=np.float32)

# ---------- Hyperparameters ----------
alpha = 0.7
gamma = 0.95
epsilon = 0.25
episodes = 1200
max_steps_per_episode = 300

# ---------- Helpers ----------
def in_bounds(x, y):
    return 0 <= x < ROWS and 0 <= y < COLS

def get_next_state(state, action):
    x, y = state
    if action == 'up':
        nx, ny = x - 1, y
    elif action == 'down':
        nx, ny = x + 1, y
    elif action == 'left':
        nx, ny = x, y - 1
    elif action == 'right':
        nx, ny = x, y + 1
    else:
        nx, ny = x, y
    if in_bounds(nx, ny):
        return (nx, ny)
    return state

def obstacle_positions(obs_list):
    return set(o['pos'] for o in obs_list)

def get_lidar_sensors(state, obs_list):
    """
    Return 8 booleans: up1, up2, down1, down2, left1, left2, right1, right2
    True if obstacle present at that relative cell.
    """
    x, y = state
    obs = obstacle_positions(obs_list)
    up1 = (x - 1, y) in obs if x - 1 >= 0 else False
    up2 = (x - 2, y) in obs if x - 2 >= 0 else False
    down1 = (x + 1, y) in obs if x + 1 < ROWS else False
    down2 = (x + 2, y) in obs if x + 2 < ROWS else False
    left1 = (x, y - 1) in obs if y - 1 >= 0 else False
    left2 = (x, y - 2) in obs if y - 2 >= 0 else False
    right1 = (x, y + 1) in obs if y + 1 < COLS else False
    right2 = (x, y + 2) in obs if y + 2 < COLS else False
    return (up1, up2, down1, down2, left1, left2, right1, right2)

def sensors_to_index(sensors):
    """Pack 8 booleans into 0..255. Order: up1,up2,down1,down2,left1,left2,right1,right2"""
    bits = 0
    for b in sensors:
        bits = (bits << 1) | int(bool(b))
    return bits

def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def get_reward(prev_state, next_state, obs_list):
    """
    Reward components:
      - collision: heavy negative
      - goal: large positive
      - step penalty: small negative
      - shaping: moving closer to goal -> small positive, moving away -> small negative
    """
    if next_state in obstacle_positions(obs_list):
        return -120.0
    if next_state == goal:
        return 200.0

    base = -1.0  # step penalty
    # shaping by manhattan distance
    prev_d = manhattan(prev_state, goal)
    next_d = manhattan(next_state, goal)
    # positive if we decreased distance
    if next_d < prev_d:
        shaping = 0.6
    elif next_d == prev_d:
        shaping = -0.05  # slight penalty to discourage staying same row/col when not useful
    else:
        shaping = -0.6
    return base + shaping

def move_obstacles(obs_list, change_dir_prob=0.18):
    """Move obstacles; reflect at borders; avoid stepping on start/goal."""
    occupied = set(o['pos'] for o in obs_list)
    new_positions = set()
    for o in obs_list:
        x, y = o['pos']
        dx, dy = o['vel']
        if random.random() < change_dir_prob:
            dx, dy = random_dir()
        nx, ny = x + dx, y + dy

        # reflect at boundaries
        if not in_bounds(nx, ny):
            dx, dy = -dx, -dy
            nx, ny = x + dx, y + dy
            if not in_bounds(nx, ny):
                nx, ny = x, y
                dx, dy = 0, 0

        # avoid moving into start/goal
        if (nx, ny) == start or (nx, ny) == goal:
            nx, ny = x, y
            dx, dy = 0, 0

        # prevent obstacle stacking on a position already reserved this tick;
        # if taken, keep it in place (simple resolution)
        if (nx, ny) in new_positions:
            nx, ny = x, y
            dx, dy = 0, 0

        new_positions.add((nx, ny))
        o['pos'] = (nx, ny)
        o['vel'] = (dx, dy)

# ---------- Training ----------
print("Training (LIDAR-2 + shaping). Episodes:", episodes)
for ep in range(episodes):
    # reset obstacles to initial positions and random velocities
    for i, p in enumerate(initial_obstacle_positions):
        if i < len(obstacles):
            obstacles[i]['pos'] = p
            obstacles[i]['vel'] = random_dir()

    state = start
    step = 0
    done = False

    while not done and step < max_steps_per_episode:
        # obstacles move first (agent senses after obstacles move)
        move_obstacles(obstacles, change_dir_prob=0.16)

        # if obstacle moved into agent -> terminal
        if state in obstacle_positions(obstacles):
            break

        sensors = get_lidar_sensors(state, obstacles)
        s_idx = sensors_to_index(sensors)

        # epsilon-greedy: break ties randomly among best actions
        if random.random() < epsilon:
            a_idx = random.randint(0, n_actions - 1)
        else:
            # pick random argmax among ties
            qvals = Q[state[0], state[1], s_idx]
            max_q = np.max(qvals)
            candidates = [i for i, v in enumerate(qvals) if abs(v - max_q) < 1e-6]
            a_idx = random.choice(candidates)

        action = actions[a_idx]
        next_state = get_next_state(state, action)

        reward = get_reward(state, next_state, obstacles)

        # next sensors (after moving)
        next_sensors = get_lidar_sensors(next_state, obstacles)
        next_s_idx = sensors_to_index(next_sensors)

        # Q-update
        Q[state[0], state[1], s_idx, a_idx] += alpha * (
            reward + gamma * np.max(Q[next_state[0], next_state[1], next_s_idx]) - Q[state[0], state[1], s_idx, a_idx]
        )

        state = next_state
        if state == goal or state in obstacle_positions(obstacles):
            done = True

        step += 1

    # epsilon decay slowly
    if ep % 80 == 0 and ep > 0:
        epsilon = max(0.03, epsilon * 0.92)

    # optional progress print
    if ep % 150 == 0:
        print(f"Episode {ep}/{episodes}  epsilon={epsilon:.3f}")

print("Training finished.")

# ---------- Simulation / Visual ----------
running = True
state = start
episode_num = 1
total_reward = 0.0
sim_speed = 0.1

# reset obstacles for simulation
for i, p in enumerate(initial_obstacle_positions):
    if i < len(obstacles):
        obstacles[i]['pos'] = p
        obstacles[i]['vel'] = random_dir()

while running:
    screen.fill(WHITE)
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_r:
                # reset
                state = start
                total_reward = 0.0
                episode_num = 1
                for i, p in enumerate(initial_obstacle_positions):
                    if i < len(obstacles):
                        obstacles[i]['pos'] = p
                        obstacles[i]['vel'] = random_dir()
            elif event.key == pygame.K_SPACE:
                sim_speed = 0.04 if sim_speed > 0.07 else 0.14

    # obstacles move
    move_obstacles(obstacles, change_dir_prob=0.16)

    # if obstacle moved into drone -> collision reset
    if state in obstacle_positions(obstacles):
        total_reward += -120.0
        time.sleep(0.22)
        state = start
        episode_num += 1
        total_reward = 0.0
        # reset obstacles
        for i, p in enumerate(initial_obstacle_positions):
            if i < len(obstacles):
                obstacles[i]['pos'] = p
                obstacles[i]['vel'] = random_dir()
        continue

    # choose best action given current sensors
    sensors = get_lidar_sensors(state, obstacles)
    s_idx = sensors_to_index(sensors)
    qvals = Q[state[0], state[1], s_idx]
    max_q = np.max(qvals)
    candidates = [i for i, v in enumerate(qvals) if abs(v - max_q) < 1e-6]
    a_idx = random.choice(candidates)
    next_state = get_next_state(state, actions[a_idx])
    reward = get_reward(state, next_state, obstacles)
    total_reward += reward
    state = next_state

    # draw grid
    for i in range(ROWS):
        for j in range(COLS):
            pygame.draw.rect(screen, GREY, (j * CELL_SIZE, i * CELL_SIZE, CELL_SIZE, CELL_SIZE), 1)

    # draw obstacles
    for o in obstacles:
        ox, oy = o['pos']
        pygame.draw.rect(screen, RED, (oy * CELL_SIZE, ox * CELL_SIZE, CELL_SIZE, CELL_SIZE))
        inner = pygame.Rect(oy * CELL_SIZE + CELL_SIZE // 6, ox * CELL_SIZE + CELL_SIZE // 6, CELL_SIZE * 2 // 3, CELL_SIZE * 2 // 3)
        pygame.draw.rect(screen, (180, 40, 40), inner, 2)

    # draw start & goal
    pygame.draw.rect(screen, YELLOW, (start[1] * CELL_SIZE, start[0] * CELL_SIZE, CELL_SIZE, CELL_SIZE))
    pygame.draw.rect(screen, GREEN, (goal[1] * CELL_SIZE, goal[0] * CELL_SIZE, CELL_SIZE, CELL_SIZE))

    # draw drone
    drone_x = state[1] * CELL_SIZE + CELL_SIZE // 2
    drone_y = state[0] * CELL_SIZE + CELL_SIZE // 2
    pygame.draw.circle(screen, BLUE, (drone_x, drone_y), CELL_SIZE // 3)

    # draw sensor debug (binary)
    s_bits = "".join(['1' if b else '0' for b in sensors])
    screen.blit(font.render(f"Episode: {episode_num}", True, BLACK), (10, 6))
    screen.blit(font.render(f"Reward(ep): {total_reward:.1f}", True, BLACK), (10, 28))
    screen.blit(font.render(f"Sensors (u1 u2 d1 d2 l1 l2 r1 r2): {s_bits}", True, BLACK), (10, 50))
    screen.blit(font.render("SPACE toggle speed, R reset", True, ORANGE), (10, HEIGHT - 28))

    pygame.display.flip()
    time.sleep(sim_speed)

    # reset on goal
    if state == goal:
        time.sleep(0.25)
        state = start
        total_reward = 0.0
        episode_num += 1
        for i, p in enumerate(initial_obstacle_positions):
            if i < len(obstacles):
                obstacles[i]['pos'] = p
                obstacles[i]['vel'] = random_dir()

pygame.quit()
