# drone_with_sensors_qlearning.py
import pygame
import numpy as np
import random
import time

pygame.init()

# Window and grid
WIDTH, HEIGHT = 600, 600
ROWS, COLS = 10, 10
CELL_SIZE = WIDTH // ROWS
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Drone + Local Sensors (Q-Learning)")
font = pygame.font.SysFont("Arial", 18, bold=True)

# Colors
WHITE = (255,255,255)
BLACK = (0,0,0)
GREEN = (0,200,0)
RED = (200,0,0)
BLUE = (30,144,255)
GREY = (200,200,200)
YELLOW = (255,215,0)

# Start / Goal
start = (0,0)
goal = (ROWS-1, COLS-1)

# Obstacles (initial positions) - don't include start/goal
initial_obstacle_positions = [(3,3),(3,4),(4,4),(5,2),(6,6),(1,5),(7,3)]

def random_direction():
    return random.choice([(0,1),(0,-1),(1,0),(-1,0),(0,0)])  # include standstill

# Build obstacles list of dicts
obstacles = []
for p in initial_obstacle_positions:
    if p == start or p == goal:
        continue
    obstacles.append({"pos": p, "vel": random_direction()})

# Actions & Q-table
actions = ['up','down','left','right']
n_actions = len(actions)
# Q shape: rows x cols x 16(sensor patterns) x actions
Q = np.zeros((ROWS, COLS, 16, n_actions))

# Hyperparameters
alpha = 0.7
gamma = 0.9
epsilon = 0.2
episodes = 800
max_steps_per_episode = 250

# Helpers
def in_bounds(x,y):
    return 0 <= x < ROWS and 0 <= y < COLS

def get_next_state(state, action):
    x, y = state
    if action == 'up':
        nx, ny = x-1, y
    elif action == 'down':
        nx, ny = x+1, y
    elif action == 'left':
        nx, ny = x, y-1
    elif action == 'right':
        nx, ny = x, y+1
    else:
        nx, ny = x, y
    if in_bounds(nx, ny):
        return (nx, ny)
    return (x, y)

def obstacle_positions(obs_list):
    return set(o['pos'] for o in obs_list)

def get_sensors(state, obs_list):
    """Return 4 booleans (up, down, left, right) whether there is an obstacle in adjacent cell."""
    x, y = state
    obs_pos = obstacle_positions(obs_list)
    up = (x-1, y) in obs_pos if x-1 >= 0 else False
    down = (x+1, y) in obs_pos if x+1 < ROWS else False
    left = (x, y-1) in obs_pos if y-1 >= 0 else False
    right = (x, y+1) in obs_pos if y+1 < COLS else False
    return (up, down, left, right)

def sensors_to_index(sensors):
    """Convert 4 booleans to index 0..15 (up bit is highest bit)."""
    up, down, left, right = sensors
    return (int(up) << 3) | (int(down) << 2) | (int(left) << 1) | int(right)

def get_reward(state, obs_list):
    if state in obstacle_positions(obs_list):
        return -80
    if state == goal:
        return 100
    return -1

def move_obstacles(obs_list, change_dir_prob=0.18):
    """Move obstacles and avoid start/goal; bounce at borders; avoid stacking on start/goal."""
    occupied = set(initial_obstacle_positions)  # initial set for guidance (not strict)
    for o in obs_list:
        x, y = o['pos']
        dx, dy = o['vel']
        # occasionally change direction
        if random.random() < change_dir_prob:
            dx, dy = random_direction()
        nx, ny = x + dx, y + dy
        # reflect at boundaries
        if not in_bounds(nx, ny):
            dx, dy = -dx, -dy
            nx, ny = x + dx, y + dy
            if not in_bounds(nx, ny):
                nx, ny = x, y
                dx, dy = 0, 0
        # avoid moving into start or goal
        if (nx, ny) == start or (nx, ny) == goal:
            nx, ny = x, y
            dx, dy = 0, 0
        o['pos'] = (nx, ny)
        o['vel'] = (dx, dy)

# Training loop (with moving obstacles and sensors)
print("Training (may take a while)...")
for ep in range(episodes):
    # reset obstacles per episode to initial positions + random vel
    for i, p in enumerate(initial_obstacle_positions):
        if i < len(obstacles):
            obstacles[i]['pos'] = p
            obstacles[i]['vel'] = random_direction()

    state = start
    step = 0
    done = False

    while not done and step < max_steps_per_episode:
        # move obstacles (so they can move into agent, sensors will reflect reality)
        move_obstacles(obstacles, change_dir_prob=0.16)

        # terminal if obstacle moved into the drone
        if state in obstacle_positions(obstacles):
            # large penalty (no Q-update for previous action here)
            break

        sensors = get_sensors(state, obstacles)
        s_idx = sensors_to_index(sensors)

        # choose action (epsilon-greedy)
        if random.random() < epsilon:
            a_idx = random.randint(0, n_actions - 1)
        else:
            a_idx = np.argmax(Q[state[0], state[1], s_idx])

        action = actions[a_idx]
        next_state = get_next_state(state, action)

        # compute next sensors after taking action (agent moves first; obstacles already moved)
        reward = get_reward(next_state, obstacles)

        # Q update (use current sensor-state index)
        next_sensors = get_sensors(next_state, obstacles)
        next_s_idx = sensors_to_index(next_sensors)
        Q[state[0], state[1], s_idx, a_idx] += alpha * (
            reward + gamma * np.max(Q[next_state[0], next_state[1], next_s_idx]) - Q[state[0], state[1], s_idx, a_idx]
        )

        state = next_state
        if state == goal or state in obstacle_positions(obstacles):
            done = True

        step += 1

    # slight epsilon decay to reduce exploration slowly
    if ep % 60 == 0 and ep > 0:
        epsilon = max(0.03, epsilon * 0.95)

print("Training complete.")

# Simulation / Visual loop
running = True
state = start
episode_num = 1
total_reward = 0
sim_speed = 0.12

# Reset obstacles for simulation
for i, p in enumerate(initial_obstacle_positions):
    if i < len(obstacles):
        obstacles[i]['pos'] = p
        obstacles[i]['vel'] = random_direction()

while running:
    screen.fill(WHITE)
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        # controls
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_r:
                # reset episode
                state = start
                total_reward = 0
                episode_num = 1
                for i, p in enumerate(initial_obstacle_positions):
                    if i < len(obstacles):
                        obstacles[i]['pos'] = p
                        obstacles[i]['vel'] = random_direction()
            elif event.key == pygame.K_SPACE:
                sim_speed = 0.04 if sim_speed > 0.07 else 0.18

    # Move obstacles (they can move into agent)
    move_obstacles(obstacles, change_dir_prob=0.16)

    # If obstacle moved into the agent -> collision
    if state in obstacle_positions(obstacles):
        total_reward += -80
        # show collision briefly then reset
        time.sleep(0.25)
        episode_num += 1
        total_reward = 0
        state = start
        for i, p in enumerate(initial_obstacle_positions):
            if i < len(obstacles):
                obstacles[i]['pos'] = p
                obstacles[i]['vel'] = random_direction()
        continue

    # compute sensors at current state and pick best action
    sensors = get_sensors(state, obstacles)
    s_idx = sensors_to_index(sensors)
    a_idx = int(np.argmax(Q[state[0], state[1], s_idx]))
    next_state = get_next_state(state, actions[a_idx])
    reward = get_reward(next_state, obstacles)
    total_reward += reward
    state = next_state

    # draw grid
    for i in range(ROWS):
        for j in range(COLS):
            pygame.draw.rect(screen, GREY, (j*CELL_SIZE, i*CELL_SIZE, CELL_SIZE, CELL_SIZE), 1)

    # draw obstacles
    for o in obstacles:
        ox, oy = o['pos']
        pygame.draw.rect(screen, RED, (oy*CELL_SIZE, ox*CELL_SIZE, CELL_SIZE, CELL_SIZE))
        # small inner highlight
        inner = pygame.Rect(oy*CELL_SIZE + CELL_SIZE//6, ox*CELL_SIZE + CELL_SIZE//6, CELL_SIZE*2//3, CELL_SIZE*2//3)
        pygame.draw.rect(screen, (180,40,40), inner, 2)

    # draw start & goal
    pygame.draw.rect(screen, YELLOW, (start[1]*CELL_SIZE, start[0]*CELL_SIZE, CELL_SIZE, CELL_SIZE))
    pygame.draw.rect(screen, GREEN, (goal[1]*CELL_SIZE, goal[0]*CELL_SIZE, CELL_SIZE, CELL_SIZE))

    # draw drone
    drone_x = state[1]*CELL_SIZE + CELL_SIZE//2
    drone_y = state[0]*CELL_SIZE + CELL_SIZE//2
    pygame.draw.circle(screen, BLUE, (drone_x, drone_y), CELL_SIZE//3)

    # draw sensor indicators near the drone (for debugging: show which sensors are active)
    up, down, left, right = sensors
    info_x = 10
    screen.blit(font.render(f"Episode: {episode_num}", True, BLACK), (info_x, 6))
    screen.blit(font.render(f"Reward(ep): {total_reward}", True, BLACK), (info_x, 28))
    screen.blit(font.render("Sensors (U D L R): " + "".join(['1' if s else '0' for s in sensors]), True, BLACK), (info_x, 50))
    screen.blit(font.render("Press R to reset, SPACE to toggle speed", True, BLACK), (info_x, HEIGHT-28))

    pygame.display.flip()
    time.sleep(sim_speed)

    # reset episode on goal or collision
    if state == goal:
        time.sleep(0.25)
        state = start
        total_reward = 0
        episode_num += 1
        for i, p in enumerate(initial_obstacle_positions):
            if i < len(obstacles):
                obstacles[i]['pos'] = p
                obstacles[i]['vel'] = random_direction()

pygame.quit()
