import pygame
import numpy as np
import random
import time

# Initialize pygame
pygame.init()

# Window and grid setup
WIDTH, HEIGHT = 600, 600
ROWS, COLS = 10, 10
CELL_SIZE = WIDTH // ROWS

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
BLUE = (30, 144, 255)
GREY = (200, 200, 200)

# Create window
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Drone Automation using Q-Learning")

# Font setup
font = pygame.font.SysFont("Arial", 24, bold=True)

# Environment setup
goal = (ROWS - 1, COLS - 1)
obstacles = [(3, 3), (3, 4), (4, 4), (5, 2), (6, 6), (1, 5), (7, 3)]

# Q-learning parameters
actions = ['up', 'down', 'left', 'right']
Q = np.zeros((ROWS, COLS, len(actions)))
alpha = 0.7
gamma = 0.9
epsilon = 0.1
episodes = 400

# RL functions
def get_next_state(state, action):
    x, y = state
    if action == 'up': x = max(0, x - 1)
    elif action == 'down': x = min(ROWS - 1, x + 1)
    elif action == 'left': y = max(0, y - 1)
    elif action == 'right': y = min(COLS - 1, y + 1)
    return (x, y)

def get_reward(state):
    if state in obstacles:
        return -10
    elif state == goal:
        return 20
    else:
        return -1

# Training the agent
for episode in range(episodes):
    state = (0, 0)
    done = False
    while not done:
        if random.uniform(0, 1) < epsilon:
            action_idx = random.randint(0, len(actions) - 1)
        else:
            action_idx = np.argmax(Q[state[0], state[1]])
        action = actions[action_idx]
        next_state = get_next_state(state, action)
        reward = get_reward(next_state)

        Q[state[0], state[1], action_idx] += alpha * (
            reward + gamma * np.max(Q[next_state[0], next_state[1]]) - Q[state[0], state[1], action_idx]
        )

        state = next_state
        if state == goal or state in obstacles:
            done = True

# Simulation loop
running = True
state = (0, 0)
total_reward = 0
episode_num = 1

while running:
    screen.fill(WHITE)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # Choose best learned action
    action_idx = np.argmax(Q[state[0], state[1]])
    next_state = get_next_state(state, actions[action_idx])
    reward = get_reward(next_state)
    total_reward += reward
    state = next_state

    # Draw grid
    for i in range(ROWS):
        for j in range(COLS):
            rect = pygame.Rect(j * CELL_SIZE, i * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            pygame.draw.rect(screen, GREY, rect, 1)

    # Draw obstacles
    for ox, oy in obstacles:
        pygame.draw.rect(screen, RED, (oy * CELL_SIZE, ox * CELL_SIZE, CELL_SIZE, CELL_SIZE))

    # Draw goal
    pygame.draw.rect(screen, GREEN, (goal[1] * CELL_SIZE, goal[0] * CELL_SIZE, CELL_SIZE, CELL_SIZE))

    # Draw drone (as circle)
    drone_x = state[1] * CELL_SIZE + CELL_SIZE // 2
    drone_y = state[0] * CELL_SIZE + CELL_SIZE // 2
    pygame.draw.circle(screen, BLUE, (drone_x, drone_y), CELL_SIZE // 3)

    # Display text info
    reward_text = font.render(f"Reward: {total_reward}", True, BLACK)
    ep_text = font.render(f"Episode: {episode_num}", True, BLACK)
    screen.blit(reward_text, (10, 10))
    screen.blit(ep_text, (10, 40))

    pygame.display.flip()
    time.sleep(0.25)

    # Reset when done
    if state == goal or state in obstacles:
        episode_num += 1
        total_reward = 0
        state = (0, 0)
        time.sleep(0.5)

pygame.quit()
