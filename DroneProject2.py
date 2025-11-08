import pygame
import numpy as np
import random
import time

# ------------------- GAME INITIALIZATION -------------------
pygame.init()
WIDTH, HEIGHT = 500, 500
ROWS, COLS = 10, 10
CELL_SIZE = WIDTH // ROWS

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (0, 200, 0)
RED = (255, 60, 60)
BLUE = (30, 144, 255)
GRAY = (200, 200, 200)

# Create screen
screen = pygame.display.set_mode((WIDTH, HEIGHT + 60))  # extra space for info text
pygame.display.set_caption("Drone Automation using Q-Learning")

# Fonts
font = pygame.font.SysFont("Arial", 24)

# Environment Setup
goal = (ROWS - 1, COLS - 1)
obstacles = [(3, 3), (3, 4), (4, 4), (5, 2), (6, 6)]

# Q-learning Parameters
actions = ['up', 'down', 'left', 'right']
Q = np.zeros((ROWS, COLS, len(actions)))
alpha = 0.7     # learning rate
gamma = 0.9     # discount factor
epsilon = 0.1   # exploration rate
episodes = 500  # number of training episodes

# ------------------- RL HELPER FUNCTIONS -------------------

def get_next_state(state, action):
    """Returns the new position after taking an action"""
    x, y = state
    if action == 'up': x = max(0, x - 1)
    elif action == 'down': x = min(ROWS - 1, x + 1)
    elif action == 'left': y = max(0, y - 1)
    elif action == 'right': y = min(COLS - 1, y + 1)
    return (x, y)

def get_reward(state):
    """Defines reward system"""
    if state in obstacles:
        return -10
    elif state == goal:
        return 10
    else:
        return -1

# ------------------- Q-LEARNING TRAINING -------------------

for episode in range(episodes):
    state = (0, 0)
    done = False

    while not done:
        # Choose random or best action
        if random.uniform(0, 1) < epsilon:
            action_idx = random.randint(0, len(actions) - 1)
        else:
            action_idx = np.argmax(Q[state[0], state[1]])

        action = actions[action_idx]
        next_state = get_next_state(state, action)
        reward = get_reward(next_state)

        # Q-learning update rule
        Q[state[0], state[1], action_idx] += alpha * (
            reward + gamma * np.max(Q[next_state[0], next_state[1]]) - Q[state[0], state[1], action_idx]
        )
        state = next_state

        if state == goal or state in obstacles:
            done = True

print("Training complete ✅")

# ------------------- VISUAL SIMULATION -------------------

def draw_grid():
    """Draw the grid lines and environment"""
    for i in range(ROWS):
        for j in range(COLS):
            rect = pygame.Rect(j * CELL_SIZE, i * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            pygame.draw.rect(screen, GRAY, rect, 1)

def draw_environment(drone_state, score, episode):
    """Draw everything on screen"""
    screen.fill(WHITE)
    draw_grid()

    # Draw obstacles
    for ox, oy in obstacles:
        pygame.draw.rect(screen, RED, (oy * CELL_SIZE, ox * CELL_SIZE, CELL_SIZE, CELL_SIZE))

    # Draw goal
    pygame.draw.rect(screen, GREEN, (goal[1] * CELL_SIZE, goal[0] * CELL_SIZE, CELL_SIZE, CELL_SIZE))

    # Draw drone
    pygame.draw.circle(screen, BLUE, 
        (drone_state[1] * CELL_SIZE + CELL_SIZE // 2, drone_state[0] * CELL_SIZE + CELL_SIZE // 2), CELL_SIZE // 3)

    # Display score and episode
    text = font.render(f"Reward: {score}   Episode: {episode}", True, BLACK)
    screen.blit(text, (20, HEIGHT + 10))

    pygame.display.flip()

# ------------------- MAIN GAME LOOP -------------------

running = True
episode = 1
state = (0, 0)
total_reward = 0

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # Best learned action
    action_idx = np.argmax(Q[state[0], state[1]])
    next_state = get_next_state(state, actions[action_idx])
    reward = get_reward(next_state)
    total_reward += reward
    state = next_state

    draw_environment(state, total_reward, episode)
    time.sleep(0.2)

    # If drone reaches goal or hits obstacle, reset
    if state == goal or state in obstacles:
        episode += 1
        total_reward = 0
        state = (0, 0)
        time.sleep(0.5)

pygame.quit()
