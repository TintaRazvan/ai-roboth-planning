import numpy as np
import cv2
import random
import os
from queue import PriorityQueue

# ============================
# PARAMETRI (RAPID / DEBUG)
# ============================
GRID_SIZE = 48
NUM_SAMPLES = 100
OBSTACLE_PROB = 0.10

# path mai gros => invatabil
PATH_RADIUS = 2  # 2 => 5x5

# limite anti-blocare
MAX_ATTEMPTS = NUM_SAMPLES * 30
MAX_EXPANSIONS = GRID_SIZE * GRID_SIZE * 4  # limita cautare A*

# ============================
# FOLDERE
# ============================
os.makedirs("dataset/inputs_gray", exist_ok=True)
os.makedirs("dataset/inputs_color", exist_ok=True)
os.makedirs("dataset/labels", exist_ok=True)

# ============================
# A* cu limita de expansiuni
# ============================
def astar(grid, start, goal, max_expansions=MAX_EXPANSIONS):
    rows, cols = grid.shape
    open_set = PriorityQueue()
    open_set.put((0, start))
    came_from = {}

    g_score = {start: 0}

    def h(a, b):
        # Manhattan
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    expansions = 0

    while not open_set.empty():
        expansions += 1
        if expansions > max_expansions:
            return None

        _, current = open_set.get()

        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]

        for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            nx, ny = current[0] + dx, current[1] + dy
            neighbor = (nx, ny)

            if 0 <= nx < rows and 0 <= ny < cols:
                if grid[nx, ny] == 1:   # obstacol
                    continue

                tentative_g = g_score[current] + 1
                if (neighbor not in g_score) or (tentative_g < g_score[neighbor]):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score = tentative_g + h(neighbor, goal)
                    open_set.put((f_score, neighbor))

    return None

def random_free_cell(grid):
    # alege rapid o celula libera; evita bucle infinite
    for _ in range(2000):
        x = random.randint(0, GRID_SIZE - 1)
        y = random.randint(0, GRID_SIZE - 1)
        if grid[x, y] == 0:
            return (x, y)
    return None

# ============================
# GENERARE
# ============================
saved = 0
attempts = 0
i = 0

while saved < NUM_SAMPLES and attempts < MAX_ATTEMPTS:
    attempts += 1

    grid = (np.random.rand(GRID_SIZE, GRID_SIZE) < OBSTACLE_PROB).astype(np.float32)

    start = random_free_cell(grid)
    goal = random_free_cell(grid)
    if start is None or goal is None or start == goal:
        continue

    path = astar(grid, start, goal)
    if path is None:
        continue

    # INPUT (grayscale numeric)
    input_map = grid.copy()
    input_map[start] = 0.5
    input_map[goal] = 0.75

    # LABEL (path gros 5x5)
    label_map = np.zeros_like(grid)
    for x, y in path:
        for dx in range(-PATH_RADIUS, PATH_RADIUS + 1):
            for dy in range(-PATH_RADIUS, PATH_RADIUS + 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE:
                    label_map[nx, ny] = 1.0

    # SAVE grayscale
    cv2.imwrite(f"dataset/inputs_gray/{i}.png", (input_map * 255).astype(np.uint8))
    cv2.imwrite(f"dataset/labels/{i}.png", (label_map * 255).astype(np.uint8))

    # SAVE color (vizual)
    color_img = np.zeros((GRID_SIZE, GRID_SIZE, 3), dtype=np.uint8)
    color_img[input_map == 0.0] = (0, 0, 0)          # liber - negru
    color_img[input_map == 1.0] = (255, 255, 255)    # obstacol - alb
    color_img[input_map == 0.5] = (0, 255, 0)        # start - verde
    color_img[input_map == 0.75] = (0, 0, 255)       # goal - rosu
    cv2.imwrite(f"dataset/inputs_color/{i}.png", color_img)

    saved += 1
    i += 1

    if saved % 20 == 0:
        print(f"Progress: {saved}/{NUM_SAMPLES} (attempts={attempts})")

print(f"Dataset generat: {saved} exemple din {attempts} încercări | GRID={GRID_SIZE} OBST={OBSTACLE_PROB}")
