import numpy as np
import cv2
import random
import os
from queue import PriorityQueue

# CONFIGURARE
GRID_SIZE = 64         
NUM_SAMPLES = 1000     
OBSTACLE_PROB = 0.08   

os.makedirs("dataset/inputs_rgb", exist_ok=True)
os.makedirs("dataset/labels", exist_ok=True)
os.makedirs("dataset/vis_2_sg", exist_ok=True)

def astar(grid, start, goal):
    rows, cols = grid.shape
    open_set = PriorityQueue()
    open_set.put((0, start))
    came_from = {}
    g_score = {start: 0}
    h = lambda a, b: abs(a[0] - b[0]) + abs(a[1] - b[1])
    
    while not open_set.empty():
        _, current = open_set.get()
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]

        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = current[0] + dr, current[1] + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                if grid[nr, nc] == 1: continue
                tentative_g = g_score[current] + 1
                if (nr, nc) not in g_score or tentative_g < g_score[(nr, nc)]:
                    came_from[(nr, nc)] = current
                    g_score[(nr, nc)] = tentative_g
                    open_set.put((tentative_g + h((nr, nc), goal), (nr, nc)))
    return None

print(f"🚀 Generăm {NUM_SAMPLES} mostre RGB...")
saved = 0
while saved < NUM_SAMPLES:
    seed = (np.random.rand(GRID_SIZE, GRID_SIZE) < OBSTACLE_PROB).astype(np.uint8)
    grid = cv2.dilate(seed, np.ones((3,3), np.uint8))
    
    free = np.argwhere(grid == 0)
    if len(free) < 20: continue
    s_idx, g_idx = random.sample(range(len(free)), 2)
    start, goal = tuple(free[s_idx]), tuple(free[g_idx])
    
    path = astar(grid, start, goal)
    if path is None or len(path) < 15: continue

    # INPUT RGB (3 CANALE)
    # Canal 0 (B): Goal, Canal 1 (G): Start, Canal 2 (R): Obstacole
    inp = np.zeros((GRID_SIZE, GRID_SIZE, 3), dtype=np.uint8)
    inp[grid == 1, 2] = 255 # Obstacole -> Rosu
    
    # Facem Start/Goal de 3x3 ca sa le "vada" AI-ul
    cv2.rectangle(inp, (start[1]-1, start[0]-1), (start[1]+1, start[0]+1), (0, 255, 0), -1) 
    cv2.rectangle(inp, (goal[1]-1, goal[0]-1), (goal[1]+1, goal[0]+1), (255, 0, 0), -1) # Albastru (in OpenCV e BGR)

    cv2.imwrite(f"dataset/inputs_rgb/{saved}.png", inp)

    # LABEL (Mască drum)
    lbl = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    for r, c in path: lbl[r, c] = 255
    lbl = cv2.dilate(lbl, np.ones((2,2), np.uint8))
    cv2.imwrite(f"dataset/labels/{saved}.png", lbl)

    # VIZUALIZARE (Harta curată)
    vis = np.zeros((GRID_SIZE, GRID_SIZE, 3), dtype=np.uint8)
    vis[grid == 1] = (255, 255, 255) # Obstacole albe
    vis[start[0], start[1]] = (0, 255, 0) # Verde
    vis[goal[0], goal[1]] = (0, 0, 255) # Rosu (BGR viz)
    cv2.imwrite(f"dataset/vis_2_sg/{saved}.png", vis)

    saved += 1
    if saved % 100 == 0: print(f"Hatz! {saved} gata.")