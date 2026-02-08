
# %% [markdown]

# Path Planning for Autonomous Vehicles using Agent-Based Modelling (ABM)

# This program implements a grid-based multi-agent pathfinding simulation where multiple vehicles navigate from predefined start positions to destination points while avoiding obstacles
# and avoiding collisions with one another. The environment is represented as a 2D grid with randomly generated obstacle cells, and each vehicle moves in discrete time steps. 
# The script supports two execution modes: (1) a heuristic reactive controller that selects moves based on distance to the goal, obstacle avoidance and penalties for revisiting recent cells, 
# and (2) an A* pathfinding mode with time-step reservations and optional WAIT actions to prevent agents occupying the same cell at the same time or swapping positions. 
# The simulation is repeated over multiple tries to explore different outcomes, and the best trajectory and distance for each vehicle (and the best overall run where all vehicles succeed) are recorded. 
# Finally, the program visualizes the vehicles’ movements in a pop-up animated window, showing their paths, targets and adjustments over time.

# Required instalations:
# In powershell run the following:
# # Python 3.10+ recommended
# # Numpy: pip install numpy
# # Matplotlib used for plotting + animation + pop-up window: pip install matplotlib
# # Pandas (optional): pip install pandas
# # Pop-up Window Support: pip install PySide6
# #
# # ONE COMMAND SETUP: pip install numpy matplotlib pandas PySide6

# %% [markdown]
# # Multi‑Agent Pathfinding using Two Modes: Heuristic and A* + Time Reservations
# 
# You can choose how to run the simulation:
# 
# ## Mode A — HEURISTIC (reactive)
# - Reactive decision rule (distance + penalties + exploration)
# - Can deadlock; multiple tries help
# - Keeps the best trajectories found across tries
# 
# ## Mode B — ASTAR_RESERVATION (shortest paths + collision avoidance)
# - Plans per vehicle using **A\*** on the grid (8‑directions + diagonals)
# - Allows **WAIT** actions (stay in place)
# - Prevents collisions using **time‑step vertex reservations** + **edge reservations** (prevents swaps)
# - Runs multiple tries by changing **priority order** of vehicles (keeps best run)
# - Reports **best distance and steps per vehicle** after all tries
# 
# The animation will be displayed in a pop‑up :
# - For external pop‑up windows, the Matplotlib backend must be chosen **before** importing `pyplot`.
# - If pop‑ups stop appearing after interrupts: **Restart Kernel → Run All**.
# 

# %% [markdown]
# ## Obstacle toggle change
# 
# - `REGENERATE_OBSTACLES_EACH_TRY = True` → **new random obstacle map each try**, but **static within that try** (A* is OK)
# - `REGENERATE_OBSTACLES_EACH_TRY = False` → **same obstacle map for all tries** (A* is OK)
# 
# A* requires obstacles **not** to change **each step**, so keep:
# - `DYNAMIC_OBSTACLES_EACH_STEP = False` when `RUN_MODE = "ASTAR_RESERVATION"`. If in 1 try there are 90 steps, the obstacles position will change 90 times.
# 

# %%
# --- Backend selection: prefer pop-up Qt - that is modern, powerfull GUI framework and Tk that is a lightweight GUI toolkit that comes bundled with many Python installs. Else interactive inline (ipympl) ---
import sys, subprocess, matplotlib  # Import Python/system tools + Matplotlib for backend control

def _ensure(pkg: str):  # Define helper that guarantees a package is importable (installs if needed)
    """Import pkg; if missing, pip install then import."""  # Docstring describing the helper’s purpose
    try:  # Start a protected block in case import fails
        __import__(pkg)  # Try importing the package by name
        return True  # Success: package is available
    except Exception:  # If import fails for any reason
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])  # Install the package via pip
        try:  # Try importing again after installation
            __import__(pkg)  # Import the newly installed package
            return True  # Success after installation
        except Exception:  # If it still fails (e.g., install blocked)
            return False  # Report failure to caller

if "matplotlib.pyplot" in sys.modules:  # If pyplot was already imported, backend switching may not work
    print("WARNING: matplotlib.pyplot is already imported. Restart the kernel to switch backends cleanly.")  # Warn user

backend = None  # Track which backend was successfully set (None means “not set yet”)

if _ensure("PySide6"):  # Ensure PySide6 exists (needed for the QtAgg GUI backend)
    try:  # Try enabling QtAgg backend (best pop-up experience)
        matplotlib.use("QtAgg", force=True)  # Force Matplotlib to use QtAgg for external window pop-ups
        backend = "QtAgg"  # Record success so we don’t try other backends
    except Exception:  # If QtAgg cannot be activated (missing system deps, etc.)
        backend = None  # Keep backend unset so we can try another option

if backend is None:  # If QtAgg failed or wasn’t available
    try:  # Try enabling TkAgg backend (alternative GUI pop-up backend)
        matplotlib.use("TkAgg", force=True)  # Force Matplotlib to use TkAgg for external window pop-ups
        backend = "TkAgg"  # Record that TkAgg worked
    except Exception:  # If TkAgg also fails
        backend = None  # Keep backend unset for the next fallback

if backend is None:  # If no GUI backends worked, fall back to inline interactive rendering
    if _ensure("ipympl"):  # Ensure ipympl exists (Jupyter interactive backend)
        backend = "ipympl"  # Record that we’re using ipympl
        print("Falling back to ipympl interactive inline canvas (no external pop-up).")  # Inform user of fallback
    else:  # If ipympl cannot be installed/used
        print("ipympl fallback not available. Last resort: inline plots (animation may be limited).")  # Final fallback note

print(f"Matplotlib backend in use: {matplotlib.get_backend()}")  # Print the backend Matplotlib ended up using

import numpy as np, math  # Import NumPy for arrays/RNG and math for distances/trig
import matplotlib.pyplot as plt  # Import pyplot (after backend selection) for plotting commands
from matplotlib.animation import FuncAnimation  # Import animation class for step-by-step drawing
from matplotlib.patches import Polygon  # Import Polygon to draw 2D car shapes

try:  # Optional dependency: pandas for nicer tables
    import pandas as pd  # Import pandas if available
    _HAS_PANDAS = True  # Flag that pandas is available
except Exception:  # If pandas isn’t installed
    _HAS_PANDAS = False  # Flag that pandas is not available

print("Pandas available:", _HAS_PANDAS)  # Print whether pandas tables can be used

# %%
# --- User controls (edit these) ---

GRID_SIZE = 100 # set the grid width/height (GRID_SIZE x GRID_SIZE cells)
N_VEHICLES = 5 # set how many vehicles/agents to simulate
N_OBSTACLES = 100 # set how many obstacle cells to place on the grid
SEED = None  # set random seed: None = different randomness each run; integer = reproducible

RUN_MODE = "ASTAR_RESERVATION" # select the algorithm: HEURISTIC (reactive) or A*_RESERVATION (A* planning + time reservations)

N_TRIES = 5  # set how many independent tries to run (we keep the best trajectories found)

REGENERATE_OBSTACLES_EACH_TRY = True
#   True  -> new random obstacle map at the START of each try (static within that try)
#   False -> use the same obstacle map for ALL tries (and all steps)

# allow diagonal moves (8-connected grid); if False, only up/down/left/right
ALLOW_DIAGONALS = True

# A* cost mode:
#   "distance" -> diagonal costs sqrt(2), straight costs 1 (shortest geometric path)
#   "steps"    -> every move costs 1 (shortest number of steps)
ASTAR_COST_MODE = "distance"

# Simulation limits
# cap the simulation length (prevents infinite loops; also caps A* space-time horizon)
MAX_STEPS = 2000          # cap on time steps (also caps A* time dimension)

# Animation speed & load
# set animation speed: milliseconds per displayed frame (smaller = faster)
INTERVAL_MS = 60          # milliseconds per displayed frame (smaller = faster)
# skip frames when displaying (2 shows every 2nd step, etc.) to speed up rendering
FRAME_STRIDE = 1          # show every Nth step (2 = faster)
# pause (in displayed frames) at the end of each try so you can see the result
PAUSE_BETWEEN_TRIES = 6   # small pause at end of each try in the pop-up
# set `SHOW_FULL_TRAILS` (configuration/value used later)
SHOW_FULL_TRAILS = False
# set `TRAIL_TAIL_LEN` (configuration/value used later)
TRAIL_TAIL_LEN = 25
# set `SHOW_LABELS` (configuration/value used later)
SHOW_LABELS = True
# Dynamic obstacles per step (NOT compatible with A* unless you re-plan each step)
# toggle obstacle randomization per step (must be False for A*; True is only meaningful for HEURISTIC)
DYNAMIC_OBSTACLES_EACH_STEP = False

# %%
# --- Pop-up reliability helpers ---
# set `_LAST_ANIM` (configuration/value used later)
_LAST_ANIM = None
# set `_LAST_FIG` (configuration/value used later)
_LAST_FIG = None

# define function `prepare_new_popup` (a reusable block of logic)
def prepare_new_popup():
    """Close any previous figures and use blocking show for reliable pop-ups."""
    # start an exception-safe block (we expect some backends/packages may be missing)
    try:
        # import Matplotlib (plotting + animation + pop-up window support)
        import matplotlib.pyplot as plt
        # execute this statement
        plt.ioff()
        # close previous figures (prevents re-run pop-up issues)
        plt.close("all")
    # handle errors from the try block gracefully
    except Exception as e:
        # call `print(...)` (execute that function)
        print("prepare_new_popup():", repr(e))

# define function `show_popup` (a reusable block of logic)
def show_popup(fig, anim=None):
    """Show a figure and block until the user closes the window."""
    # execute this statement
    global _LAST_ANIM, _LAST_FIG
    # set `_LAST_ANIM` (configuration/value used later)
    _LAST_ANIM = anim
    # set `_LAST_FIG` (configuration/value used later)
    _LAST_FIG = fig
    # start an exception-safe block (we expect some backends/packages may be missing)
    try:
        # import Matplotlib (plotting + animation + pop-up window support)
        import matplotlib.pyplot as plt
        # show the pop-up window and block until it is closed
        plt.show(block=True)
    # handle errors from the try block gracefully
    except Exception as e:
        # call `print(...)` (execute that function)
        print("show_popup():", repr(e))

# %%
# --- Environment initialisation+ run storage ---  # Section label: environment setup + storing tries

class RunStore:  # Define a small container class to keep runs for animation + reporting
    """Holds all tries so we can animate them and pick best results."""
    def __init__(self): self.runs = []  # Initialize storage list for all tries (each try = dict of results)
    def clear(self): self.runs.clear()  # Clear stored tries in-place (faster/cleaner than reassigning)

STORE = RunStore()  # Create a single global store instance used across the notebook

def clear_previous_runs(): STORE.clear(); print("Cleared previous run results.")  # Reset run history and confirm to user

def init_environment(grid_size: int, n_vehicles: int, n_obstacles: int, seed: int | None):  # Build vehicles + obstacles
    """Create vehicles and random obstacles (obstacles never overlap starts/goals)."""  # High-level purpose
    base = [  # Five default vehicle configs (vid, start_rc, goal_rc)
        ("V1", (5, 5), (90, 10)), ("V2", (10, 80), (80, 20)), ("V3", (20, 15), (75, 75)),
        ("V4", (50, 5), (5, 95)), ("V5", (95, 95), (10, 10)),
    ]
    chosen = base[:n_vehicles]  # Use the first N defaults when n_vehicles <= 5
    if n_vehicles > 5:  # If we need more than 5 vehicles, generate additional start/goal pairs deterministically
        for k in range(6, n_vehicles + 1):  # Create V6..Vn
            vid = f"V{k}"  # Vehicle id string
            start = ((k * 2) % grid_size, (k * 7) % grid_size)  # Start as (row, col) tuple (NOT an int)
            goal = ((grid_size - 1 - k * 3) % grid_size, (grid_size - 1 - k * 5) % grid_size)  # Goal as (row, col) tuple
            chosen.append((vid, start, goal))  # Append (vid, start_tuple, goal_tuple)

    vehicles = {vid: {"start": s, "goal": g} for vid, s, g in chosen}  # Build vehicle dict used by simulation/planners
    reserved = {p for cfg in vehicles.values() for p in (cfg["start"], cfg["goal"])}  # Cells that must remain obstacle-free
    rng = np.random.default_rng(seed)  # RNG (seeded if you want reproducibility)
    max_possible = grid_size * grid_size - len(reserved)  # Max obstacles we can place without blocking starts/goals
    if n_obstacles >= max_possible:  # Guard against impossible obstacle requests
        raise ValueError(f"Too many obstacles: {n_obstacles}. Max is {max_possible-1} given reserved starts/goals.")  # Explain the limit

    obs = set()  # Unique obstacle cells
    while len(obs) < n_obstacles:  # Sample until we have enough obstacles
        cell = (int(rng.integers(0, grid_size)), int(rng.integers(0, grid_size)))  # Random (row, col)
        if cell not in reserved: obs.add(cell)  # Keep only if it doesn't hit a start/goal

    return grid_size, sorted(obs), vehicles  # Return grid size, sorted obstacle list, and vehicle definitions

GRID_SIZE, OBSTACLES, VEHICLES = init_environment(GRID_SIZE, N_VEHICLES, N_OBSTACLES, SEED)  # Build environment using user settings
print(f"Environment ready | vehicles={len(VEHICLES)} obstacles={len(OBSTACLES)} seed={SEED}")  # Confirm what was generated


# %%
# --- Common helpers ---
# define function `euclid` (a reusable block of logic)
def euclid(a, b):
    # return a value and exit this function
    return math.hypot(a[0] - b[0], a[1] - b[1])

# define function `in_bounds` (a reusable block of logic)
def in_bounds(pos, grid_size):
    # set a value / configure something
    r, c = pos
    # return a value and exit this function
    return 0 <= r < grid_size and 0 <= c < grid_size

# define function `make_moves` (a reusable block of logic)
def make_moves(allow_diagonals: bool):
    # set `moves` (configuration/value used later)
    moves = [(-1,0),(1,0),(0,-1),(0,1)]
    # conditionally execute the following block when the condition is true
    if allow_diagonals:
        # set a value / configure something
        moves += [(-1,-1),(-1,1),(1,-1),(1,1)]
    # return a value and exit this function
    return moves

# set `MOVES` (configuration/value used later)
MOVES = make_moves(ALLOW_DIAGONALS)
# set `WAIT` (configuration/value used later)
WAIT = (0,0)


# define function `reserved_from_vehicles` (a reusable block of logic)
def reserved_from_vehicles(vehicles):
    """Cells that must remain obstacle-free: all starts and goals."""
    # set `res` (configuration/value used later)
    res = set()
    # loop over items (repeat the following block for each item)
    for cfg in vehicles.values():
        # execute this statement
        res.add(cfg["start"])
        # execute this statement
        res.add(cfg["goal"])
    # return a value and exit this function
    return res

# define function `sample_random_obstacles` (a reusable block of logic)
def sample_random_obstacles(grid_size, n_obstacles, forbidden, rng):
    """Sample n_obstacles unique cells not in forbidden."""
    # set `forbidden` (configuration/value used later)
    forbidden = set(forbidden)
    # set `max_possible` (configuration/value used later)
    max_possible = grid_size * grid_size - len(forbidden)
    # conditionally execute the following block when the condition is true
    if n_obstacles >= max_possible:
        # raise an error intentionally (to stop when configuration is invalid)
        raise ValueError(f"Too many obstacles: {n_obstacles} (max {max_possible-1}) for grid {grid_size}")
    # set `obs` (configuration/value used later)
    obs = set()
    # repeat the following block while the condition remains true
    while len(obs) < n_obstacles:
        # set `cell` (configuration/value used later)
        cell = (int(rng.integers(0, grid_size)), int(rng.integers(0, grid_size)))
        # conditionally execute the following block when the condition is true
        if cell in forbidden or cell in obs:
            # execute this statement
            continue
        # execute this statement
        obs.add(cell)
    # return a value and exit this function
    return sorted(obs)

# %% [markdown]
# ## Mode A — HEURISTIC (reactive)

# %%
# --- Heuristic policy parameters (Mode A) ---  # Section label: parameters for the reactive heuristic controller
TOP_K, EPSILON, VISIT_PENALTY, RECENT_PENALTY, OBS_NEAR_PENALTY = 3, 0.10, 0.9, 2.0, 2.0  # Set core scoring/exploration weights
STUCK_STEPS_TRIGGER, STUCK_EPSILON_BOOST, STUCK_TOPK_BOOST = 3, 0.25, 4  # Set “unstuck” boosts when an agent is blocked repeatedly

def obs_near_penalty(pos, obstacles_set):  # Count obstacles in the 8-neighborhood around a candidate cell
    r, c = pos  # Unpack row/col for readability
    return sum((r+dr, c+dc) in obstacles_set for dr in (-1,0,1) for dc in (-1,0,1) if (dr,dc)!=(0,0))  # Sum obstacle hits around pos

def choose_move_stochastic(pos, goal, visited_count, recent_queue, obstacles_set, others_set, rng, grid_size,  # Choose next move using scored candidates
                           top_k, epsilon, visit_penalty, recent_penalty, obs_near_penalty_mult):  # Parameters controlling exploration + penalties
    candidates = [(  # Build a list of (score, next_cell) options for all legal moves
        euclid(nxt, goal)  # Base term: distance-to-goal (greedy pull toward destination)
        + visit_penalty * visited_count.get(nxt, 0)  # Penalize revisiting frequently seen cells (discourage loops)
        + (recent_penalty if nxt in recent_queue else 0.0)  # Penalize recently visited cells (short-term memory)
        + obs_near_penalty_mult * obs_near_penalty(nxt, obstacles_set),  # Penalize moving near obstacles (safety margin)
        nxt  # Store the candidate next position
    ) for dr, dc in MOVES  # Consider each allowed move (4-dir or 8-dir depending on MOVES)
      for nxt in [(pos[0] + dr, pos[1] + dc)]  # Compute the next cell from the move delta
      if in_bounds(nxt, grid_size) and nxt not in obstacles_set and nxt not in others_set]  # Keep only legal + non-colliding moves

    if not candidates: return pos, pos  # If no legal moves exist, stay in place and report that as both chosen+best

    candidates.sort(key=lambda x: x[0])  # Sort by score ascending (lower score = more desirable)
    proposed_best = candidates[0][1]  # Store the best-scoring move (for visualization: proposed vs executed)

    if rng.random() < epsilon:  # With probability epsilon, explore by choosing a random legal candidate
        return candidates[int(rng.integers(0, len(candidates)))][1], proposed_best  # Return random choice + best proposal

    k = min(top_k, len(candidates))  # Limit choice to the best top_k candidates (keeps motion goal-directed)
    return candidates[int(rng.integers(0, k))][1], proposed_best  # Pick randomly among top-k to add diversity while staying near-best


# %%
# --- Heuristic simulation (one try) ---  # Section label: run one heuristic rollout and record frames + metrics
def simulate_once_heuristic(vehicles, obstacles, grid_size, rng, max_steps=2000):  # Simulate one try using the heuristic controller
    obs_set = set(obstacles)  # Convert obstacles to a set for O(1) membership checks

    state = {vid: {  # Build initial per-vehicle state dictionary
        "pos": cfg["start"],  # Current position starts at the vehicle start cell
        "goal": cfg["goal"],  # Store the goal cell for distance/termination checks
        "visited_count": {cfg["start"]: 1},  # Track how many times each cell was visited (loop avoidance)
        "recent": [cfg["start"]],  # Short-term memory of recent cells (discourage immediate backtracking)
        "done": (cfg["start"] == cfg["goal"]),  # Mark done immediately if start==goal
        "forced_streak": 0,  # Count consecutive “forced stays” to trigger exploration boost
    } for vid, cfg in vehicles.items()}  # Create this state for every vehicle

    def frame_from(pb, ex, ff):  # Build one animation frame from proposed-best, executed positions, and forced flags
        return {vid: {"pos": ex[vid], "proposed": pb[vid], "executed": ex[vid], "forced_stay": ff[vid]} for vid in vehicles}  # Pack per-vehicle info

    pos0 = {vid: s["pos"] for vid, s in state.items()}  # Snapshot initial positions (also initial proposal/execution)
    frames = [frame_from(pos0, pos0, {vid: False for vid in state})]  # Start with frame 0 (no one is forced yet)

    for _ in range(max_steps):  # Main simulation loop (one iteration = one time-step)
        occupied = {s["pos"] for s in state.values()}  # Cells currently occupied by vehicles
        desired, proposed_best = {}, {}  # desired=chosen move; proposed_best=best-scoring move (for visualization)

        for vid, s in state.items():  # Decide next move for each vehicle
            if s["done"]: desired[vid] = proposed_best[vid] = s["pos"]; continue  # If at goal, keep staying there
            stuck = (s["forced_streak"] >= STUCK_STEPS_TRIGGER)  # Check if vehicle is “stuck” (forced too often)
            eps = EPSILON + (STUCK_EPSILON_BOOST if stuck else 0.0)  # Increase exploration probability when stuck
            tk  = TOP_K   + (STUCK_TOPK_BOOST if stuck else 0)  # Consider more candidates when stuck
            chosen, best_scored = choose_move_stochastic(  # Pick move using heuristic scoring + randomness
                s["pos"], s["goal"], s["visited_count"], tuple(s["recent"]),  # Inputs: current pos/goal + memory
                obs_set, occupied - {s["pos"]}, rng, grid_size,  # Inputs: obstacles + other vehicles + RNG + grid
                top_k=tk, epsilon=eps, visit_penalty=VISIT_PENALTY, recent_penalty=RECENT_PENALTY, obs_near_penalty_mult=OBS_NEAR_PENALTY  # Weights
            )
            desired[vid], proposed_best[vid] = chosen, best_scored  # Store chosen move and best-scoring move separately

        counts = {p: 0 for p in desired.values()}  # Initialize destination counts (how many agents want each cell)
        for p in desired.values(): counts[p] += 1  # Count how many vehicles propose each destination cell

        executed = {vid: (state[vid]["pos"] if counts[nxt] > 1 else nxt) for vid, nxt in desired.items()}  # Resolve many-to-one collisions: losers stay
        vids = list(executed)  # Materialize vehicle ids once for pairwise swap checks
        for i in range(len(vids)):  # Detect and cancel head-on swaps (A<->B in one step)
            for j in range(i + 1, len(vids)):  # Compare each pair only once
                a, b = vids[i], vids[j]  # Pick two vehicles
                a_cur, b_cur = state[a]["pos"], state[b]["pos"]  # Their current positions
                if executed[a] == b_cur and executed[b] == a_cur and executed[a] != a_cur: executed[a] = a_cur; executed[b] = b_cur  # Cancel swap by forcing both to stay

        forced_flags, moved_any = {}, False  # forced_flags marks “wanted to move but got blocked”; moved_any detects deadlock
        for vid, nxt in executed.items():  # Apply executed moves and update state
            s, cur = state[vid], state[vid]["pos"]  # Convenience handles for the vehicle state and current cell
            forced_flags[vid] = (nxt == cur) and (desired[vid] != cur)  # Forced stay if execution stayed but desire differed
            s["forced_streak"] = (s["forced_streak"] + 1) if forced_flags[vid] else 0  # Update stuck counter (consecutive forced stays)
            if nxt != cur:  # If we actually moved, update memories and counters
                moved_any = True  # Record that at least one vehicle moved this step
                s["pos"] = nxt  # Update the vehicle’s position
                s["visited_count"][nxt] = s["visited_count"].get(nxt, 0) + 1  # Increment visit count for loop-avoidance penalty
                s["recent"] = (s["recent"] + [nxt])[-6:]  # Append and keep only last 6 recent cells
            if s["pos"] == s["goal"]: s["done"] = True  # Mark vehicle done when it reaches goal

        frames.append(frame_from(proposed_best, {vid: st["pos"] for vid, st in state.items()}, forced_flags))  # Store the new frame for animation
        if all(s["done"] for s in state.values()) or not moved_any: break  # Stop early if all reached goals or full deadlock

    per_vehicle = {}  # Collect final per-vehicle metrics and trajectories
    for vid in vehicles:  # Build metrics for each vehicle
        traj = [fr[vid]["pos"] for fr in frames]  # Extract the full position trajectory across frames
        dist = sum(euclid(traj[i-1], traj[i]) for i in range(1, len(traj)))  # Compute total travel distance (Euclidean per step)
        wait_steps = sum(traj[i] == traj[i-1] for i in range(1, len(traj)))  # Count how many times the vehicle did not move
        forced_stays = sum(fr[vid].get("forced_stay", False) for fr in frames[1:])  # Count how many waits were forced by conflicts
        per_vehicle[vid] = {  # Store results for this vehicle
            "reached": (traj[-1] == vehicles[vid]["goal"]),  # Whether the final position equals the goal cell
            "steps": len(traj) - 1,  # Number of time steps taken (frames-1)
            "distance": dist,  # Total geometric distance traveled
            "trajectory": traj,  # Full trajectory (list of (row,col) positions)
            "wait_steps": int(wait_steps),  # Congestion indicator: non-move steps
            "forced_stays": int(forced_stays),  # Congestion indicator: forced blocks due to collisions
            "forced_rate": float(forced_stays / max(1, len(traj) - 1)),  # Normalized congestion: forced per step
        }

    metrics = {  # Bundle try-level summary metrics (used for comparisons across tries)
        "success_all": all(pv["reached"] for pv in per_vehicle.values()),  # True if all vehicles reached goals
        "total_distance": sum(pv["distance"] for pv in per_vehicle.values()),  # Sum distance across all vehicles (lower is better)
        "total_steps": None,  # Not used in heuristic mode (A* mode may fill this)
        "n_frames": len(frames),  # Number of recorded frames (animation length)
    }
    return frames, metrics, per_vehicle  # Return everything needed for animation + reporting

# %% [markdown]
# ## Mode B — A* + Time‑Step Reservations

# %%
# --- A* (8-dir) + WAIT + time-step reservations ---  # Section label: cooperative multi-agent planning with space-time constraints
import heapq  # Import priority queue utilities used by A* (min-heap)

def octile_distance(a, b):  # Heuristic for 8-direction grids (more accurate than Manhattan with diagonals)
    dx, dy = abs(a[1]-b[1]), abs(a[0]-b[0])  # Compute column/row deltas between points
    F = math.sqrt(2) - 1  # Precompute diagonal factor used by octile metric
    return F * min(dx, dy) + max(dx, dy)  # Octile distance (admissible for 8-dir movement)

def move_cost(dr, dc, cost_mode="distance"):  # Cost of a move depending on whether we measure steps or geometry
    if cost_mode == "steps": return 1.0  # In "steps" mode, every action costs 1 (including diagonals and wait)
    if dr == 0 and dc == 0: return 1.0  # WAIT consumes time, so it costs 1 in distance-mode too
    return math.sqrt(2) if (dr and dc) else 1.0  # Diagonal costs sqrt(2), straight costs 1

def reconstruct_path(parent, s):  # Rebuild path by following parent pointers backward to the start
    path = [s]  # Start from the end state (r,c,t)
    while s in parent: s = parent[s]; path.append(s)  # Walk backward until reaching the start state
    return path[::-1]  # Reverse so path goes start->goal in time order

def astar_time_reservation(start_rc, goal_rc, obstacles_set, grid_size, reserved_vertices, reserved_edges, max_time, cost_mode="distance"):  # A* in (r,c,t)
    if start_rc in obstacles_set: return None  # Fail fast if the start is inside an obstacle
    start = (start_rc[0], start_rc[1], 0)  # Create initial space-time node at time t=0
    h = (octile_distance(start_rc, goal_rc) if ALLOW_DIAGONALS else euclid(start_rc, goal_rc))  # Heuristic value from start to goal
    open_heap, g, parent = [(h, 0.0, start)], {start: 0.0}, {}  # Initialize heap, g-cost table, and parent links

    while open_heap:  # Continue until we either find a goal or exhaust all options
        _, gscore, (r, c, t) = heapq.heappop(open_heap)  # Pop the node with lowest f = g + h
        if (r, c) == goal_rc: return reconstruct_path(parent, (r, c, t))  # Stop when we reach the goal cell (any time)
        if t >= max_time: continue  # Respect the maximum planning horizon to keep search bounded

        for dr, dc in (MOVES + [WAIT]):  # Expand neighbors: all moves plus WAIT action
            nr, nc, nt = r + dr, c + dc, t + 1  # Compute next cell and next time step
            if not in_bounds((nr, nc), grid_size) or (nr, nc) in obstacles_set: continue  # Skip out-of-grid or obstacle cells
            if (nt in reserved_vertices and (nr, nc) in reserved_vertices[nt]): continue  # Skip if another agent reserved this vertex at time nt
            edge, opp = ((r, c), (nr, nc)), ((nr, nc), (r, c))  # Build directed edge and reverse edge for swap prevention
            if nt in reserved_edges and (edge in reserved_edges[nt] or opp in reserved_edges[nt]): continue  # Skip edge conflicts (including swaps)

            ns, ng = (nr, nc, nt), gscore + move_cost(dr, dc, cost_mode)  # Candidate next state and its new g-cost
            if ng < g.get(ns, float("inf")):  # Relaxation: keep the cheaper path to ns
                g[ns], parent[ns] = ng, (r, c, t)  # Store best-known cost and parent pointer for reconstruction
                h = (octile_distance((nr, nc), goal_rc) if ALLOW_DIAGONALS else euclid((nr, nc), goal_rc))  # Heuristic from ns to goal
                heapq.heappush(open_heap, (ng + h, ng, ns))  # Push ns with its f-score to be explored later

    return None  # No collision-free path found within the time horizon

def plan_paths_prioritized_astar(vehicles, obstacles, grid_size, priority_order, max_time, cost_mode="distance"):  # Plan agents one-by-one with reservations
    obstacles_set = set(obstacles)  # Convert to set for fast obstacle checks
    reserved_vertices, reserved_edges = {}, {}  # Reservations: vertex(t)->cells, edge(t)->(from,to) pairs
    rv = lambda t, rc: reserved_vertices.setdefault(t, set()).add(rc)  # Small helper: reserve a vertex at time t
    re_ = lambda t, a, b: reserved_edges.setdefault(t, set()).add((a, b))  # Small helper: reserve an edge at time t

    for vid in vehicles: rv(0, vehicles[vid]["start"])  # Reserve all start positions at t=0 to prevent overlap at time 0
    paths = {}  # Store final per-vehicle path as a list of (r,c)

    for vid in priority_order:  # Plan vehicles in priority order (earlier vehicles constrain later ones)
        start, goal = vehicles[vid]["start"], vehicles[vid]["goal"]  # Read start/goal for this vehicle
        st_path = astar_time_reservation(start, goal, obstacles_set, grid_size, reserved_vertices, reserved_edges, max_time, cost_mode)  # Plan in space-time
        if st_path is None: return None  # If any vehicle cannot be planned, the whole prioritized plan fails
        pos_over_time = [(r, c) for (r, c, _) in st_path]  # Drop the time component for animation/scoring convenience
        paths[vid] = pos_over_time  # Store this planned path

        for (r0, c0, t0), (r1, c1, t1) in zip(st_path[:-1], st_path[1:]):  # Reserve all transitions along the planned path
            rv(t1, (r1, c1))  # Reserve the destination vertex at time t1
            re_(t1, (r0, c0), (r1, c1))  # Reserve the directed edge to prevent conflicts/swaps at time t1

    return paths  # Return all planned paths (collision-free under the reservation rules)

def paths_to_frames(vehicles, paths, max_steps):  # Convert static planned paths into frame dictionaries for the animator
    order = list(vehicles)  # Use a stable vehicle order for consistent animation indexing
    horizon = min(max(len(paths[v]) - 1 for v in order), max_steps)  # Choose how many time steps to show (bounded by max_steps)
    frames = [{  # Build one frame per time step t
        vid: {  # One entry per vehicle per frame
            "pos": (paths[vid][t] if t < len(paths[vid]) else paths[vid][-1]),  # Current position at time t (clamped at end)
            "proposed": (paths[vid][t+1] if t+1 < len(paths[vid]) else paths[vid][-1]),  # Next planned cell (or stay at end)
            "executed": (paths[vid][t+1] if t+1 < len(paths[vid]) else paths[vid][-1]),  # Executed equals proposed in A* plan
            "forced_stay": False,  # No forced stays in A* frames (WAITs are planned, not forced)
        } for vid in order  # Fill the frame for every vehicle
    } for t in range(horizon + 1)]  # Create all frames from t=0..horizon

    for vid in order: frames[-1][vid]["proposed"] = frames[-1][vid]["executed"] = frames[-1][vid]["pos"]  # Make last frame self-consistent
    return frames  # Return frames compatible with the same animation code as heuristic mode

def score_paths(vehicles, paths):  # Compute per-vehicle + global metrics for a planned solution
    per_vehicle = {  # Build metrics for each vehicle
        vid: (lambda traj, goal: {  # Wrap in lambda to keep it one expression per vehicle
            "reached": (traj[-1] == goal),  # Whether final position equals goal
            "steps": len(traj) - 1,  # Number of steps taken along the path
            "distance": sum(euclid(traj[i-1], traj[i]) for i in range(1, len(traj))),  # Total geometric distance travelled
            "trajectory": traj,  # Full (r,c) path over time
            "wait_steps": sum(traj[i] == traj[i-1] for i in range(1, len(traj))),  # Count WAIT actions (same cell consecutive)
            "forced_stays": 0,  # In A* mode, waits are planned rather than collision-forced
            "forced_rate": 0.0,  # Forced rate is 0 because forced stays are not used here
        })(paths[vid], cfg["goal"]) for vid, cfg in vehicles.items()  # Apply to each vehicle config
    }

    metrics = {  # Aggregate try-level metrics (used to compare across tries)
        "success_all": all(p["reached"] for p in per_vehicle.values()),  # True if every vehicle reached its goal
        "total_distance": sum(p["distance"] for p in per_vehicle.values()),  # Sum of distances across vehicles
        "total_steps": sum(p["steps"] for p in per_vehicle.values()),  # Sum of steps across vehicles
        "n_frames": None,  # Frames are computed separately from paths via paths_to_frames()
    }
    return metrics, per_vehicle  # Return global metrics plus per-vehicle details


# %% [markdown]
# ## Run N_TRIES (choose mode via RUN_MODE) and keep the best

# %%
# --- Multi-try runner (HEURISTIC or ASTAR_RESERVATION) ---  # Section label: run N_TRIES and store every try for animation/reporting
def run_many_tries():  # Run multiple tries, keep best-per-vehicle and best “all success” run
    STORE.clear()  # Reset stored tries so reruns don’t append to old results
    if RUN_MODE.upper() == "ASTAR_RESERVATION" and DYNAMIC_OBSTACLES_EACH_STEP:  # A* cannot handle per-step changing obstacles (without replanning)
        raise ValueError("DYNAMIC_OBSTACLES_EACH_STEP=True is not compatible with ASTAR_RESERVATION. Set it to False or use HEURISTIC.")  # Stop with clear guidance

    base_grid, base_vehicles, base_obstacles = GRID_SIZE, VEHICLES, OBSTACLES  # Snapshot base environment config used across tries
    vids = list(base_vehicles)  # Fixed list of vehicle ids (used for priority shuffling in A* mode)
    best_per_vehicle, best_all_run = {vid: None for vid in vids}, None  # Track best result per vehicle + best run where all succeed

    for t in range(N_TRIES):  # Repeat the whole simulation/planning N_TRIES times
        obstacles = init_environment(base_grid, len(base_vehicles), N_OBSTACLES, None)[1] if REGENERATE_OBSTACLES_EACH_TRY else base_obstacles  # Pick obstacle map for this try
        rng = np.random.default_rng(None)  # New RNG each try (Monte Carlo variability)

        if RUN_MODE.upper() == "HEURISTIC":  # Mode A: reactive policy roll-out
            frames, metrics, per_vehicle = simulate_once_heuristic(base_vehicles, obstacles, base_grid, rng, max_steps=MAX_STEPS)  # Simulate step-by-step with collision rules
        elif RUN_MODE.upper() == "ASTAR_RESERVATION":  # Mode B: cooperative planning (prioritized A* with reservations)
            priority = vids[:]  # Start with a copy of vehicle ids
            rng.shuffle(priority)  # Shuffle priority order to explore different “who goes first” solutions
            paths = plan_paths_prioritized_astar(base_vehicles, obstacles, base_grid, priority_order=priority, max_time=MAX_STEPS, cost_mode=ASTAR_COST_MODE)  # Plan collision-free paths

            if paths is None:  # If planning fails for any vehicle, generate a “failure try” placeholder
                frames = [{vid: {"pos": base_vehicles[vid]["start"], "proposed": base_vehicles[vid]["start"], "executed": base_vehicles[vid]["start"], "forced_stay": False} for vid in vids}]  # One-frame “no motion”
                metrics = {"success_all": False, "total_distance": float("inf"), "total_steps": float("inf"), "n_frames": 1}  # Mark failure with infinite cost
                per_vehicle = {vid: {"reached": False, "steps": 0, "distance": float("inf"), "trajectory": [base_vehicles[vid]["start"]]} for vid in vids}  # Per-vehicle failure records
            else:  # If planning succeeded, score and convert paths to animation frames
                metrics, per_vehicle = score_paths(base_vehicles, paths)  # Compute distances/steps per vehicle and totals
                frames = paths_to_frames(base_vehicles, paths, max_steps=MAX_STEPS)  # Convert planned paths into frame dictionaries
                metrics["n_frames"] = len(frames)  # Store how long the animation is for this try
        else:  # If mode string is invalid, fail loudly
            raise ValueError(f"Unknown RUN_MODE: {RUN_MODE}")  # Protect against typos in configuration

        total_wait = sum(p.get("wait_steps", 0) for p in per_vehicle.values())  # Total non-move steps across vehicles (waits + forced stays)
        total_forced = sum(p.get("forced_stays", 0) for p in per_vehicle.values())  # Total collision-forced stays (heuristic) or 0 (A* mode)
        cong_rate = total_forced / max(1, sum(p.get("steps", 0) for p in per_vehicle.values()))  # Normalize forced stays by total steps to estimate congestion

        STORE.runs.append({"try_index": t, "frames": frames, "metrics": metrics, "per_vehicle": per_vehicle, "total_wait_steps": int(total_wait), "total_forced_stays": int(total_forced), "congestion_rate": float(cong_rate), "obstacles": obstacles})  # Save everything needed for animation + reports

        for vid, pv in per_vehicle.items():  # Update best-per-vehicle records using this try’s results
            if pv["reached"] and (best_per_vehicle[vid] is None or pv["distance"] < best_per_vehicle[vid]["distance"]):  # Keep the shortest successful trajectory for that vehicle
                best_per_vehicle[vid] = {"distance": pv["distance"], "steps": pv["steps"], "trajectory": pv["trajectory"], "try_index": t}  # Store best stats + which try produced them

        if metrics.get("success_all", False) and (best_all_run is None or metrics["total_distance"] < best_all_run[1]):  # Update “best all-success” run if this try beats previous best
            best_all_run = (t, metrics["total_distance"])  # Store (try_index, total_distance) for the best global successful try

    return best_per_vehicle, best_all_run  # Return best-per-vehicle and best “all succeed” run summary

best_per_vehicle, best_all_run = run_many_tries()  # Execute the multi-try routine and capture outputs
print(f"Completed {len(STORE.runs)} tries using RUN_MODE={RUN_MODE}.")  # Confirm number of tries executed and which mode ran
print("Best all-success run:", best_all_run)  # Print the best run index + its total distance (or None if none succeeded)


# %%
# --- Report: best distance + steps per vehicle (after all tries) ---  # Section label: summarize best results found per vehicle
rows = [  # Build one summary row per vehicle for easy printing/table display
    (  # Choose the correct dict based on whether a best run exists for this vehicle
        {"vehicle": vid, "best_found": False, "best_distance": None, "best_steps": None, "best_try": None}  # No successful trajectory found
        if (b := best_per_vehicle.get(vid)) is None  # If we have no stored best result for this vehicle
        else {"vehicle": vid, "best_found": True, "best_distance": round(float(b["distance"]), 3), "best_steps": int(b["steps"]), "best_try": int(b["try_index"]) + 1}  # Successful best trajectory summary
    )
    for vid in VEHICLES  # Iterate over all vehicles in the environment (dict keys)
]  # End list comprehension that produces the full report rows list

(pd.DataFrame(rows).sort_values("vehicle") if _HAS_PANDAS else rows)  # Show a sorted pandas table if available, otherwise show raw list


# %%
# --- Bonus metrics report: congestion / coordination summary per try ---
# This table helps you demonstrate "multi-agent congestion" and implicit collaboration/competition.

try_rows = []
for run in STORE.runs:
    t = run["try_index"] + 1  # convert 0-based to 1-based for display
    m = run["metrics"]
    try_rows.append({
        "try": t,
        "success_all": bool(m.get("success_all", False)),            # all vehicles reached goals?
        "total_distance": float(m.get("total_distance", float("inf"))),  # sum of distances across vehicles
        "total_steps": (None if m.get("total_steps") is None else int(m.get("total_steps"))),
        "total_wait_steps": int(run.get("total_wait_steps", 0)),     # total non-move steps (all vehicles)
        "total_forced_stays": int(run.get("total_forced_stays", 0)), # total blocked steps (all vehicles)
        "congestion_rate": float(run.get("congestion_rate", 0.0)),   # forced stays / total steps
        "n_frames": int(m.get("n_frames", 0)),                       # frames produced for animation
    })

if _HAS_PANDAS:
    df_tries = pd.DataFrame(try_rows).sort_values(["success_all", "total_distance"], ascending=[False, True])
    df_tries
else:
    try_rows

# Print the best all-success try if one exists
if best_all_run is not None:
    best_try = best_all_run[0] + 1
    print(f"Best all-success try: Try {best_try} (total_distance={best_all_run[1]:.3f})")
else:
    print("No try reached goals for all vehicles (reduce obstacles or increase MAX_STEPS).")


# %% [markdown]
# ## Pop‑up: animate Try 1 → N_TRIES, then stop and show best distances

# %%
# --- Animation (pop-up window) ---  # Section label: visualize all tries sequentially in a GUI pop-up
def animate_all_tries_popup(store, vehicles, best_per_vehicle, interval_ms=60, frame_stride=1, pause_between_tries=6, show_full_trails=False, trail_tail_len=25, show_labels=True):  # Build an animation over all stored tries
    assert store.runs, "No runs stored. Run the try runner first."  # Fail fast if nothing was simulated/planned

    order, n_agents, n_tries = list(vehicles), len(vehicles), len(store.runs)  # Fix vehicle order + cache sizes for speed/readability

    try_data = [  # Precompute arrays for each try so update() is fast
        (lambda frames, obstacles: {  # Wrap per-run preprocessing in a lambda to keep it compact
            "obstacles": obstacles,  # Keep obstacles for this try (for drawing)
            "pos_xy": np.array([[(fr[v]["pos"][1], fr[v]["pos"][0]) for v in order] for fr in frames], float),  # Positions (x=col,y=row) over time
            "prop_xy": np.array([[(fr[v]["proposed"][1], fr[v]["proposed"][0]) for v in order] for fr in frames], float),  # Proposed targets over time
            "exec_xy": np.array([[(fr[v]["executed"][1], fr[v]["executed"][0]) for v in order] for fr in frames], float),  # Executed targets over time
            "forced": np.array([[fr[v]["forced_stay"] for v in order] for fr in frames], bool),  # Forced-stay flags over time
        })(run["frames"], run["obstacles"])  # Feed frames/obstacles from the stored run
        for run in store.runs  # Do this for every try
    ]  # End preprocessing list

    for d in try_data:  # Add headings to each try (direction of motion) for car orientation
        pos = d["pos_xy"]  # Alias to the position array
        delta = np.diff(pos, axis=0, prepend=pos[:1])  # Compute per-step movement vectors (dx,dy), keeping same shape
        d["headings"] = np.where((delta[...,0]!=0)|(delta[...,1]!=0), np.arctan2(delta[...,1], delta[...,0]), 0.0)  # Convert dx/dy to angles (radians)

    stride = max(1, int(frame_stride))  # Ensure stride is at least 1 to avoid infinite loops
    timeline = [  # Build a global timeline: (try_index, frame_index) including pauses between tries
        (t, f) for t, d in enumerate(try_data)  # Loop over tries
        for f in (list(range(0, d["pos_xy"].shape[0], stride)) + [d["pos_xy"].shape[0]-1]*int(pause_between_tries))  # Frames + repeated last frame pause
    ]  # End global timeline

    prepare_new_popup()  # Ensure a fresh pop-up window on reruns (avoids VS Code/Jupyter backend weirdness)

    fig, ax = plt.subplots(figsize=(8, 8))  # Create a new figure/axes to draw the animation in a pop-up
    ax.set(xlim=(-1, GRID_SIZE), ylim=(-1, GRID_SIZE), aspect="equal")  # Set view limits and square aspect ratio
    ax.grid(True, linewidth=0.3)  # Draw a light grid

    obs_sc = ax.scatter([], [], s=70, marker="s", zorder=1)  # Create obstacle scatter (we will update its offsets)
    def set_obstacles(obs): obs_sc.set_offsets(np.array([(c, r) for r, c in obs], float) if obs else np.empty((0,2)))  # Update obstacle scatter positions (x=col,y=row)

    for cfg in vehicles.values(): ax.scatter([cfg["goal"][1]], [cfg["goal"][0]], s=160, marker="X", zorder=2)  # Draw each destination marker once

    CAR_SCALE = 2.6  # Scale factor for car polygons (increase to make cars larger)
    CAR_BODY = np.array([[-0.45,-0.22],[0.20,-0.22],[0.20,0.22],[-0.45,0.22],[-0.45,-0.22]]) * CAR_SCALE  # Car body polygon (local coordinates)
    CAR_NOSE = np.array([[0.20,-0.22],[0.55,0.0],[0.20,0.22],[0.20,-0.22]]) * CAR_SCALE  # Car “nose” polygon (local coordinates)

    def rot_trans(P, x, y, th):  # Rotate and translate polygon points to world coordinates
        ct, st = math.cos(th), math.sin(th)  # Compute cos/sin once for rotation matrix
        return (P @ np.array([[ct, -st], [st, ct]]).T) + np.array([x, y])  # Apply rotation then translation

    trails = [ax.plot([], [], linewidth=3.0, zorder=2)[0] for _ in range(n_agents)]  # One polyline trail per vehicle
    labels = [ax.text(0, 0, order[i], fontsize=8, zorder=5) for i in range(n_agents)] if show_labels else None  # Optional per-vehicle text labels
    proposed_sc = ax.scatter([], [], s=14, marker="x", alpha=0.35, zorder=3)  # Mark proposed targets (x)
    executed_sc = ax.scatter([], [], s=16, marker="o", alpha=0.35, zorder=3)  # Mark executed targets (o)

    try_counter_text = ax.text(0.02, 0.02, "", transform=ax.transAxes, va="bottom", ha="left", fontsize=11, bbox=dict(boxstyle="round", facecolor="white", alpha=0.75), zorder=20)  # Bottom-left try label
    summary_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", ha="left", fontsize=10, bbox=dict(boxstyle="round", facecolor="white", alpha=0.85), zorder=20)  # Top-left final summary box
    summary_text.set_visible(False)  # Hide summary until the animation finishes

    set_obstacles(try_data[0]["obstacles"])  # Initialize obstacle drawing for the first try
    x0y0 = try_data[0]["pos_xy"][0]  # Initial (x,y) positions for all vehicles
    body_patches, nose_patches = [], []  # Store Matplotlib patches so we can update them each frame
    for i in range(n_agents):  # Create one pair of polygons per vehicle (body + nose)
        x0, y0 = x0y0[i]  # Read initial position for vehicle i
        body = Polygon(rot_trans(CAR_BODY, x0, y0, 0.0), closed=True, linewidth=1.5, edgecolor="black", zorder=6)  # Create body patch
        nose = Polygon(rot_trans(CAR_NOSE, x0, y0, 0.0), closed=True, linewidth=1.5, edgecolor="black", zorder=7)  # Create nose patch
        body.set_facecolor("dodgerblue"); nose.set_facecolor("dodgerblue")  # Default car color = blue
        ax.add_patch(body); ax.add_patch(nose)  # Add patches to axes so they render
        body_patches.append(body); nose_patches.append(nose)  # Keep references for fast updates
        if labels: labels[i].set_position((x0 + 0.35, y0 + 0.35))  # Place label near the car if labels are enabled

    stopped = {"flag": False}  # Mutable flag so the close-event can stop the animation
    def _on_close(_): stopped["flag"] = True;  (anim.event_source.stop() if "anim" in locals() else None)  # Stop updates if the user closes the window
    fig.canvas.mpl_connect("close_event", _on_close)  # Attach close handler so pop-up is safely closable

    def _format_best():  # Build the final “best per vehicle” summary text shown at the end
        return "Best distance per vehicle (after all tries):\n" + "\n".join(  # Header + per-vehicle lines
            f"  {vid}: (no successful path found)" if (b := best_per_vehicle.get(vid)) is None else f"  {vid}: distance={b['distance']:.3f}, steps={b['steps']} (try {b['try_index']+1})"  # One line per vehicle
            for vid in order  # Maintain the same ordering as the animation
        )  # End join of lines

    last_t = {"t": 0}  # Track try transitions so we can clear trails and update obstacles when try changes

    def update(global_idx):  # Draw one animation step given a global timeline index
        if stopped["flag"]: return []  # If the window was closed, stop drawing immediately
        if global_idx >= len(timeline):  # If we passed the end of the timeline, show summary and stop
            summary_text.set_text(_format_best()); summary_text.set_visible(True)  # Display final best-distance summary
            try: anim.event_source.stop()  # Stop the animation loop if possible
            except Exception: pass  # Ignore backend-specific stop errors
            return [summary_text, try_counter_text]  # Return artists to redraw

        t, f = timeline[global_idx]  # Decode which try and which frame we are rendering now
        d = try_data[t]  # Select precomputed arrays for this try
        if t != last_t["t"]:  # If we just entered a new try, reset visuals for a clean transition
            last_t["t"] = t  # Record new try index
            for tr in trails: tr.set_data([], [])  # Clear all trails at the start of a new try
            set_obstacles(d["obstacles"])  # Update obstacle drawing to match this try’s obstacle map

        proposed_sc.set_offsets(d["prop_xy"][f]); executed_sc.set_offsets(d["exec_xy"][f])  # Update proposed/executed markers for this frame
        artists = [proposed_sc, executed_sc, try_counter_text]  # Start the artist list (Matplotlib uses this for redraw bookkeeping)

        pos, headings, forced = d["pos_xy"][f], d["headings"][f], d["forced"][f]  # Pull current positions, headings, and forced flags for frame f
        for i in range(n_agents):  # Update each vehicle’s car polygon, trail, and label
            x, y, th = pos[i,0], pos[i,1], float(headings[i])  # Extract vehicle pose (x,y) and heading angle
            col = "red" if forced[i] else "dodgerblue"  # Red indicates forced stay; blue indicates normal movement
            body_patches[i].set_facecolor(col); nose_patches[i].set_facecolor(col)  # Color the car based on forced status
            body_patches[i].set_xy(rot_trans(CAR_BODY, x, y, th)); nose_patches[i].set_xy(rot_trans(CAR_NOSE, x, y, th))  # Move/rotate car polygons
            artists += [body_patches[i], nose_patches[i]]  # Add patches so they redraw

            start = 0 if show_full_trails else max(0, f + 1 - int(trail_tail_len))  # Choose full trail or a “tail” window
            trails[i].set_data(d["pos_xy"][start:f+1, i, 0], d["pos_xy"][start:f+1, i, 1])  # Update trail polyline points
            artists.append(trails[i])  # Add trail to redraw list

            if labels: labels[i].set_position((x + 0.35, y + 0.35)); artists.append(labels[i])  # Update and redraw label if enabled

        title_str = f"Try {t+1}/{n_tries} | Step {f}/{d['pos_xy'].shape[0]-1} | mode={RUN_MODE} | vehicles={n_agents} | obstacles={len(d['obstacles'])}"  # Build title string for window+plot
        ax.set_title(title_str); try_counter_text.set_text(f"Try {t+1}/{n_tries}")  # Set axes title and the small try counter text
        try: fig.canvas.manager.set_window_title(title_str)  # Update OS window title if backend supports it
        except Exception: pass  # Ignore backends that don’t expose a window title API

        return artists  # Return artists that should be redrawn for this frame

    anim = FuncAnimation(fig, update, frames=len(timeline)+1, interval=interval_ms, blit=False, repeat=False)  # Create the Matplotlib animation controller
    fig._anim_ref = anim  # Keep a strong reference to prevent garbage-collection stopping the animation
    return anim, fig  # Return both so the caller can display and control the pop-up

anim, fig = animate_all_tries_popup(STORE, VEHICLES, best_per_vehicle, interval_ms=INTERVAL_MS, frame_stride=FRAME_STRIDE, pause_between_tries=PAUSE_BETWEEN_TRIES, show_full_trails=SHOW_FULL_TRAILS, trail_tail_len=TRAIL_TAIL_LEN, show_labels=SHOW_LABELS)  # Build animation and figure
show_popup(fig, anim)  # Display the animation in a pop-up window (blocking until closed)


# %% [markdown]
# ## Clear + rebuild environment (use after changing N_VEHICLES / N_OBSTACLES / SEED)

# %%
# --- Reset / rebuild helpers ---
# call `clear_previous_runs(...)` (execute that function)
clear_previous_runs()
# set a value / configure something
GRID_SIZE, OBSTACLES, VEHICLES = init_environment(GRID_SIZE, N_VEHICLES, N_OBSTACLES, SEED)
# set `MOVES` (configuration/value used later)
MOVES = make_moves(ALLOW_DIAGONALS)
# set a value / configure something
print(f"Environment rebuilt | vehicles={len(VEHICLES)} obstacles={len(OBSTACLES)} seed={SEED}")
# call `print(...)` (execute that function)
print("Now re-run the try runner and the animation cell.")


