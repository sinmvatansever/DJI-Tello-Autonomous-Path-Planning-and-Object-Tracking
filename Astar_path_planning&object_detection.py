import matplotlib
matplotlib.use("TkAgg") 
# Sets the backend to TkAgg so that Matplotlib figures can be embedded inside a Tkinter GUI window.

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
# The main module for creating GUI windows and basic widgets (buttons, labels, frames, etc.).
import tkinter as tk 
from tkinter import ttk, messagebox
import math
import time

# Computer Vision Libraries
import cv2 
import numpy as np 

# Tello Library
from djitellopy import Tello

# ----------------------------
# Node, AStarPlanner, check_line_collision, smooth_path, send_tello_path (A* Path Planning)
# ----------------------------

# ref: https://medium.com/@cheedellavamsikishore/robotic-path-planning-a-star-96a2c8f9467d
class Node:
    """Represents a single node in the A* search grid."""
    def __init__(self, x, y, cost, parent_index):
        self.x = x # Node's x-coordinate in the grid
        self.y = y # Node's y-coordinate in the grid
        self.cost = cost # Cost to reach this node from the start node (g)
        self.parent_index = parent_index # Index of parent node for path reconstruction

class AStarPlanner:
    """Implements the A* search algorithm for path planning."""
    def __init__(self, ox, oy, sx, sy, gx, gy, resolution=20, robot_radius=50):
        self.resolution = resolution # Grid resolution in cm
        self.robot_radius = robot_radius # Drone radius in cm (for obstacle padding)

        all_x = ox + [sx, gx] # Combine x-coordinates for grid bounds
        all_y = oy + [sy, gy] # Combine y-coordinates for grid bounds
        
        # Determine the grid boundaries with buffer
        self.min_x = min(all_x) - 100
        self.min_y = min(all_y) - 100
        self.max_x = max(all_x) + 100
        self.max_y = max(all_y) + 100

        # Calculate grid width and height based on resolution
        self.x_width = int((self.max_x - self.min_x) / self.resolution) + 1
        self.y_width = int((self.max_y - self.min_y) / self.resolution) + 1
        # Initialize the obstacle map: False = free, True = obstacle
        self.obstacle_map = [[False for _ in range(self.y_width)] for _ in range(self.x_width)]
        self.calc_obstacle_map(ox, oy)
        self.motion = self.get_motion_model()

    def planning(self, sx, sy, gx, gy):
        """Main A* algorithm for path planning."""
        # Convert start/goal coordinates to grid indices
        start = Node(self.xy2idx(sx, self.min_x), self.xy2idx(sy, self.min_y), 0.0, -1) 
        goal = Node(self.xy2idx(gx, self.min_x), self.xy2idx(gy, self.min_y), 0.0, -1)
        
        # Check if start/goal points are valid
        if not self.verify_node(start):
             raise ValueError(f"Start position ({sx}, {sy}) is invalid or inside obstacle!")
        if not self.verify_node(goal):
             raise ValueError(f"Goal position ({gx}, {gy}) is invalid or inside obstacle!")

        open_set = {self.calc_index(start): start} # Nodes to explore (stores Node objects)
        closed_set = {} # Already explored nodes (stores Node objects)

        while True:
            if not open_set:
                raise ValueError("Open set is empty. Path cannot be found!")
                
            # Select node with minimum cost + heuristic (f = g + h)
            c_id = min(open_set, key=lambda o: open_set[o].cost + self.calc_heuristic(open_set[o], goal))
            current = open_set[c_id]

            # Check if goal is reached
            if current.x == goal.x and current.y == goal.y:
                goal.parent_index = current.parent_index
                goal.cost = current.cost
                break

            # Move current node from open to closed set
            del open_set[c_id]
            closed_set[c_id] = current

            # Expand search to neighboring nodes
            for mx, my, mc in self.motion:
                node = Node(current.x + mx, current.y + my, current.cost + mc, c_id)
                nid = self.calc_index(node)

                # Skip if invalid or already processed
                if not self.verify_node(node) or nid in closed_set:
                    continue
                
                # Update cost or add to open set
                if nid not in open_set or open_set[nid].cost > node.cost:
                    open_set[nid] = node

        rx, ry = self.calc_final_path(goal, closed_set) # Reconstruct path
        return rx, ry
    
    def calc_heuristic(self, n1, n2):
        """Calculate Euclidean distance heuristic (h)."""
        return math.hypot(n1.x - n2.x, n1.y - n2.y)

    def calc_final_path(self, goal, closed):
        """Reconstruct the path from goal to start."""
        rx = [self.idx2xy(goal.x, self.min_x)] 
        ry = [self.idx2xy(goal.y, self.min_y)] 

        parent_index = goal.parent_index
        while parent_index != -1:
            n = closed[parent_index]
            rx.append(self.idx2xy(n.x, self.min_x))
            ry.append(self.idx2xy(n.y, self.min_y))
            parent_index = n.parent_index

        return rx[::-1], ry[::-1] # Return path in start-to-goal order

    def xy2idx(self, pos, minv):
        """Convert position (cm) to grid index."""
        return int((pos - minv) / self.resolution)
    
    def idx2xy(self, idx, minv):
        """Convert grid index to position (cm) at the center of the cell."""
        return idx * self.resolution + minv + self.resolution / 2.0
    
    def calc_index(self, node):
        """Calculate unique index for a node in the grid."""
        return node.y * self.x_width + node.x
    
    def verify_node(self, node):
        """Verify if a node is valid (within bounds and not an obstacle)."""
        if not (0 <= node.x < self.x_width and 0 <= node.y < self.y_width):
            return False # Out of bounds
        return not self.obstacle_map[node.x][node.y] # Check obstacle map
    
    def calc_obstacle_map(self, ox, oy):
        """Calculate the obstacle map based on obstacle coordinates and robot radius."""
        for ix in range(self.x_width):
            x = self.idx2xy(ix, self.min_x)
            for iy in range(self.y_width):
                y = self.idx2xy(iy, self.min_y)
                for (ox_i, oy_i) in zip(ox, oy):
                    # Check if cell center is within robot_radius of any obstacle point
                    if math.hypot(ox_i - x, oy_i - y) <= self.robot_radius:
                        self.obstacle_map[ix][iy] = True
                        break

    @staticmethod
    def get_motion_model():
        """Define possible movements (8 directions) and their costs."""
        return [
            [1, 0, 1], [0, 1, 1], [-1, 0, 1], [0, -1, 1], # Cardinal moves (cost 1)
            [1, 1, math.sqrt(2)], [1, -1, math.sqrt(2)], # Diagonal moves (cost sqrt(2))
            [-1, 1, math.sqrt(2)], [-1, -1, math.sqrt(2)]
        ]

def check_line_collision(self, x1, y1, x2, y2, steps=10):
    """Check if a straight line between two points collides with any obstacles."""
    
    dx = (x2 - x1) / steps
    dy = (y2 - y1) / steps

    for i in range(steps + 1):
        x = x1 + dx * i
        y = y1 + dy * i

        node_x = self.xy2idx(x, self.min_x)
        node_y = self.xy2idx(y, self.min_y)

        # Check bounds
        if not (0 <= node_x < self.x_width and 0 <= node_y < self.y_width):
            return True # Out of bounds is considered collision

        # Check obstacle map
        if self.obstacle_map[node_x][node_y]:
            return True # Collision detected

    return False 

AStarPlanner.check_line_collision = check_line_collision

def smooth_path(rx, ry, planner: AStarPlanner):
    """Shortcut smoothing: reduce unnecessary zigzags in the A* path if a straight line is clear."""
    if len(rx) < 3:
        return rx, ry

    smooth_rx = [rx[0]]
    smooth_ry = [ry[0]]

    current_index = 0
    
    while current_index < len(rx) - 1:
        last_index = len(rx) - 1
        found_shortcut = False
        
        while last_index > current_index + 1:
            # Check for collision between current point and a far future point
            if planner.check_line_collision(rx[current_index], ry[current_index], rx[last_index], ry[last_index], steps=10):
                last_index -= 1 # Collision found, try closer point
            else:
                # Shortcut found, append the far point and set it as the new current point
                smooth_rx.append(rx[last_index])
                smooth_ry.append(ry[last_index])
                current_index = last_index
                found_shortcut = True
                break

        # If no shortcut was found, move to the immediate next point
        if not found_shortcut and current_index < len(rx) - 1:
            current_index += 1
            smooth_rx.append(rx[current_index])
            smooth_ry.append(ry[current_index])

    return smooth_rx, smooth_ry

def send_tello_path(tello: Tello, rx, ry):
    """
    Send the smoothed path to Tello drone as sequence of movement and rotation commands.
    """
    yaw = 0.0 # Initial yaw angle (Tello starts facing forward/positive X)
    MIN_MOVE_CM = 20 # Minimum movement distance to send command

    # 1. Initial Alignment
    if len(rx) > 1:
        dx1 = rx[1] - rx[0]
        dy1 = ry[1] - ry[0]
        
        target_angle = math.degrees(math.atan2(dy1, dx1)) # Angle to the first segment
        turn = target_angle - yaw
        
        # Normalize turn angle to [-180, 180]
        if turn > 180: turn -= 360
        if turn < -180: turn += 360
        
        final_turn_degrees = int(round(abs(turn)))
        
        if final_turn_degrees > 0:
            print(f"ALIGNMENT: Initial turn {final_turn_degrees} degrees ({'cw' if turn > 0 else 'ccw'})")
            if turn > 0:
                tello.rotate_clockwise(final_turn_degrees)
            else:
                tello.rotate_counter_clockwise(final_turn_degrees)
            yaw = target_angle # Update current orientation
        else:
            print("ALIGNMENT: No initial turn needed.")

    # 2. Path Execution
    for i in range(len(rx) - 1):
        dx = rx[i + 1] - rx[i]
        dy = ry[i + 1] - ry[i]
        dist = math.hypot(dx, dy)
        
        if dist < MIN_MOVE_CM: 
            continue # Skip very small movements

        distance_cm = int(round(dist))
        
        # Send forward command
        print(f"SEND: forward {distance_cm}")
        tello.move_forward(distance_cm)
        
        # Rotate to next segment if it exists
        if i < len(rx) - 2:
            dx_next = rx[i + 2] - rx[i + 1]
            dy_next = ry[i + 2] - ry[i + 1]
            next_angle = math.degrees(math.atan2(dy_next, dx_next))

            turn = next_angle - yaw
            
            if turn > 180: turn -= 360
            if turn < -180: turn += 360
            
            turn_degrees = int(round(abs(turn)))
            
            if turn_degrees > 0:
                print(f"SEND: turn {turn_degrees} degrees ({'cw' if turn > 0 else 'ccw'})")
                if turn > 0:
                    tello.rotate_clockwise(turn_degrees)
                else:
                    tello.rotate_counter_clockwise(turn_degrees)
                yaw = next_angle # Update current orientation

# ----------------------------
# Chessboard Vision Tracking Function
# ----------------------------

def task2_tracking_simulation(drone: Tello):
    """
    Starts Tello video stream and attempts to detect a chessboard-like square
    shape for tracking.
    """
    print("\n--- STARTING VIDEO TRACKING ---")
    print("Press 'q' to finish.")

    # Start the Tello video stream
    try:
        drone.streamon()
        time.sleep(1)
    except Exception as e:
        print(f"Streamon error: {e}")
        return

    window_name = "Drone Feed (Robust)"
    cv2.namedWindow(window_name)

    # Tracking state variables
    last_center = None
    missed_frames = 0
    MAX_MISSED_FRAMES = 10 

    while True:
        # Get frame from Tello
        frame = drone.get_frame_read().frame
        if frame is None:
            continue

        # 1. Pre-processing
        h, w, _ = frame.shape
        center_screen = (w // 2, h // 2)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # Canny Edge Detection
        edges = cv2.Canny(blur, 50, 150)

        # Dilate edges to close gaps
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=1)

        # Find all contours
        contours, _ = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        best_cnt = None
        min_dist_to_expected = float('inf')
        found_valid_target = False

        expected_pos = last_center if last_center is not None else center_screen

        for cnt in contours:
            area = cv2.contourArea(cnt)

            # Filter 1: Minimum Area (ignore small noise)
            if area < 1500:
                continue

            # Filter 2: Polygon Approximation (must have 4 corners for a square/rectangle)
            perimeter = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * perimeter, True)

            if len(approx) != 4:
                continue

            # Filter 3: Convexity
            if not cv2.isContourConvex(approx):
                continue

            # Filter 4: Aspect Ratio (must be roughly square/rectangular, 0.5 to 2.0)
            x, y, w_rect, h_rect = cv2.boundingRect(approx)
            aspect_ratio = float(w_rect) / h_rect
            if aspect_ratio < 0.5 or aspect_ratio > 2.0:
                continue

            # Calculate Center of this candidate
            M = cv2.moments(approx)
            if M["m00"] == 0: continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

            # Score: Distance to where we expect the target to be
            dist = np.sqrt((cx - expected_pos[0]) ** 2 + (cy - expected_pos[1]) ** 2)

            # Pick the valid square closest to the expected position
            if dist < min_dist_to_expected:
                min_dist_to_expected = dist
                best_cnt = approx
                found_valid_target = True

        # 2. Visualization & State Update
        if found_valid_target:
            # Update Lock
            M = cv2.moments(best_cnt)
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            last_center = (cx, cy)
            missed_frames = 0
            
            # Draw Green Box and center dot
            cv2.drawContours(frame, [best_cnt], -1, (0, 255, 0), 3)
            cv2.circle(frame, (cx, cy), 8, (0, 0, 255), -1)
            cv2.line(frame, center_screen, (cx, cy), (255, 255, 0), 2)
            cv2.putText(frame, f"LOCKED ({cx},{cy})", (cx, cy - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            # Handle lost tracking
            if last_center is not None:
                missed_frames += 1
                if missed_frames > MAX_MISSED_FRAMES:
                    last_center = None # Lost lock completely
                    cv2.putText(frame, "SEARCHING...", (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                else:
                    # Show where we last saw it (Ghost box)
                    cv2.circle(frame, last_center, 5, (0, 255, 255), -1)
                    cv2.putText(frame, "LOST - PREDICTING", (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow(window_name, frame)
        if cv2.waitKey(30) & 0xFF == ord("q"): # Exit loop on 'q' press
            break

    # Stop video stream
    drone.streamoff()
    cv2.destroyAllWindows()
    print("--- VIDEO TRACKING FINISHED ---")


# ----------------------------
# Tkinter GUI Application
# ----------------------------
class TkinterApp:
    def __init__(self, master):
        self.master = master
        master.title("Tello A* Planner and Visualizer")
        master.geometry("1000x700")
        
        self.tello = None # Tello object instance
        self.path_ready = False # Flag for successful path planning
        self.tello_status_var = tk.StringVar(value="Tello is not connected") 

        # Obstacle coordinates (cm)
        self.obstacles_xy_cm = [(310,-160), (320,-150), (330,-140), (340,-130), (350,-120), (350,-110), (360,-100), 
                               (370,-90), (380,-80), (390,-70), (400,-60), (410,-50), (420,-40), (430,-30), (430,-20), 
                               (440,-10), (450,0), (460,10), (470,20), (480,30), (490,40), (500,50), (510,60), (520,70), 
                               (520,80), (530,90), (540,100), (550,110), (560,120), (570,130), (580,140), (590,150), (600,160), 
                               (600,170), (610,180), (620,190), (630,200), (640,210), (300,200), (310,190), (320,180), (330,170), 
                               (340,160), (350,150), (360,140), (370,130), (380,120), (390,110), (400,100), (410,90), (420,80), 
                               (430,70), (440,60), (450,50), (460,40), (470,30), (480,20)]
        self.ox = [x for x, y in self.obstacles_xy_cm]
        self.oy = [y for x, y in self.obstacles_xy_cm]

        self.rx_smooth = [] # Smoothed path x-coordinates
        self.ry_smooth = [] # Smoothed path y-coordinates

        # Matplotlib figure setup
        self.fig, self.ax = plt.subplots(figsize=(6, 6))
        self.canvas = FigureCanvasTkAgg(self.fig, master=master)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(side=tk.RIGHT, fill=tk.BOTH, expand=1)

        # Input frame setup on the left
        self.input_frame = ttk.Frame(master, padding="10")
        self.input_frame.pack(side=tk.LEFT, fill=tk.Y)

        # Input variables for start and goal coordinates (cm)
        self.sx_var = tk.StringVar(value="0.0")
        self.sy_var = tk.StringVar(value="0.0")
        self.gx_var = tk.StringVar(value="100.0")
        self.gy_var = tk.StringVar(value="250.0")

        self.create_input_fields(self.input_frame)
        self.draw_initial_map()
        
        # Attempt to connect to Tello at startup (after a small delay)
        self.master.after(100, self.connect_tello_at_start)

    def connect_tello_at_start(self):
        """Attempt to connect to Tello drone and update GUI status."""
        self.tello_status_var.set("Connecting to Tello...")
        
        try:
            temp_tello = Tello()
            temp_tello.connect() # Send connection command
            self.tello = temp_tello
            
            # Get and display battery status
            battery = self.tello.get_battery()
            self.tello_status_var.set(f"Connected. Battery: {battery}%")
            self.fly_button.config(state=tk.DISABLED) 
            self.reconnect_button.config(text="Reconnect")
            
        except Exception as e:
            self.tello_status_var.set("Connection Error. Are you connected to Tello Wi-Fi?")
            self.tello = None
            self.fly_button.config(state=tk.DISABLED)
            self.reconnect_button.config(text="Try to Connect")
            print(f"Tello connection error: {e}")

    def create_input_fields(self, frame):
        """Creates all labels, entry fields, and buttons in the GUI frame."""
        # Tello Status Display
        ttk.Label(frame, text="Tello Status:", font=('Arial', 10, 'bold')).grid(row=0, column=0, sticky='w', pady=(5, 0))
        ttk.Label(frame, textvariable=self.tello_status_var, foreground='blue', font=('Arial', 10)).grid(row=0, column=1, sticky='w', pady=(5, 0))
        
        self.reconnect_button = ttk.Button(frame, text="Try to Connect", command=self.connect_tello_at_start)
        self.reconnect_button.grid(row=1, column=0, columnspan=2, pady=(5, 15))
        
        ttk.Separator(frame, orient='horizontal').grid(row=2, column=0, columnspan=2, sticky='ew', pady=10)

        # A* Input Fields
        ttk.Label(frame, text="A* Path Planning Inputs", font=('Arial', 12, 'bold')).grid(row=3, column=0, columnspan=2, pady=10)
        
        ttk.Label(frame, text="Start X (cm):").grid(row=4, column=0, sticky='w', pady=5)
        ttk.Entry(frame, textvariable=self.sx_var, width=10).grid(row=4, column=1, pady=5)
        
        ttk.Label(frame, text="Start Y (cm):").grid(row=5, column=0, sticky='w', pady=5)
        ttk.Entry(frame, textvariable=self.sy_var, width=10).grid(row=5, column=1, pady=5)
        
        ttk.Label(frame, text="Goal X (cm):").grid(row=6, column=0, sticky='w', pady=5)
        ttk.Entry(frame, textvariable=self.gx_var, width=10).grid(row=6, column=1, pady=5)
        
        ttk.Label(frame, text="Goal Y (cm):").grid(row=7, column=0, sticky='w', pady=5)
        ttk.Entry(frame, textvariable=self.gy_var, width=10).grid(row=7, column=1, pady=5)
        
        self.plan_button = ttk.Button(frame, text="1. Plan the path and visualize", command=self.run_planning_and_draw)
        self.plan_button.grid(row=8, column=0, columnspan=2, pady=(20, 10))
        
        # Tello Flight Control Area
        ttk.Separator(frame, orient='horizontal').grid(row=9, column=0, columnspan=2, sticky='ew', pady=10)
        ttk.Label(frame, text="Tello Flight Control", font=('Arial', 12, 'bold')).grid(row=10, column=0, columnspan=2, pady=5)
        
        # Modified button text to reflect the merged task
        self.fly_button = ttk.Button(frame, text="2. Fly TELLO & Start Tracking", command=self.run_tello_flight, state=tk.DISABLED)
        self.fly_button.grid(row=11, column=0, columnspan=2, pady=10)
        
        ttk.Button(frame, text="Emergency Land TELLO", command=self.tello_emergency_land).grid(row=12, column=0, columnspan=2, pady=5)

    def draw_initial_map(self):
        """Draws the obstacles and the start/goal points on the Matplotlib canvas."""
        self.ax.clear()
        self.ax.scatter(self.ox, self.oy, c='k', marker='x', label='Obstacles')
        
        try:
             # Draw start and goal points if valid numbers are entered
             sx = float(self.sx_var.get())
             sy = float(self.sy_var.get())
             gx = float(self.gx_var.get())
             gy = float(self.gy_var.get())
             self.ax.scatter([sx], [sy], c='g', s=100, marker='o', label='Start')
             self.ax.scatter([gx], [gy], c='b', s=100, marker='*', label='Goal')
        except ValueError:
             pass 
        
        self.ax.set_title("A* Planning Area (Obstacles)")
        self.ax.set_xlabel("X Coordinate (cm)")
        self.ax.set_ylabel("Y Coordinate (cm)")
        self.ax.axis("equal") # Ensure equal scaling
        self.ax.grid(True)
        self.ax.legend()
        self.canvas.draw()
        
    def run_planning_and_draw(self):
        """Executes the A* planning algorithm, smooths the path, and draws the result."""
        try:
            # Get and validate input coordinates
            sx = float(self.sx_var.get())
            sy = float(self.sy_var.get())
            gx = float(self.gx_var.get())
            gy = float(self.gy_var.get())
        except ValueError:
            messagebox.showerror("Input Error", "Please enter valid numerical values for all coordinates.")
            return

        try:
            # 1. Plan the raw A* path
            planner = AStarPlanner(self.ox, self.oy, sx, sy, gx, gy, resolution=20, robot_radius=60)
            rx_raw, ry_raw = planner.planning(sx, sy, gx, gy)
            
            # 2. Smooth the path
            self.rx_smooth, self.ry_smooth = smooth_path(rx_raw, ry_raw, planner)
            self.path_ready = True
            
            # 3. Visualization
            self.ax.clear()
            self.ax.scatter(self.ox, self.oy, c='k', marker='x', label='Obstacles')
            self.ax.plot(rx_raw, ry_raw, 'gray', linestyle=':', linewidth=1, label='A* Raw Path')
            self.ax.plot(self.rx_smooth, self.ry_smooth, 'r-', linewidth=3, label='Smoothed Path')
            self.ax.scatter([sx], [sy], c='g', s=100, marker='o', label='Start')
            self.ax.scatter([gx], [gy], c='b', s=100, marker='*', label='Goal')
            
            self.ax.set_title("A* Path Planning Result (with Smoothing)")
            self.ax.set_xlabel("X Coordinate (cm)")
            self.ax.set_ylabel("Y Coordinate (cm)")
            self.ax.axis("equal")
            self.ax.grid(True)
            self.ax.legend()
            self.canvas.draw()
            
            messagebox.showinfo("Success", f"Path successfully found. Number of steps after smoothing: {len(self.rx_smooth)}\nYou can now fly the Tello.")
            
            # Enable the flight button if Tello is connected
            if self.tello:
                self.fly_button.config(state=tk.NORMAL) 

        except ValueError as e:
            messagebox.showerror("Planning Error", f"A* Planning Failed: {e}")
            self.draw_initial_map()
            self.fly_button.config(state=tk.DISABLED)
            self.path_ready = False

    def run_tello_flight(self):
        """Flies the Tello along the planned path and then starts the tracking task WITHOUT landing."""
        if not self.tello:
            messagebox.showwarning("Flight Error", "Tello is not connected. Please try connecting first.")
            return

        if not self.path_ready or not self.rx_smooth:
            messagebox.showwarning("Flight Error", "Please plan a valid path first.")
            return
            
        try:
            self.fly_button.config(state=tk.DISABLED, text="FLIGHT STARTING...")
            
            # Pre-flight battery check
            battery = self.tello.get_battery()
            self.tello_status_var.set(f"✅ Connected. Battery: {battery}%")
            
            if battery < 20:
                messagebox.showwarning("Low Battery", "Battery level is low, flight is cancelled.")
                return 
            
            # 1. Takeoff and Execute A* Path
            print("\n--- TELLO FLIGHT STARTING ---")
            print("SEND: takeoff")
            self.tello.takeoff()
            time.sleep(4) # Stabilization time
            
            send_tello_path(self.tello, self.rx_smooth, self.ry_smooth)
            print("--- A* PATH COMPLETED ---")
            
            # 2. Start Video Tracking Task (Without landing after A*)
            self.tello_status_var.set("FLYING: A* Path Done, Starting Object Tracking...")
            task2_tracking_simulation(self.tello) # Start tracking while airborne
            
        except Exception as e:
            messagebox.showerror("Flight Error", f"An error occurred during Tello flight or tracking: {e}")
            
        finally:
            # 3. Land and Clean Up (This runs after the tracking function finishes or an error occurs)
            print("SEND: land")
            try:
                self.tello.land() # Ensure landing
            except:
                pass 
            
            self.tello.end() # Close Tello connection
            self.tello = None 
            self.connect_tello_at_start() # Attempt to reconnect Tello for next run
            
            self.fly_button.config(state=tk.NORMAL, text="2. Fly TELLO & Start Tracking")
            print("--- TELLO FLIGHT/TRACKING SEQUENCE COMPLETED ---")

    def tello_emergency_land(self):
        """Sends emergency landing command."""
        if self.tello:
            try:
                print("EMERGENCY LANDING COMMAND SENT...")
                self.tello.land()
                self.tello.end()
                self.tello = None
                self.connect_tello_at_start() 
                messagebox.showinfo("Emergency Landing", "Tello has been successfully landed.")
            except Exception as e:
                messagebox.showerror("Error", f"An error occurred while sending the emergency landing command: {e}")
        else:
            messagebox.showwarning("Warning", "Tello is not connected or has not been started.")

# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = TkinterApp(root)
    root.mainloop()