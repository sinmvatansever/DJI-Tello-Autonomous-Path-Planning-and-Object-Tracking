# DJI-Tello-Autonomous-Path-Planning-and-Object-Tracking
An integrated DJI Tello robotics application featuring grid-based A* path planning, obstacle inflation, collision-aware route smoothing, autonomous flight command generation, Tkinter-based visualization, battery and connection monitoring, emergency landing control, and OpenCV-based real-time rectangular object tracking.


This project presents an autonomous navigation and real-time visual tracking system developed for the DJI Tello drone.

The application uses the A* search algorithm to calculate a collision-free route between user-defined start and destination coordinates. Obstacles are represented on a grid-based environment, with additional safety clearance based on the drone's radius. After the initial route is calculated, a shortcut-based path smoothing method removes unnecessary intermediate points and reduces zigzag movements.

A Tkinter graphical user interface allows the user to:

Connect and reconnect to the DJI Tello drone
Enter start and destination coordinates
Visualize obstacles and the calculated route
Compare the original and smoothed A* paths
Execute the generated flight path
Monitor the drone's battery and connection status
Perform an emergency landing

Once the planned route is completed, the system activates the Tello video stream and uses OpenCV to detect and track rectangular or chessboard-like objects. The tracking algorithm applies grayscale conversion, Gaussian blurring, Canny edge detection, contour analysis, polygon approximation, convexity checking, and aspect-ratio filtering.

To improve tracking stability, the system remembers the last detected target position and prioritizes objects close to the expected location. Temporary detection losses are handled using a missed-frame counter before the system returns to search mode.

Main Technologies
Python
DJI Tello and DJITelloPy
A* Path Planning
OpenCV
NumPy
Tkinter
Matplotlib

The project demonstrates how path-planning algorithms, graphical interfaces, drone control, and computer vision techniques can be integrated into a single autonomous robotics application.
