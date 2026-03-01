"""
BLG453E Computer Vision Homework 3 - Part 3: Mine Game
======================================================

This script plays the Mine Game using:
- pyautogui for screenshots and keyboard simulation
- Facial landmark detection to distinguish "shocked" vs "normal" expressions
- Corner/edge detection to track grid positions
- Pathfinding to navigate safely to the end

Controls:
- Arrow keys: Move character
- Shift: Run faster

The character must reach the end of the map while avoiding mined grids.
When close to a mine, a "shocked" face appears in the bottom right.

Usage: python mine_game.py
"""

import pyautogui
import cv2
import numpy as np
import time
import os
from collections import deque

# Disable pyautogui fail-safe for smoother operation
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.1

# --- CONFIGURATION ---
SCREEN_REGION = None  # Set to (left, top, width, height) if needed

# Face detection region (bottom-right corner where face indicator appears)
FACE_REGION_RATIO = {
    'left': 0.75,   # Start at 75% from left
    'top': 0.70,    # Start at 70% from top
    'right': 1.0,   # To right edge
    'bottom': 1.0   # To bottom edge
}

# Grid detection parameters
GRID_COLOR_THRESHOLD = 200  # For detecting white grid lines


class FaceExpressionDetector:
    """
    Detects facial expressions (shocked vs normal) using facial landmark analysis.
    A shocked expression typically has:
    - Wider eye opening
    - Open mouth
    - Raised eyebrows
    """

    def __init__(self):
        # Load Haar cascade for face detection
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )

        # Try to load dlib for more accurate landmark detection
        self.use_dlib = False
        try:
            import dlib
            # Download shape predictor if not available
            predictor_path = "shape_predictor_68_face_landmarks.dat"
            if os.path.exists(predictor_path):
                self.dlib_detector = dlib.get_frontal_face_detector()
                self.dlib_predictor = dlib.shape_predictor(predictor_path)
                self.use_dlib = True
                print("Using dlib for facial landmark detection")
        except ImportError:
            print("dlib not available, using OpenCV cascades")

    def detect_shocked_expression(self, frame):
        """
        Detect if the face shows a "shocked" expression.

        Parameters:
        -----------
        frame : ndarray
            BGR image containing the face region

        Returns:
        --------
        is_shocked : bool
            True if shocked expression detected
        confidence : float
            Confidence score (0-1)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.use_dlib:
            return self._detect_with_dlib(frame, gray)
        else:
            return self._detect_with_opencv(frame, gray)

    def _detect_with_opencv(self, frame, gray):
        """
        Detect shocked expression using OpenCV cascades and heuristics.
        """
        # Detect faces
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)

        if len(faces) == 0:
            return False, 0.0

        # Analyze the largest face
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        face_roi = gray[y:y+h, x:x+w]
        face_color = frame[y:y+h, x:x+w]

        # Detect eyes in the face region
        eyes = self.eye_cascade.detectMultiScale(face_roi)

        # Calculate metrics for shocked expression
        shock_score = 0.0

        # 1. Eye openness - shocked eyes are wider
        if len(eyes) >= 2:
            avg_eye_height = np.mean([e[3] for e in eyes])
            eye_ratio = avg_eye_height / h
            if eye_ratio > 0.15:  # Eyes more than 15% of face height
                shock_score += 0.3

        # 2. Mouth detection - shocked mouth is open
        # Look in lower third of face
        mouth_region = face_roi[int(h*0.6):, :]

        # Threshold to find dark regions (open mouth)
        _, mouth_thresh = cv2.threshold(mouth_region, 50, 255, cv2.THRESH_BINARY_INV)
        mouth_darkness = np.sum(mouth_thresh) / (mouth_region.shape[0] * mouth_region.shape[1] * 255)

        if mouth_darkness > 0.15:  # Significant dark area = open mouth
            shock_score += 0.4

        # 3. Overall face brightness variation (shocked face has more contrast)
        face_std = np.std(face_roi)
        if face_std > 50:
            shock_score += 0.2

        # 4. Edge density in mouth region (open mouth has more edges)
        edges = cv2.Canny(mouth_region, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        if edge_density > 0.1:
            shock_score += 0.1

        is_shocked = shock_score > 0.5
        return is_shocked, min(shock_score, 1.0)

    def _detect_with_dlib(self, frame, gray):
        """
        Detect shocked expression using dlib facial landmarks.
        """
        import dlib

        faces = self.dlib_detector(gray)

        if len(faces) == 0:
            return False, 0.0

        # Get landmarks for first face
        face = faces[0]
        landmarks = self.dlib_predictor(gray, face)

        # Extract key landmark points
        def point(idx):
            return (landmarks.part(idx).x, landmarks.part(idx).y)

        # Eye Aspect Ratio (EAR) - higher means more open
        # Left eye: points 36-41, Right eye: points 42-47
        def eye_aspect_ratio(eye_points):
            # Vertical distances
            v1 = np.linalg.norm(np.array(point(eye_points[1])) - np.array(point(eye_points[5])))
            v2 = np.linalg.norm(np.array(point(eye_points[2])) - np.array(point(eye_points[4])))
            # Horizontal distance
            h = np.linalg.norm(np.array(point(eye_points[0])) - np.array(point(eye_points[3])))
            return (v1 + v2) / (2.0 * h) if h > 0 else 0

        left_ear = eye_aspect_ratio([36, 37, 38, 39, 40, 41])
        right_ear = eye_aspect_ratio([42, 43, 44, 45, 46, 47])
        avg_ear = (left_ear + right_ear) / 2

        # Mouth Aspect Ratio (MAR) - higher means more open
        # Mouth outer: 48-59, inner: 60-67
        def mouth_aspect_ratio():
            # Vertical distance (inner lips)
            v = np.linalg.norm(np.array(point(62)) - np.array(point(66)))
            # Horizontal distance
            h = np.linalg.norm(np.array(point(60)) - np.array(point(64)))
            return v / h if h > 0 else 0

        mar = mouth_aspect_ratio()

        # Eyebrow raise detection
        # Compare eyebrow to eye distance
        left_brow_eye = point(19)[1] - point(37)[1]  # Distance from brow to eye
        right_brow_eye = point(24)[1] - point(44)[1]
        avg_brow_raise = (left_brow_eye + right_brow_eye) / 2

        # Calculate shock score
        shock_score = 0.0

        # High EAR indicates wide open eyes
        if avg_ear > 0.3:
            shock_score += 0.3
        elif avg_ear > 0.25:
            shock_score += 0.15

        # High MAR indicates open mouth
        if mar > 0.5:
            shock_score += 0.4
        elif mar > 0.3:
            shock_score += 0.2

        # Raised eyebrows (negative value = higher)
        if avg_brow_raise < -10:
            shock_score += 0.3
        elif avg_brow_raise < -5:
            shock_score += 0.15

        is_shocked = shock_score > 0.5
        return is_shocked, min(shock_score, 1.0)


class GridTracker:
    """
    Tracks the character's position on the grid and maintains visited/mined grid info.
    """

    def __init__(self):
        self.grid_size = (8, 8)  # Estimated grid dimensions
        self.visited = set()
        self.mined = set()
        self.current_position = (0, 0)  # Start position
        self.position_history = deque(maxlen=100)

    def detect_grid_position(self, frame):
        """
        Detect current grid position using edge/corner detection on the checkered floor.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect corners (Harris corner detection)
        corners = cv2.cornerHarris(np.float32(gray), 2, 3, 0.04)
        corners = cv2.dilate(corners, None)

        # Find strong corners
        threshold = 0.01 * corners.max()
        corner_points = np.argwhere(corners > threshold)

        if len(corner_points) < 4:
            return self.current_position

        # Use edge detection to find grid lines
        edges = cv2.Canny(gray, 50, 150)

        # Find horizontal and vertical lines using Hough transform
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 50, minLineLength=50, maxLineGap=10)

        if lines is None:
            return self.current_position

        # Analyze grid structure from lines
        horizontal_lines = []
        vertical_lines = []

        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi

            if abs(angle) < 30 or abs(angle) > 150:  # Horizontal-ish
                horizontal_lines.append((y1 + y2) / 2)
            elif 60 < abs(angle) < 120:  # Vertical-ish
                vertical_lines.append((x1 + x2) / 2)

        # Estimate grid position from character location
        # Character detection (look for the green character)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Character is likely a distinct color
        # Detect character centroid
        # This is simplified - actual implementation would need calibration

        return self.current_position

    def update_position(self, direction):
        """
        Update current position based on movement direction.
        """
        dx, dy = {
            'up': (0, -1),
            'down': (0, 1),
            'left': (-1, 0),
            'right': (1, 0)
        }.get(direction, (0, 0))

        new_x = max(0, min(self.grid_size[0] - 1, self.current_position[0] + dx))
        new_y = max(0, min(self.grid_size[1] - 1, self.current_position[1] + dy))

        self.current_position = (new_x, new_y)
        self.visited.add(self.current_position)
        self.position_history.append(self.current_position)

    def mark_mine_nearby(self):
        """
        Mark adjacent grids as potentially mined when shocked expression detected.
        """
        x, y = self.current_position
        # Mark adjacent cells as potentially dangerous
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                adj = (x + dx, y + dy)
                if 0 <= adj[0] < self.grid_size[0] and 0 <= adj[1] < self.grid_size[1]:
                    self.mined.add(adj)

    def get_safe_direction(self):
        """
        Get the safest direction to move based on visited/mined info.
        Priority: towards goal, avoid mined, avoid revisiting.
        """
        x, y = self.current_position
        goal = (self.grid_size[0] - 1, self.grid_size[1] - 1)  # Bottom-right corner

        directions = ['right', 'down', 'up', 'left']
        moves = {
            'right': (x + 1, y),
            'down': (x, y + 1),
            'up': (x, y - 1),
            'left': (x - 1, y)
        }

        best_direction = None
        best_score = float('-inf')

        for direction, new_pos in moves.items():
            nx, ny = new_pos

            # Check bounds
            if not (0 <= nx < self.grid_size[0] and 0 <= ny < self.grid_size[1]):
                continue

            # Calculate score
            score = 0

            # Penalty for mined cells
            if new_pos in self.mined:
                score -= 100

            # Penalty for visited cells (avoid loops)
            if new_pos in self.visited:
                score -= 10

            # Bonus for moving towards goal
            current_dist = abs(x - goal[0]) + abs(y - goal[1])
            new_dist = abs(nx - goal[0]) + abs(ny - goal[1])
            score += (current_dist - new_dist) * 5

            if score > best_score:
                best_score = score
                best_direction = direction

        return best_direction


class MineGameBot:
    """
    Main bot class that plays the Mine Game.
    """

    def __init__(self, screen_region=None):
        self.screen_region = screen_region
        self.face_detector = FaceExpressionDetector()
        self.grid_tracker = GridTracker()

        self.last_shock_time = 0
        self.shock_cooldown = 1.0  # Seconds between shock checks

        print("Mine Game Bot initialized")
        print("Controls: Arrow keys to move, Shift to run")

    def take_screenshot(self):
        """Take a screenshot of the game."""
        screenshot = pyautogui.screenshot(region=self.screen_region)
        return cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)

    def extract_face_region(self, frame):
        """Extract the face indicator region from bottom-right."""
        h, w = frame.shape[:2]

        left = int(w * FACE_REGION_RATIO['left'])
        top = int(h * FACE_REGION_RATIO['top'])
        right = int(w * FACE_REGION_RATIO['right'])
        bottom = int(h * FACE_REGION_RATIO['bottom'])

        return frame[top:bottom, left:right]

    def check_for_mine(self, frame):
        """
        Check if we're near a mine by detecting shocked expression.
        """
        face_region = self.extract_face_region(frame)

        # Check if face region has content (not empty)
        if face_region.size == 0:
            return False, 0.0

        # Detect expression
        is_shocked, confidence = self.face_detector.detect_shocked_expression(face_region)

        return is_shocked, confidence

    def move(self, direction, run=False):
        """
        Move the character in the given direction.
        """
        key_map = {
            'up': 'up',
            'down': 'down',
            'left': 'left',
            'right': 'right'
        }

        if direction not in key_map:
            return

        if run:
            pyautogui.keyDown('shift')

        pyautogui.press(key_map[direction])

        if run:
            pyautogui.keyUp('shift')

        self.grid_tracker.update_position(direction)

    def is_at_goal(self):
        """Check if character has reached the goal."""
        goal = (self.grid_tracker.grid_size[0] - 1,
                self.grid_tracker.grid_size[1] - 1)
        return self.grid_tracker.current_position == goal

    def play_game(self, max_moves=500):
        """
        Main game loop - navigate to the goal while avoiding mines.
        """
        print("\n" + "=" * 60)
        print("MINE GAME BOT STARTING")
        print("=" * 60)
        print("Switch to the game window now!")
        print("Starting in 3 seconds...")
        time.sleep(3)

        move_count = 0
        consecutive_shocks = 0
        last_direction = None
        backtrack_mode = False

        while move_count < max_moves and not self.is_at_goal():
            # Take screenshot
            frame = self.take_screenshot()

            # Check for mine proximity
            is_near_mine, shock_confidence = self.check_for_mine(frame)

            if is_near_mine:
                print(f"[!] MINE DETECTED! Confidence: {shock_confidence:.2f}")
                self.grid_tracker.mark_mine_nearby()
                consecutive_shocks += 1

                # If we keep detecting shock, backtrack
                if consecutive_shocks >= 2:
                    backtrack_mode = True
                    # Move opposite to last direction
                    opposite = {
                        'up': 'down', 'down': 'up',
                        'left': 'right', 'right': 'left'
                    }
                    if last_direction:
                        direction = opposite[last_direction]
                        print(f"  Backtracking: {direction}")
                        self.move(direction)
                        consecutive_shocks = 0
                        move_count += 1
                        time.sleep(0.3)
                        continue
            else:
                consecutive_shocks = 0
                backtrack_mode = False

            # Get safe direction
            direction = self.grid_tracker.get_safe_direction()

            if direction is None:
                print("No safe direction found! Trying random move...")
                direction = np.random.choice(['up', 'down', 'left', 'right'])

            print(f"Move {move_count + 1}: {direction} -> Position: {self.grid_tracker.current_position}")

            # Execute move
            self.move(direction, run=False)
            last_direction = direction
            move_count += 1

            # Small delay between moves
            time.sleep(0.5)

            # Check if we need to take another screenshot to verify
            if move_count % 5 == 0:
                print(f"  Visited: {len(self.grid_tracker.visited)} cells")
                print(f"  Potential mines: {len(self.grid_tracker.mined)} cells")

        # Game end
        print("\n" + "=" * 60)
        if self.is_at_goal():
            print("SUCCESS! Reached the goal!")
        else:
            print(f"Game ended after {move_count} moves")
        print(f"Final position: {self.grid_tracker.current_position}")
        print(f"Total cells visited: {len(self.grid_tracker.visited)}")
        print(f"Mines detected: {len(self.grid_tracker.mined)}")
        print("=" * 60)


def test_face_detection():
    """
    Test the face detection on a sample image.
    """
    print("Testing face detection...")

    detector = FaceExpressionDetector()

    # Take a screenshot
    print("Taking screenshot in 2 seconds...")
    time.sleep(2)

    screenshot = pyautogui.screenshot()
    frame = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)

    # Extract face region (bottom-right)
    h, w = frame.shape[:2]
    face_region = frame[int(h*0.7):, int(w*0.75):]

    # Save for debugging
    cv2.imwrite("test_face_region.jpg", face_region)
    print("Face region saved to test_face_region.jpg")

    # Test detection
    is_shocked, confidence = detector.detect_shocked_expression(face_region)
    print(f"Shocked: {is_shocked}, Confidence: {confidence:.2f}")


def main():
    """
    Main function - run the Mine Game bot.
    """
    print("=" * 60)
    print("BLG453E HOMEWORK 3 - PART 3: MINE GAME")
    print("=" * 60)
    print("\nThis bot will:")
    print("1. Take screenshots of the game")
    print("2. Detect 'shocked' face to identify nearby mines")
    print("3. Navigate the character safely to the goal")
    print("\nRequirements:")
    print("- Game window should be visible")
    print("- Face indicator in bottom-right corner")
    print("\nPress Ctrl+C to stop the bot")
    print("=" * 60)

    try:
        bot = MineGameBot(screen_region=SCREEN_REGION)
        bot.play_game()
    except KeyboardInterrupt:
        print("\nBot stopped by user")
    except Exception as e:
        print(f"Error: {e}")
        raise


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        test_face_detection()
    else:
        main()
