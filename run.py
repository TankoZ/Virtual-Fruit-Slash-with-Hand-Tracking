# -*- coding: utf-8 -*-
"""
Virtual Camera with Fruit Slash Game
- Integrates pyvirtualcam for virtual camera output
- Fixed all known errors
- Enhanced game mechanics
"""

import cv2
import numpy as np
import time
import random
import math
import mediapipe as mp
from overlays import OverlayManager
try:
    import pyvirtualcam
    VIRTUAL_CAM_AVAILABLE = True
except ImportError:
    print("pyvirtualcam not available - using regular display only")
    VIRTUAL_CAM_AVAILABLE = False

# MediaPipe setup
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_hands = mp.solutions.hands

def distance(a, b):
    """Calculate Euclidean distance between two points with safety checks"""
    x1, y1 = a
    x2, y2 = b
    dx = (x1 - x2) ** 2  # Fixed: proper squaring
    dy = (y1 - y2) ** 2
    distance_squared = dx + dy
    if distance_squared < 0:  # Should never happen with squares
        return float('inf')
    return int(math.sqrt(distance_squared))

def custom_processing(frame, game_state, hands_tracker, overlay_manager):
    """Process each frame with game logic and computer vision"""
    processed = frame.copy()
    h, w, _ = processed.shape

    def spawn_fruits():
        """Create new fruit at random position"""
        fruit = {
            'color': (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)),
            'curr_position': [random.randint(50, w-50), h-80],  # Stay within frame bounds
            'next_position': [0, 0],
            'spawn_time': time.time()
        }
        game_state['fruits'].append(fruit)

    def fruit_movement(img):
        """Update fruit positions and handle out-of-bounds"""
        fruits_to_remove = []
        current_time = time.time()
        
        for fruit in game_state['fruits']:
            x, y = fruit['curr_position']
            
            # Remove fruits that are too old (5 seconds)
            if current_time - fruit['spawn_time'] > 5:
                fruits_to_remove.append(fruit)
                continue
                
            if y < 20 or x < 0 or x > w:
                game_state['lives'] -= 1
                fruits_to_remove.append(fruit)
            else:
                cv2.circle(img, (int(x), int(y)), game_state['fruit_size'], fruit['color'], -1)
                fruit['next_position'][0] = x + game_state['speed'][0] + random.uniform(-1, 1)  # Add slight randomness
                fruit['next_position'][1] = y - game_state['speed'][1]
                fruit['curr_position'] = fruit['next_position']

        for fruit in fruits_to_remove:
            game_state['fruits'].remove(fruit)

    # Hand tracking and game logic
    if game_state['hands_tracking'] and game_state['game_active']:
        img_rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
        img_rgb.flags.writeable = False
        results = hands_tracker.process(img_rgb)
        img_rgb.flags.writeable = True
        processed = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    processed,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )
                
                # Get index finger tip (landmark 8)
                lm = hand_landmarks.landmark[8]
                index_pos = (int(lm.x * w), int(lm.y * h))
                
                # Visual feedback
                cv2.circle(processed, index_pos, 18, game_state['slash_color'], -1)
                game_state['slash'] = np.append(game_state['slash'], [index_pos], axis=0)
                
                if len(game_state['slash']) > game_state['slash_length']:
                    game_state['slash'] = game_state['slash'][-game_state['slash_length']:]

                # Collision detection
                fruits_to_remove = []
                for fruit in game_state['fruits']:
                    try:
                        d = distance(index_pos, fruit['curr_position'])
                        if d < game_state['fruit_size'] + 15:  # Slightly larger hitbox
                            game_state['score'] += 100
                            game_state['slash_color'] = fruit['color']
                            fruits_to_remove.append(fruit)
                    except:
                        continue
                        
                for fruit in fruits_to_remove:
                    if fruit in game_state['fruits']:
                        game_state['fruits'].remove(fruit)

    # Difficulty scaling
    if game_state['score'] % 1000 == 0 and game_state['score'] != 0:
        game_state['difficulty_level'] = int(game_state['score'] / 1000) + 1
        game_state['spawn_rate'] = min(game_state['difficulty_level'] * 0.8, 10)  # Cap at 10 fruits/sec
        game_state['speed'][1] = min(int(5 * game_state['difficulty_level'] / 2), 15)  # Cap speed

    # Game state updates
    if game_state['lives'] <= 0:
        game_state['game_over'] = True

    if len(game_state['slash']) > 0:
        pts = game_state['slash'].reshape((-1, 1, 2))
        cv2.polylines(processed, [pts], False, game_state['slash_color'], 15, 0)

    # Frame timing and FPS calculation
    game_state['curr_frame'] = time.time()
    game_state['delta_time'] = game_state['curr_frame'] - game_state['prev_frame'] if game_state['prev_frame'] != 0 else 0.001
    fps = int(1 / game_state['delta_time']) if game_state['delta_time'] > 0 else 0

    # Game mechanics
    if game_state['game_active'] and not game_state['game_over']:
        if time.time() > game_state['next_time_to_spawn']:
            spawn_fruits()
            game_state['next_time_to_spawn'] = time.time() + (1 / game_state['spawn_rate'])
        fruit_movement(processed)
    elif game_state['game_over']:
        cv2.putText(processed, "GAME OVER", (int(w * 0.1), int(h * 0.6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 3)
        game_state['fruits'].clear()

    # HUD overlays
    cv2.putText(processed, f"FPS: {fps}", (int(w * 0.82), 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 250, 0), 2)
    cv2.putText(processed, f"Score: {game_state['score']}", (int(w * 0.35), 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 5)
    cv2.putText(processed, f"Level: {game_state['difficulty_level']}", (int(w * 0.01), 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 150), 5)
    cv2.putText(processed, f"Lives: {game_state['lives']}", (200, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    game_state['prev_frame'] = game_state['curr_frame']

    # Control display
    display_text = [
        "Controls:",
        f"Game: {'ON' if game_state['game_active'] else 'OFF'} (G)",
        f"Hand Tracking: {'ON' if game_state['hands_tracking'] else 'OFF'} (T)",
        f"Overlay: {'ON' if overlay_manager.show_overlay else 'OFF'} (O)",
        f"Filter: {'ON' if game_state.get('apply_filter', False) else 'OFF'} (F)",
        "Reset Game: (R)",
        "Quit: (Q)"
    ]

    processed = overlay_manager.plot_stats_to_image(processed, None, display_text, text_color=(0, 255, 0))
    if overlay_manager.show_overlay:
        processed = overlay_manager.process_frame(frame, processed)

    return processed

def main():
    """Main application loop"""
    try:
        # Initialize components
        overlay_manager = OverlayManager()
        width, height, fps = 1280, 720, 30

        # Create windows
        cv2.namedWindow("Virtual Fruit Slash Game", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Virtual Fruit Slash Game", width, height)

        # Camera setup
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("Could not open camera!")
            
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)

        # Virtual camera setup
        if VIRTUAL_CAM_AVAILABLE:
            with pyvirtualcam.Camera(width=width, height=height, fps=fps) as virtual_cam:
                print(f"Using virtual camera: {virtual_cam.device}")
                main_loop(cap, overlay_manager, virtual_cam)
        else:
            main_loop(cap, overlay_manager)

    except Exception as e:
        print(f"Error: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

def main_loop(cap, overlay_manager, virtual_cam=None):
    """Main game loop that can work with or without virtual camera"""
    # Game state initialization
    game_state = {
        'curr_frame': 0,
        'prev_frame': 0,
        'delta_time': 0,
        'next_time_to_spawn': 0,
        'speed': [0, 5],
        'fruit_size': 30,
        'spawn_rate': 1,
        'score': 0,
        'lives': 15,
        'difficulty_level': 1,
        'game_over': False,
        'fruits': [],
        'slash': np.empty((0, 2), dtype=np.int32),
        'slash_color': (255, 255, 255),
        'slash_length': 19,
        'game_active': False,
        'hands_tracking': False,
        'apply_filter': False
    }

    # MediaPipe hands tracker
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    )

    key_counter = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame")
            break
            
        frame = cv2.flip(frame, 1)

        # Apply image processing
        frame = overlay_manager.apply_equalization(frame)
        frame = overlay_manager.apply_linear_transform(frame)
        if game_state['apply_filter']:
            frame = overlay_manager.apply_filter(frame)

        # Process frame with game logic
        processed_frame = custom_processing(frame, game_state, hands, overlay_manager)

        # Display and virtual camera output
        cv2.imshow("Virtual Fruit Slash Game", processed_frame)
        if virtual_cam:
            virtual_cam.send(cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB))

        # Handle keyboard input
        if key_counter <= 0:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('g'):
                game_state['game_active'] = not game_state['game_active']
                key_counter = 10
            elif key == ord('t'):
                game_state['hands_tracking'] = not game_state['hands_tracking']
                key_counter = 10
            elif key == ord('r'):
                game_state.update({
                    'curr_frame': 0,
                    'prev_frame': 0,
                    'delta_time': 0,
                    'next_time_to_spawn': 0,
                    'speed': [0, 5],
                    'fruit_size': 30,
                    'spawn_rate': 1,
                    'score': 0,
                    'lives': 15,
                    'difficulty_level': 1,
                    'game_over': False,
                    'fruits': [],
                    'slash': np.empty((0, 2), dtype=np.int32),
                    'slash_color': (255, 255, 255),
                    'slash_length': 19,
                    'game_active': False,
                    'hands_tracking': False
                })
                key_counter = 10
            elif key == ord('o'):
                overlay_manager.toggle()
                key_counter = 10
            elif key == ord('f'):
                game_state['apply_filter'] = not game_state['apply_filter']
                key_counter = 10
            elif key == ord('q'):
                break
        else:
            key_counter -= 1

if __name__ == "__main__":
    main()