# Part 3: Mine Game

BLG453E Computer Vision Homework 3 - Part 3

## Description

Navigate a character through a minefield by detecting facial expressions. When the character approaches a mine, a "shocked" face appears in the bottom-right corner of the screen.

## Features

- **Facial Landmark Detection** to distinguish "shocked" vs "normal" expressions
- Corner and edge detection to track grid positions
- Grid-based pathfinding to avoid mines
- Arrow key simulation using pyautogui

## Requirements

```
opencv-python
numpy
pyautogui
```

Optional (for better facial landmark detection):
```
dlib
```

## Installation

```bash
pip install opencv-python numpy pyautogui

# Optional: Install dlib for better accuracy
pip install dlib
```

## Usage

```bash
python mine_game.py

# Test face detection only
python mine_game.py --test
```

## Controls

The bot simulates keyboard presses:
- Arrow keys - Move character
- Shift - Run faster

## Algorithm

1. Take screenshot using pyautogui
2. Extract face indicator region (bottom-right corner)
3. Detect facial expression using:
   - Eye Aspect Ratio (wider eyes = shocked)
   - Mouth Aspect Ratio (open mouth = shocked)
   - Eyebrow position analysis
4. If shocked expression detected, mark nearby grid as mined
5. Calculate safe direction using pathfinding
6. Move character and repeat

## Expression Detection

The "shocked" expression is detected by analyzing:
- **Eye openness** - Shocked eyes are wider open
- **Mouth openness** - Shocked mouth is open
- **Eyebrow position** - Shocked eyebrows are raised
- **Overall face contrast** - Shocked face has more variation

## Notes

- Run the game executable first, then start the bot
- The bot needs 3 seconds to switch to the game window
- Press Ctrl+C to stop the bot
- The character should reach the end of the map safely
