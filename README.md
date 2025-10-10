# 🍉 Virtual Fruit Slash with Hand Tracking

**Virtual Fruit Slash** is a **computer vision-powered interactive game** that transforms your webcam into a virtual fruit-slashing playground. Using **OpenCV** for real-time video processing and **MediaPipe** for hand tracking, your index finger becomes a slicing blade to slash fruits on screen. The game includes scoring, difficulty scaling, image processing filters, live overlays, and optional **virtual camera streaming** with `pyvirtualcam`.

---

## ✨ Features

* 🖐️ **Hand Tracking** – Detects index finger tip with **MediaPipe Hands**.
* 🍉 **Fruit Slash Gameplay** – Random fruits spawn; slash them to score.
* 🎯 **Collision Detection** – Slash accuracy determined via Euclidean distance.
* 📈 **Difficulty Scaling** – Faster fruits and higher spawn rates as you score more.
* ❤️ **Lives & Game Over** – Miss fruits to lose lives; game ends at zero.
* 📊 **Overlay System** – Histograms & channel stats (mean, median, mode, entropy, etc.).
* 🎨 **Filters** – Apply edge detection, histogram equalization, or contrast boosts.
* 📹 **Virtual Camera Output** – Stream to Zoom, OBS, Discord via `pyvirtualcam`.

---

## 🎮 Controls

| Key | Action               |
| --- | -------------------- |
| `G` | Start/stop game      |
| `T` | Toggle hand tracking |
| `O` | Show/hide overlay    |
| `F` | Apply/remove filter  |
| `R` | Reset game           |
| `Q` | Quit                 |

---

## 🛠️ Tech Stack

* **Python 3.x**
* [OpenCV](https://opencv.org/) – video capture, rendering, and image processing
* [MediaPipe](https://developers.google.com/mediapipe) – real-time hand tracking
* [PyVirtualCam](https://github.com/letmaik/pyvirtualcam) – virtual camera output (optional)
* [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [scikit-image](https://scikit-image.org/) – numerical + image analysis
* [Matplotlib](https://matplotlib.org/) – real-time histogram plotting

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/TankoZ/Virtual-Fruit-Slash-with-Hand-Tracking.git
cd Virtual-Fruit-Slash-with-Hand-Tracking
```

### 2. Install Dependencies

```bash
pip install opencv-python mediapipe pyvirtualcam matplotlib scipy scikit-image numpy
```

### 3. Run the Game

```bash
python fruit_slash_game.py
```

If `pyvirtualcam` is installed, gameplay will stream into a **virtual camera**. Otherwise, it runs in a standard OpenCV window.

---

## 📂 Project Structure

```
.
├── fruit_slash_game.py   # Main game loop with computer vision + game logic
├── overlays.py           # Overlay manager: histograms, stats, filters
├── README.md             # Project documentation
```

---

## 🎥 Demo
![Virtual Fruit Slash Game - overlay and filter](https://github.com/user-attachments/assets/36cd712c-08de-437f-a398-35e4ccda4c05)
vid 1: Demonstrating Overlay and Filters


![VirtualFruitSlashGame2025-10-1021-43-26-ezgif com-video-cutter](https://github.com/user-attachments/assets/8ba34c6b-1eeb-43ce-a1e9-357b25483b36)
vide 2: Demonstrating the main feature Game

---

## 📖 How It Works

1. **Frame Capture**: Webcam input is processed via OpenCV.
2. **Hand Tracking**: MediaPipe detects hand landmarks, focusing on the index fingertip.
3. **Collision Detection**: Distances between fingertip and fruits determine slashes.
4. **Scoring & Scaling**: Points are awarded for slashes; difficulty increases with score.
5. **Overlays & Filters**: Histogram stats and visual filters can be applied.
6. **Virtual Camera Output**: Frames can be streamed to a virtual webcam using `pyvirtualcam`.

---

## 🧑‍💻 Author

Built by
* HENIL SHAH
* JAANVI DAS
* ANANYA MEHTA

