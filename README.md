# Realtime Emotion Detector (Webcam)

A comprehensive real-time emotion detection system using computer vision and machine learning. This project detects faces, recognizes emotions, estimates age and gender, and provides visual effects and statistics - perfect for CV/AI portfolio demonstrations.

## Features

### Core Features
- **Real-time Face Detection**: Uses OpenCV Haar cascades for fast and accurate face detection
- **Emotion Recognition**: Detects 7 emotions (happy, sad, angry, surprise, fear, disgust, neutral) with confidence scores
- **Age & Gender Estimation**: Estimates age range and gender using deep learning models
- **Multi-Face Support**: Handles multiple faces simultaneously with different colored bounding boxes

### Advanced Features
- **Background Blur Effect**: Applies Gaussian blur to background while keeping faces sharp
- **Real-time Statistics**: Displays emotion percentages and counts on-screen
- **FPS Monitoring**: Shows current frames per second for performance tracking
- **Live Emotion Graph**: Interactive matplotlib graph showing emotion distribution over time
- **Optimized Performance**: Processes frames selectively to maintain smooth 30+ FPS on modern hardware

### Visual Enhancements
- Color-coded bounding boxes for different faces
- Confidence scores for each emotion detection
- Age and gender labels
- Emotion-based statistics overlay

## Requirements

- **Hardware**: Webcam (built-in or external)
- **Software**: 
  - Python 3.8+
  - macOS/Windows/Linux
- **Libraries**: OpenCV, FER, DeepFace, TensorFlow, Matplotlib

## Installation

### 1. Clone or Download the Project
```bash
# If using git
git clone <repository-url>
cd "Realtime Emotion Detector (Webcam)"
```

### 2. Create Virtual Environment
```bash
python3 -m venv venv
```

### 3. Activate Virtual Environment
```bash
# On macOS/Linux
source venv/bin/activate

# On Windows
venv\Scripts\activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

This will install:
- `opencv-python`: Computer vision library
- `fer`: Facial Expression Recognition
- `deepface`: Age and gender detection
- `matplotlib`: Real-time graphing
- `numpy`: Numerical computations

## Usage

### Basic Run
```bash
python main.py
```

### What Happens When You Run
1. **Initialization**: The system loads face detection and emotion recognition models
2. **Camera Access**: Opens webcam feed (may request camera permissions)
3. **Processing Loop**:
   - Captures frames from webcam
   - Detects faces using optimized Haar cascades
   - Recognizes emotions using FER library
   - Estimates age/gender using DeepFace (updates periodically)
   - Applies background blur effect
   - Displays statistics and FPS
   - Updates live emotion graph

### Controls
- **Quit Application**: Press `q` key
- **Window Management**: 
  - Main window: Real-time video with detections
  - Graph window: Matplotlib emotion distribution

### Output Files
- `emotion_stats.txt`: Saved emotion statistics when program exits

## Configuration

### Performance Tuning
Edit `main.py` to adjust performance:

```python
process_every_n_frames = 10  # Increase for better performance (less frequent detection)
update_age_gender_every = 20  # Increase for faster age/gender updates
```

### Visual Settings
```python
colors = [(0, 255, 0), (255, 0, 0), ...]  # Change bounding box colors
blur_kernel = (21, 21)  # Adjust background blur intensity
```

## Technical Details

### Architecture
- **Face Detection**: OpenCV Haar cascades (fast, lightweight)
- **Emotion Recognition**: FER library with pre-trained CNN models
- **Age/Gender**: DeepFace with RetinaFace and VGG-Face models
- **Performance Optimization**: 
  - Frame subsampling (process every N frames)
  - Image resizing for faster inference
  - Selective updates for heavy operations

### Model Details
- **Emotion Model**: Trained on FER2013 dataset, 7 emotion classes
- **Age Model**: Estimates age in ranges (0-100+)
- **Gender Model**: Binary classification (Male/Female)

### Performance Metrics
- **Target FPS**: 30+ FPS on modern hardware
- **Processing Latency**: <100ms per frame (optimized)
- **Memory Usage**: ~500MB (including TensorFlow models)

## Troubleshooting

### Common Issues

**Camera Not Detected**
- Ensure webcam is connected and not used by other applications
- Check camera permissions in system settings

**Low FPS/Sluggish Performance**
- Increase `process_every_n_frames` value
- Reduce frame resize dimensions
- Close other applications using GPU/CPU

**Import Errors**
- Ensure virtual environment is activated
- Reinstall dependencies: `pip install -r requirements.txt`

**DeepFace Model Download Issues**
- Ensure stable internet connection for first run
- Models are cached after first download

**Matplotlib Window Issues**
- On macOS, may need to install additional backends
- Can disable graph by commenting out matplotlib code

### Optimization Tips
- For better performance on low-end hardware:
  - Set `process_every_n_frames = 15`
  - Set `update_age_gender_every = 30`
  - Reduce blur kernel size

## Project Structure

```
Realtime Emotion Detector (Webcam)/
├── main.py                 # Main application script
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── emotion_stats.txt      # Generated statistics (after run)
├── models/                # Directory for models (if needed)
└── venv/                  # Virtual environment (created during setup)
```

## Future Enhancements

- [ ] Audio emotion feedback
- [ ] Emotion-based music playback
- [ ] Video recording with annotations
- [ ] Web interface using Flask
- [ ] Mobile app version
- [ ] Custom model training support

## Contributing

Feel free to fork and improve! This project demonstrates:
- Computer Vision techniques
- Real-time processing optimization
- Machine Learning model integration
- GUI development with OpenCV
- Performance monitoring and optimization

## License

This project is open-source. Use for educational and portfolio purposes.

---

**Built with**: Python, OpenCV, TensorFlow, FER, DeepFace
**Platform**: Cross-platform (macOS, Windows, Linux)
**Status**: Production-ready for demonstrations
