import cv2
from fer.fer import FER
import numpy as np
import time
from collections import Counter
import matplotlib.pyplot as plt
from deepface import DeepFace

def main():
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    
    # Initialize FER detector with OpenCV face detection for speed
    detector = FER(mtcnn=False)  # Use OpenCV Haar cascades instead of MTCNN for faster detection
    
    print("Starting real-time emotion detection. Press 'q' to quit.")
    
    frame_count = 0
    process_every_n_frames = 10  # Process every 10th frame to reduce lag
    last_emotions = []  # Store last detected emotions
    emotion_counter = Counter()  # Count emotions
    start_time = time.time()
    fps = 0
    age_gender_counter = 0
    update_age_gender_every = 20  # Update age/gender every 20 frames
    
    # Colors for different faces
    colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
    
    # Store last age and gender for each face
    last_ages = {}
    last_genders = {}
    
    # Setup matplotlib for real-time graph
    plt.ion()
    fig, ax = plt.subplots()
    ax.set_title('Real-time Emotion Counts')
    ax.set_xlabel('Emotions')
    ax.set_ylabel('Counts')
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame.")
            break
        
        frame_count += 1
        age_gender_counter += 1
        
        # Calculate FPS
        current_time = time.time()
        if current_time - start_time > 1:
            fps = frame_count / (current_time - start_time)
            frame_count = 0
            start_time = current_time
        
        # Resize frame for faster processing
        small_frame = cv2.resize(frame, (320, 240))
        
        if frame_count % process_every_n_frames == 0:
            # Detect emotions only every few frames
            last_emotions = detector.detect_emotions(small_frame)
            # Update counter
            for emotion_data in last_emotions:
                emotions_dict = emotion_data['emotions']
                dominant_emotion = max(emotions_dict, key=emotions_dict.get)
                emotion_counter[dominant_emotion] += 1
            
            # Update graph
            ax.clear()
            emotions = list(emotion_counter.keys())
            counts = list(emotion_counter.values())
            ax.bar(emotions, counts)
            ax.set_title('Real-time Emotion Counts')
            ax.set_xlabel('Emotions')
            ax.set_ylabel('Counts')
            plt.draw()
            plt.pause(0.01)
        
        # Create blurred background
        blurred_frame = cv2.GaussianBlur(frame, (21, 21), 0)
        
        # Draw rectangles and labels using last detected emotions
        for i, emotion_data in enumerate(last_emotions):
            (x, y, w, h) = emotion_data['box']
            # Scale back to original frame size
            scale_x = frame.shape[1] / 320
            scale_y = frame.shape[0] / 240
            x = int(x * scale_x)
            y = int(y * scale_y)
            w = int(w * scale_x)
            h = int(h * scale_y)
            
            emotions_dict = emotion_data['emotions']
            
            # Get the emotion with highest confidence
            dominant_emotion = max(emotions_dict, key=emotions_dict.get)
            confidence = emotions_dict[dominant_emotion]
            
            # Choose color based on face index
            color = colors[i % len(colors)]
            
            # Age and gender detection using DeepFace
            age = last_ages.get(i, "N/A")
            gender = last_genders.get(i, "N/A")
            if age_gender_counter % update_age_gender_every == 0:
                try:
                    face = frame[y:y+h, x:x+w]
                    if face.size > 0:
                        result = DeepFace.analyze(face, actions=['age', 'gender'], enforce_detection=False, silent=True)
                        age = int(result[0]['age'])
                        gender = result[0]['dominant_gender']
                        last_ages[i] = age
                        last_genders[i] = gender
                except:
                    pass
            
            # Paste face region from original to blurred frame
            blurred_frame[y:y+h, x:x+w] = frame[y:y+h, x:x+w]
            
            # Draw rectangle around face
            cv2.rectangle(blurred_frame, (x, y), (x + w, y + h), color, 2)
            
            # Put text with emotion, confidence, age, gender
            text = f"{dominant_emotion}: {confidence:.2f} | {gender} | {age}"
            cv2.putText(blurred_frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Display FPS
        cv2.putText(blurred_frame, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Display emotion stats
        total = sum(emotion_counter.values())
        if total > 0:
            y_offset = 60
            for emotion, count in emotion_counter.most_common(5):  # Top 5 emotions
                percentage = (count / total) * 100
                stat_text = f"{emotion}: {percentage:.1f}%"
                cv2.putText(blurred_frame, stat_text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                y_offset += 30
        
        # Display the frame
        cv2.imshow('Realtime Emotion Detector', blurred_frame)
        
        # Break loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    plt.close()
    
    # Save stats to file
    with open('emotion_stats.txt', 'w') as f:
        f.write("Emotion Statistics:\n")
        total = sum(emotion_counter.values())
        for emotion, count in emotion_counter.most_common():
            percentage = (count / total) * 100 if total > 0 else 0
            f.write(f"{emotion}: {count} times ({percentage:.1f}%)\n")
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
