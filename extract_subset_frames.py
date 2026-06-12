import cv2
import os
from pathlib import Path
from tqdm import tqdm

videos_dir = Path("data/ucf_crime/videos")
frames_dir = Path("data/ucf_crime/frames")
subset_file = Path("data/ucf_crime/ucfcrime_subset_20.csv")

with open(subset_file, "r") as f:
    lines = [line.strip().split() for line in f if line.strip()]

for row in tqdm(lines, desc="Extracting frames"):
    video_path_rel = row[0] # e.g. Arrest/Arrest001_x264
    video_path = videos_dir / f"{video_path_rel}.mp4"
    if not video_path.exists():
        video_path = videos_dir / f"{video_path_rel}.avi"
        
    out_dir = frames_dir / video_path_rel
    out_dir.mkdir(parents=True, exist_ok=True)
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Could not open {video_path}")
        continue
        
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_file = out_dir / f"{frame_count:06d}.jpg"
        cv2.imwrite(str(frame_file), frame)
        frame_count += 1
    
    cap.release()
print("Frame extraction complete.")
