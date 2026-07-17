# ==========================================================
# AI PRUNING ROBOT - VISION SYSTEM V2
# Part 1
# ==========================================================
from tracker import BushTracker
from performance import DetectionScheduler
from ultralytics import YOLO
import cv2
import numpy as np
import time
import math
from collections import deque

# ==========================================================
# CONFIGURATION
# ==========================================================

MODEL_PATH = "BushDetection/YOLOv11_Bush2/weights/best.pt"

# Detection
CONFIDENCE = 0.25
IMG_SIZE = 960

# Camera
CAMERA_INDEX = 0
FRAME_WIDTH = 1920
FRAME_HEIGHT = 1080

# Tracking
SMOOTHING = 0.18

# Contour
MIN_CONTOUR_AREA = 1000

# Colors
GREEN = (0,255,0)
RED = (0,0,255)
BLUE = (255,0,0)
WHITE = (255,255,255)
YELLOW = (0,255,255)

FONT = cv2.FONT_HERSHEY_SIMPLEX

# ==========================================================
# LOAD MODEL
# ==========================================================

print("🚀 Loading YOLO Model...")

model = YOLO(MODEL_PATH)

print("✅ Model Loaded Successfully!")

# ==========================================================
# CAMERA
# ==========================================================

cap = cv2.VideoCapture(CAMERA_INDEX)

cap.set(cv2.CAP_PROP_FRAME_WIDTH,FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT,FRAME_HEIGHT)

if not cap.isOpened():
    print("❌ Camera not detected.")
    exit()

print("📸 Camera Started")

# ==========================================================
# FPS CALCULATOR
# ==========================================================

class FPS:

    def __init__(self):

        self.prev=time.time()
        self.value=0

    def update(self):

        current=time.time()

        fps=1/(current-self.prev)

        self.prev=current

        self.value=0.92*self.value+0.08*fps

        return self.value

fps_counter=FPS()

# ==========================================================
# EXPONENTIAL SMOOTHER
# ==========================================================

class SmoothBox:

    def __init__(self):

        self.previous=None

    def update(self,current):

        current=np.array(current,dtype=np.float32)

        if self.previous is None:

            self.previous=current

        self.previous=(1-SMOOTHING)*self.previous+SMOOTHING*current

        return self.previous.astype(int)

box_smoother=SmoothBox()

# ==========================================================
# KALMAN FILTER
# ==========================================================

kalman=cv2.KalmanFilter(4,2)

kalman.measurementMatrix=np.array([
    [1,0,0,0],
    [0,1,0,0]
],np.float32)

kalman.transitionMatrix=np.array([
    [1,0,1,0],
    [0,1,0,1],
    [0,0,1,0],
    [0,0,0,1]
],np.float32)

kalman.processNoiseCov=np.eye(4,dtype=np.float32)*0.03

# ==========================================================
# HISTORY
# ==========================================================

center_history=deque(maxlen=15)

contour_history=deque(maxlen=5)

# ==========================================================
# VIDEO RECORDING
# ==========================================================

record=False

writer=None

# ==========================================================
# SCREENSHOT COUNTER
# ==========================================================

image_number=0

# ==========================================================
# IMAGE ENHANCEMENT
# ==========================================================

def enhance(frame):

    frame=cv2.bilateralFilter(frame,7,75,75)

    frame=cv2.convertScaleAbs(frame,alpha=1.08,beta=8)

    return frame

# ==========================================================
# CENTER
# ==========================================================

def center(box):

    x1,y1,x2,y2=box

    cx=(x1+x2)//2

    cy=(y1+y2)//2

    return cx,cy

# ==========================================================
# DISTANCE
# ==========================================================

def distance(p1,p2):

    return math.sqrt(

        (p1[0]-p2[0])**2+

        (p1[1]-p2[1])**2

    )

# ==========================================================
# DRAW TEXT
# ==========================================================

def text(img,string,pos,color=GREEN):

    cv2.putText(

        img,

        string,

        pos,

        FONT,

        0.8,

        color,

        2,

        cv2.LINE_AA

    )

# ==========================================================
# HEADER
# ==========================================================

print("="*60)
print("🌳 AI PRUNING ROBOT - VISION SYSTEM V2")
print("="*60)
print("📸 Q - Quit")
print("📷 S - Screenshot")
print("🎥 R - Record")
print("="*60)

# ==========================================================
# MULTI-SCALE DETECTION
# ==========================================================

def detect(frame):

    scales = [960, 768, 640]

    best = None
    best_score = -1

    for size in scales:

        results = model.predict(
            frame,
            imgsz=size,
            conf=CONFIDENCE,
            verbose=False
        )

        if len(results) == 0:
            continue

        boxes = results[0].boxes

        if boxes is None:
            continue

        for box in boxes:

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

            conf = float(box.conf[0])

            area = (x2 - x1) * (y2 - y1)

            score = area * conf

            if score > best_score:

                best_score = score

                best = (
                    int(x1),
                    int(y1),
                    int(x2),
                    int(y2),
                    conf
                )

    return best


# ==========================================================
# ROI EXTRACTION
# ==========================================================

def extract_roi(frame, box):

    x1, y1, x2, y2 = box

    h, w = frame.shape[:2]

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w - 1, x2)
    y2 = min(h - 1, y2)

    roi = frame[y1:y2, x1:x2]

    return roi


# ==========================================================
# MASK CREATION
# ==========================================================

def create_mask(roi):

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    lower = np.array([20, 20, 20])
    upper = np.array([95, 255, 255])

    mask = cv2.inRange(hsv, lower, upper)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (7, 7)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    mask = cv2.GaussianBlur(mask, (7, 7), 0)

    return mask


# ==========================================================
# CONTOUR EXTRACTION
# ==========================================================

def extract_contour(mask):

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    if len(contours) == 0:
        return None

    contour = max(contours, key=cv2.contourArea)

    if cv2.contourArea(contour) < MIN_CONTOUR_AREA:
        return None

    epsilon = 0.001 * cv2.arcLength(
        contour,
        True
    )

    contour = cv2.approxPolyDP(
        contour,
        epsilon,
        True
    )

    return contour


# ==========================================================
# CONTOUR SMOOTHING
# ==========================================================

def smooth_contour(contour):

    contour_history.append(contour)

    if len(contour_history) < 3:
        return contour

    return contour_history[-1]


# ==========================================================
# GLOBAL COORDINATES
# ==========================================================

def convert_global(contour, box):

    x1, y1, _, _ = box

    contour = contour.copy()

    contour[:, :, 0] += x1
    contour[:, :, 1] += y1

    return contour


# ==========================================================
# MEASUREMENTS
# ==========================================================

def measurements(contour):

    area = cv2.contourArea(contour)

    x, y, w, h = cv2.boundingRect(contour)

    M = cv2.moments(contour)

    if M["m00"] != 0:

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

    else:

        cx = x + w // 2
        cy = y + h // 2

    return {

        "area": area,

        "width": w,

        "height": h,

        "center": (cx, cy)

    }


# ==========================================================
# KALMAN TRACKING
# ==========================================================

def track(center):

    measurement = np.array(
        [[np.float32(center[0])],
         [np.float32(center[1])]]
    )

    kalman.correct(measurement)

    prediction = kalman.predict()

    px = int(prediction[0])

    py = int(prediction[1])

    center_history.append((px, py))

    return px, py


# ==========================================================
# DRAW CONTOUR
# ==========================================================

def draw_outline(frame, contour):

    cv2.polylines(

        frame,

        [contour],

        True,

        GREEN,

        3,

        cv2.LINE_AA

    )

    return frame

# ==========================================================
# MAIN LOOP
# ==========================================================

print("\n🚀 Starting Vision V2...\n")

while True:

    ret, frame = cap.read()

    if not ret:
        print("❌ Camera frame not received.")
        break

    # ---------------------------------------
    # Image Enhancement
    # ---------------------------------------

    frame = enhance(frame)

    display = frame.copy()

    # ---------------------------------------
    # FPS
    # ---------------------------------------

    fps = fps_counter.update()

    # ---------------------------------------
    # Detection
    # ---------------------------------------

    detection = detect(frame)

    if detection is not None:

        x1, y1, x2, y2, conf = detection

        # -----------------------------------
        # Smooth Detection
        # -----------------------------------

        x1, y1, x2, y2 = box_smoother.update(
            [x1, y1, x2, y2]
        )

        # -----------------------------------
        # ROI
        # -----------------------------------

        roi = extract_roi(
            frame,
            (x1, y1, x2, y2)
        )

        if roi is not None and roi.size > 0:

            # -------------------------------
            # Create Mask
            # -------------------------------

            mask = create_mask(roi)

            # -------------------------------
            # Contour
            # -------------------------------

            contour = extract_contour(mask)

            if contour is not None:

                contour = smooth_contour(contour)

                contour = convert_global(
                    contour,
                    (x1, y1, x2, y2)
                )

                display = draw_outline(
                    display,
                    contour
                )

                # ----------------------------
                # Measurements
                # ----------------------------

                info = measurements(contour)

                cx, cy = info["center"]

                # ----------------------------
                # Kalman Tracking
                # ----------------------------

                px, py = track((cx, cy))

                # ----------------------------
                # Draw Center
                # ----------------------------

                cv2.circle(
                    display,
                    (px, py),
                    6,
                    RED,
                    -1
                )

                # ----------------------------
                # Tracking History
                # ----------------------------

                for i in range(1, len(center_history)):

                    cv2.line(
                        display,
                        center_history[i - 1],
                        center_history[i],
                        YELLOW,
                        2,
                        cv2.LINE_AA
                    )

                # ----------------------------
                # Information Panel
                # ----------------------------

                cv2.rectangle(
                    display,
                    (15, 15),
                    (370, 250),
                    (35, 35, 35),
                    -1
                )

                text(display,
                     f"🌳 Confidence : {conf*100:.1f}%",
                     (25, 45))

                text(display,
                     f"📐 Width : {info['width']} px",
                     (25, 80))

                text(display,
                     f"📏 Height : {info['height']} px",
                     (25, 115))

                text(display,
                     f"🌿 Area : {int(info['area'])} px",
                     (25, 150))

                text(display,
                     f"🎯 Center : ({px},{py})",
                     (25, 185))

    # ---------------------------------------
    # FPS
    # ---------------------------------------

    text(
        display,
        f"⚡ FPS : {fps:.1f}",
        (25, 285),
        YELLOW
    )

    # ---------------------------------------
    # Controls
    # ---------------------------------------

    cv2.imshow(
        "🌳 AI PRUNING ROBOT - Vision V2",
        display
    )

    key = cv2.waitKey(1) & 0xFF

    # ---------------------------------------
    # Quit
    # ---------------------------------------

    if key == ord("q"):

        break

    # ---------------------------------------
    # Screenshot
    # ---------------------------------------

    if key == ord("s"):

        filename = f"screenshot_{image_number}.png"

        cv2.imwrite(
            filename,
            display
        )

        print(f"📸 Saved {filename}")

        image_number += 1

    # ---------------------------------------
    # Video Recording
    # ---------------------------------------

    if key == ord("r"):

        if not record:

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            writer = cv2.VideoWriter(
                "vision_recording.mp4",
                fourcc,
                30,
                (
                    display.shape[1],
                    display.shape[0]
                )
            )

            record = True

            print("🎥 Recording Started")

        else:

            record = False

            writer.release()

            print("⏹ Recording Stopped")

    # ---------------------------------------
    # Save Recording
    # ---------------------------------------

    if record:

        writer.write(display)

# ==========================================================
# CLEANUP
# ==========================================================

if writer is not None:
    writer.release()

cap.release()

cv2.destroyAllWindows()

print("\n👋 Vision System Closed Successfully.")