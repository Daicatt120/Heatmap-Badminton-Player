
import cv2
import numpy as np
import math
from pathlib import Path
from ultralytics import YOLO

# =====================================================
# 1. PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "runs"
    / "train"
    / "yolo26n_from_scratch"
    / "weights"
    / "best.pt"
)
VIDEO_PATH = BASE_DIR / "videos" / "badminton_test2.mp4"

TRACKING_OUTPUT = BASE_DIR / "videos" / "player1_tracking.mp4"
HEATMAP_OUTPUT = BASE_DIR / "videos" / "player1_heatmap.mp4"

# =====================================================
# 2. SETTINGS
# =====================================================

CONFIDENCE = 0.25
MAX_LOST_FRAMES = 60

# Display dimensions (only for windows)
DISPLAY_MAX_WIDTH = 1000
DISPLAY_MAX_HEIGHT = 650

# Badminton half court: physical dimensions stay unchanged.
COURT_WIDTH = 6.10       # Full court width, including doubles side alleys.
COURT_LENGTH = 6.70      # Net to baseline: one half of the full court.
SINGLES_WIDTH = 5.18    # Actual playing width for a singles match.
SINGLES_OFFSET = (COURT_WIDTH - SINGLES_WIDTH) / 2  # 0.46 m each side.

# Use the SAME scale on both axes so the court keeps its real proportions.
SCALE_X = 90
SCALE_Y = 90
MARGIN = 60

COURT_W = int(COURT_WIDTH * SCALE_X + 2 * MARGIN)
COURT_H = int(COURT_LENGTH * SCALE_Y + 2 * MARGIN)

# Heatmap
HEAT_RADIUS = 12
HEAT_INTENSITY = 1.0
GAUSSIAN_SIGMA = 13
HEAT_ALPHA = 0.75

# Estimate ground position from bottom-center of the person box.
FOOT_OFFSET_RATIO = 0.02

# Temporal smoothing of the projected point (higher = follows movement faster).
POSITION_SMOOTHING = 0.90

# Re-identification
MIN_APPEARANCE = 0.25
MIN_REID_SCORE = 0.48

# =====================================================
# 3. CHECK FILES
# =====================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not VIDEO_PATH.exists():
    raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

# =====================================================
# 4. OPEN VIDEO
# =====================================================

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Cannot open video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if fps <= 0:
    fps = 30.0

print(f"Video: {width}x{height}, FPS: {fps}")

# Display scale is independent of processing resolution
DISPLAY_SCALE = min(
    DISPLAY_MAX_WIDTH / width,
    DISPLAY_MAX_HEIGHT / height,
    1.0
)

DISPLAY_WIDTH = int(width * DISPLAY_SCALE)
DISPLAY_HEIGHT = int(height * DISPLAY_SCALE)

# =====================================================
# 5. READ FIRST FRAME
# =====================================================

ret, first_frame = cap.read()

if not ret:
    raise RuntimeError("Cannot read video")

def display_resize(image):
    return cv2.resize(
        image,
        (DISPLAY_WIDTH, DISPLAY_HEIGHT),
        interpolation=cv2.INTER_AREA
    )

# =====================================================
# 6. SELECT PLAYER 1
# =====================================================

print("\nSelect Player 1")

preview = display_resize(first_frame)

roi = cv2.selectROI(
    "Select Player 1",
    preview,
    False
)

cv2.destroyWindow("Select Player 1")

rx, ry, rw, rh = [
    int(v / DISPLAY_SCALE) for v in roi
]

if rw <= 0 or rh <= 0:
    raise RuntimeError("Player selection cancelled")

selected_box = (
    rx, ry, rx + rw, ry + rh
)

# =====================================================
# 7. SELECT FOUR COURT CORNERS
# =====================================================

print("\nSelect the FOUR CORNERS of the NEAR DOUBLES COURT.")

court_points = []

def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(court_points) < 4:
        original_x = int(x / DISPLAY_SCALE)
        original_y = int(y / DISPLAY_SCALE)

        court_points.append((original_x, original_y))

        print(
            f"Point {len(court_points)}:",
            (original_x, original_y)
        )

cv2.namedWindow(
    "Select Near Half Court",
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    "Select Near Half Court",
    DISPLAY_WIDTH,
    DISPLAY_HEIGHT
)

cv2.setMouseCallback(
    "Select Near Half Court",
    mouse_callback
)

instructions = [
    "Select 4 corners of the NEAR DOUBLES COURT:",
    "1. Left DOUBLES sideline at the net",
    "2. Right DOUBLES sideline at the net",
    "3. Right DOUBLES sideline at the baseline",
    "4. Left DOUBLES sideline at the baseline",
    "ENTER: confirm (after 4 points)",
    "R: reset all | BACKSPACE: undo | Q: cancel"
]

confirmed = False

while not confirmed:
    temp = preview.copy()

    for i, line in enumerate(instructions):
        cv2.putText(
            temp,
            line,
            (15, 25 + i * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

    # Draw every selected corner, including point 4.
    display_points = [
        (
            int(point[0] * DISPLAY_SCALE),
            int(point[1] * DISPLAY_SCALE)
        )
        for point in court_points
    ]

    for i, (px, py) in enumerate(display_points):
        cv2.circle(temp, (px, py), 7, (0, 0, 255), -1)
        cv2.putText(
            temp,
            str(i + 1),
            (px + 9, py - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

    # Connect consecutive points while selecting.
    for i in range(1, len(display_points)):
        cv2.line(
            temp,
            display_points[i - 1],
            display_points[i],
            (0, 255, 255),
            2
        )

    # Close the quadrilateral only after all four points are selected.
    if len(display_points) == 4:
        cv2.line(
            temp,
            display_points[3],
            display_points[0],
            (0, 255, 255),
            2
        )
        cv2.putText(
            temp,
            "4 corners selected - press ENTER to confirm",
            (15, DISPLAY_HEIGHT - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

    cv2.imshow("Select Near Half Court", temp)
    key = cv2.waitKey(20) & 0xFF

    if key == ord("q"):
        cap.release()
        cv2.destroyAllWindows()
        raise RuntimeError("Court selection cancelled")

    elif key == ord("r"):
        court_points.clear()
        print("Corner selection reset. Select point 1 again.")

    elif key in (8, 127):  # Backspace/Delete: remove last point
        if court_points:
            removed = court_points.pop()
            print("Removed last point:", removed)

    elif key in (10, 13):  # Enter
        if len(court_points) == 4:
            confirmed = True
        else:
            print(
                f"Please select all 4 corners first "
                f"({len(court_points)}/4 selected)."
            )

cv2.destroyWindow("Select Near Half Court")

# 8. HOMOGRAPHY
# =====================================================

source_points = np.array(
    court_points,
    dtype=np.float32
)

quad_area = abs(cv2.contourArea(source_points))
if quad_area < 10000:
    raise RuntimeError(
        "The selected court area is too small. "
        "Please select the four singles-court corners again."
    )

destination_points = np.array([
    [MARGIN, MARGIN],
    [MARGIN + COURT_WIDTH * SCALE_X, MARGIN],
    [MARGIN + COURT_WIDTH * SCALE_X,
     MARGIN + COURT_LENGTH * SCALE_Y],
    [MARGIN,
     MARGIN + COURT_LENGTH * SCALE_Y]
], dtype=np.float32)


H, _ = cv2.findHomography(
    source_points,
    destination_points
)

if H is None:
    raise RuntimeError("Homography calculation failed")

# Verify that the four clicked corners map to the intended court corners.
projected_corners = cv2.perspectiveTransform(
    source_points.reshape(-1, 1, 2), H
).reshape(-1, 2)
print("\nHomography corner check (expected -> actual):")
for i, (expected, actual) in enumerate(
    zip(destination_points, projected_corners), start=1
):
    error = float(np.linalg.norm(expected - actual))
    print(
        f"Corner {i}: expected={expected.round(1)}, "
        f"actual={actual.round(1)}, error={error:.2f}px"
    )

court_polygon = np.array(
    court_points,
    dtype=np.float32
)

COURT_EDGE_TOLERANCE_PX = 18.0

def inside_court(point):
    # Signed distance: positive inside, negative outside.
    # A small negative tolerance protects near-boundary positions from
    # being rejected when the detector box jitters by a few pixels.
    distance = cv2.pointPolygonTest(
        court_polygon,
        (float(point[0]), float(point[1])),
        True
    )
    return distance >= -COURT_EDGE_TOLERANCE_PX

# H maps the video foot point to the singles playing area inside the full-court drawing.
def transform_position(point):

    p = np.array(
        [[[point[0], point[1]]]],
        dtype=np.float32
    )

    result = cv2.perspectiveTransform(p, H)

    return (
        int(result[0][0][0]),
        int(result[0][0][1])
    )

# =====================================================
# 9. LOAD YOLO MODEL
# =====================================================

model = YOLO(str(MODEL_PATH))

PERSON_CLASS_ID = next(
    (
        k for k, v in model.names.items()
        if v.lower() == "person"
    ),
    None
)

if PERSON_CLASS_ID is None:
    raise RuntimeError("Person class not found")

print("Model loaded successfully!")

# =====================================================
# 10. APPEARANCE RE-ID
# =====================================================

def extract_histogram(frame, box):

    x1, y1, x2, y2 = box

    bw = x2 - x1
    bh = y2 - y1

    crop = frame[
        max(0, y1 + int(bh * 0.10)):
        min(height, y1 + int(bh * 0.60)),
        max(0, x1 + int(bw * 0.20)):
        min(width, x2 - int(bw * 0.20))
    ]

    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2HSV
    )

    hist = cv2.calcHist(
        [hsv],
        [0, 1],
        None,
        [30, 32],
        [0, 180, 0, 256]
    )

    cv2.normalize(
        hist,
        hist,
        0,
        1,
        cv2.NORM_MINMAX
    )

    return hist

# =====================================================
# 11. DRAW HALF COURT
# =====================================================

def court_to_pixel(x, y):

    return (
        int(MARGIN + x * SCALE_X),
        int(MARGIN + y * SCALE_Y)
    )

def draw_half_court():

    image = np.zeros(
        (COURT_H, COURT_W, 3),
        dtype=np.uint8
    )

    image[:] = (35, 110, 55)

    white = (255, 255, 255)
    yellow = (0, 220, 255)

    def line(p1, p2, color=white, thickness=2):
        cv2.line(
            image,
            court_to_pixel(*p1),
            court_to_pixel(*p2),
            color,
            thickness
        )

    # Full standard court width: doubles outer sidelines.
    line((0, 0), (0, COURT_LENGTH))
    line((COURT_WIDTH, 0), (COURT_WIDTH, COURT_LENGTH))

    # Singles sidelines: 0.46 m inside each doubles sideline.
    line(
        (SINGLES_OFFSET, 0),
        (SINGLES_OFFSET, COURT_LENGTH)
    )
    line(
        (SINGLES_OFFSET + SINGLES_WIDTH, 0),
        (SINGLES_OFFSET + SINGLES_WIDTH, COURT_LENGTH)
    )

    # Net at the top edge of this half-court.
    line((0, 0), (COURT_WIDTH, 0), yellow, 3)

    # Short service line (1.98 m from the net).
    line((0, 1.98), (COURT_WIDTH, 1.98))

    # Doubles long-service line (0.76 m inside the baseline).
    # Retained because this is the complete standard court layout.
    line(
        (0, COURT_LENGTH - 0.76),
        (COURT_WIDTH, COURT_LENGTH - 0.76)
    )

    # Baseline.
    line((0, COURT_LENGTH), (COURT_WIDTH, COURT_LENGTH))

    # Center line dividing the service courts.
    line(
        (COURT_WIDTH / 2, 1.98),
        (COURT_WIDTH / 2, COURT_LENGTH)
    )

    return image

court_background = draw_half_court()

# =====================================================
# 12. HEATMAP ACCUMULATION
# =====================================================

heatmap = np.zeros(
    (COURT_H, COURT_W),
    dtype=np.float32
)

def update_heatmap(position):

    x, y = position

    # Keep points within the playable half-court rectangle.
    # The source point has already passed the court-polygon test above.
    x = int(np.clip(x, MARGIN, COURT_W - MARGIN - 1))
    y = int(np.clip(y, MARGIN, COURT_H - MARGIN - 1))

    cv2.circle(
        heatmap,
        (x, y),
        HEAT_RADIUS,
        HEAT_INTENSITY,
        -1
    )

    return (x, y)

def render_heatmap():

    # Smooth accumulated positions
    blurred = cv2.GaussianBlur(
        heatmap,
        (0, 0),
        GAUSSIAN_SIGMA
    )

    maximum = float(np.percentile(blurred, 99.5))

    if maximum <= 0:
        return court_background.copy()

    # Avoid frame-by-frame min-max normalization
    intensity = np.clip(
        blurred / maximum,
        0,
        1
    )

    normalized = (
        intensity * 255
    ).astype(np.uint8)

    colored = cv2.applyColorMap(
        normalized,
        cv2.COLORMAP_TURBO
    )

    # Variable transparency
    alpha = (
        intensity * HEAT_ALPHA
    )[:, :, np.newaxis]

    result = (
        court_background.astype(np.float32)
        * (1 - alpha)
        +
        colored.astype(np.float32)
        * alpha
    )

    return np.clip(
        result,
        0,
        255
    ).astype(np.uint8)

# =====================================================
# 13. VIDEO WRITERS
# =====================================================

TRACKING_OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

tracking_out = cv2.VideoWriter(
    str(TRACKING_OUTPUT),
    fourcc,
    fps,
    (width, height)
)

heatmap_out = cv2.VideoWriter(
    str(HEATMAP_OUTPUT),
    fourcc,
    fps,
    (COURT_W, COURT_H)
)

if not tracking_out.isOpened():
    raise RuntimeError("Cannot create tracking video")

if not heatmap_out.isOpened():
    raise RuntimeError("Cannot create heatmap video")

# =====================================================
# 14. TRACKING FUNCTIONS
# =====================================================

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = (
        max(0, x2-x1) *
        max(0, y2-y1)
    )

    area1 = (
        max(0, box1[2]-box1[0]) *
        max(0, box1[3]-box1[1])
    )

    area2 = (
        max(0, box2[2]-box2[0]) *
        max(0, box2[3]-box2[1])
    )

    return intersection / (
        area1 + area2 - intersection + 1e-6
    )

# =====================================================
# 15. INITIALIZE PLAYER 1
# =====================================================

initial_hist = extract_histogram(
    first_frame,
    selected_box
)

if initial_hist is None:
    raise RuntimeError("Cannot extract Player 1 appearance")

target_hist = initial_hist.copy()

target_track_id = None
last_position = None
smoothed_court_position = None
lost_frames = 0
frame_count = 0

# Keep the tracker running from the actual first frame
results = model.track(
    source=first_frame,
    persist=True,
    tracker="bytetrack.yaml",
    conf=CONFIDENCE,
    classes=[PERSON_CLASS_ID],
    verbose=False
)

def get_detections(result, frame):

    detections = []

    boxes = result.boxes

    if boxes is None or boxes.id is None:
        return detections

    coords = boxes.xyxy.cpu().tolist()
    ids = boxes.id.int().cpu().tolist()
    confs = boxes.conf.cpu().tolist()

    for box, track_id, confidence in zip(
        coords, ids, confs
    ):

        box = tuple(map(int, box))

        x1, y1, x2, y2 = box

        # Estimate the player's ground position: bottom-center of the box.
# A small upward offset avoids placing the marker below the shoes.
        box_height = max(1, y2 - y1)
        foot = (
            (x1 + x2) // 2,
            int(y2 - box_height * FOOT_OFFSET_RATIO)
        )

        detections.append({
            "id": track_id,
            "box": box,
            "foot": foot,
            "confidence": confidence
        })

    return detections

initial_detections = get_detections(
    results[0],
    first_frame
)

best_iou = 0

for d in initial_detections:

    score = calculate_iou(
        selected_box,
        d["box"]
    )

    if score > best_iou:

        best_iou = score
        target_track_id = d["id"]

if target_track_id is None or best_iou < 0.05:
    raise RuntimeError(
        "Could not match selected Player 1. "
        "Try selecting a tighter box around the player."
    )

print("Player 1 ID:", target_track_id)

# =====================================================
# 16. RE-ID SCORE
# =====================================================

def reid_score(frame, detection):

    hist = extract_histogram(
        frame,
        detection["box"]
    )

    if hist is None:
        return -1, -1

    appearance = cv2.compareHist(
        target_hist,
        hist,
        cv2.HISTCMP_CORREL
    )

    appearance = max(0, appearance)

    if last_position is None:
        proximity = 0.5
    else:

        distance = math.dist(
            detection["foot"],
            last_position
        )

        proximity = math.exp(
            -distance / (math.hypot(width, height)*0.15)
        )

    score = (
        0.70 * appearance
        + 0.30 * proximity
    )

    return score, appearance

# =====================================================
# 17. PROCESS FRAME
# =====================================================

def process_frame(frame, result):

    global target_track_id
    global target_hist
    global last_position
    global smoothed_court_position
    global lost_frames

    annotated = frame.copy()

    detections = get_detections(
        result,
        frame
    )

    # Only consider people inside the selected court
    court_detections = [
        d for d in detections
        if inside_court(d["foot"])
    ]

    target = None
    current_court_position = None

    # A. Keep current tracking ID
    for d in court_detections:

        if d["id"] == target_track_id:

            target = d
            break

    # B. Re-identify if ID changes
    if target is None and court_detections:

        best_candidate = None
        best_score = -1

        for d in court_detections:

            score, appearance = reid_score(
                frame,
                d
            )

            if appearance < MIN_APPEARANCE:
                continue

            if score > best_score:

                best_score = score
                best_candidate = d

        if (
            best_candidate is not None
            and best_score >= MIN_REID_SCORE
        ):

            target = best_candidate

            if target_track_id != target["id"]:

                print(
                    "Player ID changed:",
                    target_track_id,
                    "->",
                    target["id"]
                )

            target_track_id = target["id"]

    # C. Update Player 1 only
    if target is not None:

        lost_frames = 0

        x1, y1, x2, y2 = target["box"]

        last_position = target["foot"]

        # Appearance update is deliberately conservative
        new_hist = extract_histogram(
            frame,
            target["box"]
        )

        if new_hist is not None:

            cv2.accumulateWeighted(
                new_hist,
                target_hist,
                0.01
            )

        # Transform the estimated foot point to the top-down court.
        raw_court_position = transform_position(last_position)

        # Light temporal smoothing reduces detector jitter without
        # making the marker lag too far behind the player's movement.
        if smoothed_court_position is None:
            smoothed_court_position = np.array(
                raw_court_position, dtype=np.float32
            )
        else:
            smoothed_court_position = (
                POSITION_SMOOTHING * np.array(
                    raw_court_position, dtype=np.float32
                )
                + (1.0 - POSITION_SMOOTHING) * smoothed_court_position
            )

        court_position = tuple(
            np.round(smoothed_court_position).astype(int)
        )
        court_position = update_heatmap(court_position)
        current_court_position = court_position

        # Draw Player 1 only
        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        cv2.circle(
            annotated,
            last_position,
            7,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            annotated,
            f"PLAYER 1 | ID {target_track_id}",
            (x1, max(30, y1-10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        status = "TRACKING PLAYER 1 | FOOT POINT"

    else:

        lost_frames += 1

        status = "SEARCHING FOR PLAYER 1"

        if lost_frames >= MAX_LOST_FRAMES:

            target_track_id = None

    cv2.putText(
        annotated,
        status,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    heatmap_frame = render_heatmap()

    # Show the current projected foot point so it can be compared
    # directly with the red foot marker in the tracking window.
    if current_court_position is not None:
        cv2.circle(
            heatmap_frame,
            current_court_position,
            7,
            (0, 0, 255),
            -1
        )

    cv2.putText(
        heatmap_frame,
        "PLAYER 1 HEATMAP",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    return annotated, heatmap_frame

# =====================================================
# 18. MAIN LOOP
# =====================================================

print("\nStarting tracking and heatmap...")
print("Press Q to stop.")

try:

    frame = first_frame
    result = results[0]

    while True:

        frame_count += 1

        annotated, heatmap_frame = process_frame(
            frame,
            result
        )

        # Save at processing resolution
        tracking_out.write(annotated)
        heatmap_out.write(heatmap_frame)

        # Display at reduced resolution
        tracking_preview = display_resize(annotated)

        heatmap_preview = cv2.resize(
            heatmap_frame,
            (COURT_W, COURT_H),
            interpolation=cv2.INTER_AREA
        )

        cv2.imshow(
            "Player 1 Tracking",
            tracking_preview
        )

        cv2.imshow(
            "Player 1 Live Heatmap",
            heatmap_preview
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Stopped by user")
            break

        if frame_count % 100 == 0:

            print(
                f"Processed {frame_count}/{total_frames}"
            )

        ret, frame = cap.read()

        if not ret:
            break

        results = model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=CONFIDENCE,
            classes=[PERSON_CLASS_ID],
            verbose=False
        )

        result = results[0]

finally:

    cap.release()
    tracking_out.release()
    heatmap_out.release()
    cv2.destroyAllWindows()

print("\nProcessing completed!")
print("Frames:", frame_count)
print("Tracking video:", TRACKING_OUTPUT)
print("Heatmap video:", HEATMAP_OUTPUT)
