import cv2
import numpy as np
from sklearn.cluster import KMeans

# === Load image ===
image = cv2.imread("uploads/OMR-CTET-SHEET-Sample.jpg")

# Resize for easier ROI selection
scale_percent = 40
width = int(image.shape[1] * scale_percent / 100)
height = int(image.shape[0] * scale_percent / 100)
resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

# === Select ROI ===
roi = cv2.selectROI("Select Answer Region", resized)
cv2.destroyWindow("Select Answer Region")

# Scale ROI back to original image coords
x, y, w, h = roi
x = int(x * (100/scale_percent))
y = int(y * (100/scale_percent))
w = int(w * (100/scale_percent))
h = int(h * (100/scale_percent))

cropped = image[y:y+h, x:x+w]

# === Preprocessing ===
gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
thresh = cv2.adaptiveThreshold(
    gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
    cv2.THRESH_BINARY_INV, 15, 10
)

contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# === Bubble detection ===
bubbles = []
for cnt in contours:
    area = cv2.contourArea(cnt)
    if 200 < area < 2000:  # tweak if needed
        (bx, by, bw, bh) = cv2.boundingRect(cnt)
        bubbles.append((bx, by, bw, bh))

if len(bubbles) == 0:
    print("❌ No bubbles detected! Try adjusting ROI.")
    exit()

# === Fixed sheet parameters ===
num_questions = 150
options_per_question = 4
num_rows = num_questions  # fixed

# === Cluster bubbles into rows ===
ys = np.array([[b[1]] for b in bubbles])

if len(bubbles) < num_rows * options_per_question:
    print(f"⚠️ Not enough bubbles detected. Found {len(bubbles)}, expected ~{num_rows * options_per_question}.")
    num_rows = max(1, len(bubbles) // options_per_question)

kmeans = KMeans(n_clusters=num_rows, n_init=10, random_state=0)
row_labels = kmeans.fit_predict(ys)

rows = [[] for _ in range(num_rows)]
for label, b in zip(row_labels, bubbles):
    rows[label].append(b)

# Sort rows (top-to-bottom), and within each row (left-to-right)
rows = sorted(rows, key=lambda row: np.mean([b[1] for b in row]) if row else 0)
for row in rows:
    row.sort(key=lambda b: b[0])

# === Group bubbles into questions ===
questions = {}
q_num = 1
for row in rows:
    for i in range(0, len(row), options_per_question):
        group = row[i:i+options_per_question]
        if len(group) == options_per_question:
            questions[q_num] = group
            q_num += 1

# === Detect filled answers ===
answers = {}
fill_threshold = 0.5  # relative threshold

for q_num, opts in questions.items():
    fills = []
    for idx, (bx, by, bw, bh) in enumerate(opts):
        roi = thresh[by:by+bh, bx:bx+bw]
        fill = cv2.countNonZero(roi)
        fills.append(fill)

    max_fill = max(fills)
    filled = None
    for idx, fill in enumerate(fills):
        if fill > fill_threshold * max_fill and fill > 10:
            filled = idx

    if filled is not None:
        answers[q_num] = chr(65 + filled)  # A, B, C, D
        # Mark detected filled bubble in BLUE
        bx, by, bw, bh = opts[filled]
        cv2.rectangle(cropped, (bx, by), (bx+bw, by+bh), (255, 0, 0), 2)
        cv2.putText(cropped, f"Q{q_num}:{chr(65+filled)}", (bx, by-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 1)

# === Print results ===
print("✅ Detected Answers:")
for q, ans in answers.items():
    print(f"Q{q}: {ans}")

# === Show output ===
cv2.imshow("Detected Answers", cropped)
cv2.waitKey(0)
cv2.destroyAllWindows()
