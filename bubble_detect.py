import cv2
import numpy as np

# Load image
image = cv2.imread("uploads/OMR-CTET-SHEET-Sample.jpg")

# Resize main window for easy marking
scale_percent = 40
width = int(image.shape[1] * scale_percent / 100)
height = int(image.shape[0] * scale_percent / 100)
dim = (width, height)
resized = cv2.resize(image, dim, interpolation=cv2.INTER_AREA)

roi = cv2.selectROI("Select Answer Region", resized)
cv2.destroyWindow("Select Answer Region")

# Scale ROI back to original coordinates
x, y, w, h = roi
x = int(x * (100/scale_percent))
y = int(y * (100/scale_percent))
w = int(w * (100/scale_percent))
h = int(h * (100/scale_percent))

cropped = image[y:y+h, x:x+w]

if cropped is None or cropped.size == 0:
    print("❌ Error: Cropped region is empty!")
    exit()

# Show cropped region to confirm
cv2.imshow("Cropped Region", cropped)
cv2.waitKey(0)

# Convert to grayscale
gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)

# Adaptive thresholding for better results
thresh = cv2.adaptiveThreshold(
    gray, 255,
    cv2.ADAPTIVE_THRESH_MEAN_C,
    cv2.THRESH_BINARY_INV, 15, 10
)

# Find contours
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

bubble_count = 0
for cnt in contours:
    area = cv2.contourArea(cnt)
    if 200 < area < 2000:  # Adjust depending on bubble size
        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        if 10 < radius < 40:  # filter by radius
            bubble_count += 1
            cv2.circle(cropped, (int(cx), int(cy)), int(radius), (0, 255, 0), 2)

print("✅ Bubble count:", bubble_count)

cv2.imshow("Detected Bubbles", cropped)
cv2.waitKey(0)
cv2.destroyAllWindows()
