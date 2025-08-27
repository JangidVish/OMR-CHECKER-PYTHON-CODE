import cv2
import numpy as np
from flask import Flask, request, jsonify
from imutils import contours  # pip install imutils
import imutils
import os

app = Flask(__name__)

# Mapping options: 0->A, 1->B, 2->C, 3->D
OPTION_MAP = {0: 'A', 1: 'B', 2: 'C', 3: 'D'}

# --- TUNABLE PARAMETERS ---
NUM_QUESTIONS = 150
OPTIONS_PER_QUESTION = 4
WARPED_WIDTH = 1700  # standardize width for consistent measurements
MIN_BUBBLE_AREA = 600    # minimum bubble area after warp (tune if needed)
MAX_BUBBLE_AREA = 8000   # maximum bubble area (exclude large blobs)
MIN_ASPECT_RATIO = 0.7
MAX_ASPECT_RATIO = 1.3
MIN_FILL_RATIO = 0.30    # fraction of contour area that must be filled to count
ROW_TOLERANCE_RATIO = 0.035  # tolerance relative to warped height when grouping into rows
DEBUG_SAVE_PATH = "/tmp/omr_debug.jpg"  # set to a path you can view

# ---- Helpers ----
def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def four_point_transform(image, pts, width=WARPED_WIDTH):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = max(int(widthA), int(widthB), 100)
    # scale width to fixed WARPED_WIDTH while preserving aspect ratio
    scale = width / float(maxWidth)
    # compute target size with same aspect ratio
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = max(int(heightA), int(heightB), 100)
    target_w = width
    target_h = max(int(round(maxHeight * scale)), 200)
    dst = np.array([[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (target_w, target_h))
    return warped

def sort_contours_top_to_bottom(cnts):
    # returns list sorted by y coordinate of bounding box
    boundingBoxes = [cv2.boundingRect(c) for c in cnts]
    (cnts, boundingBoxes) = zip(*sorted(zip(cnts, boundingBoxes), key=lambda b: b[1][1]))
    return list(cnts)

# ---- Core extraction ----
def extract_answers(image, debug=False):
    # 1) Preprocess and detect sheet contour
    orig = image.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    edged = cv2.Canny(blurred, 50, 200)

    cnts = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    if not cnts:
        raise ValueError("No contours found in image")

    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
    doc_cnt = None
    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            doc_cnt = approx
            break
    if doc_cnt is None:
        raise ValueError("Could not find OMR sheet outline")

    # 2) Warp to fixed width
    warped = four_point_transform(orig, doc_cnt.reshape(4,2))
    war_h, war_w = warped.shape[:2]

    # 3) Threshold / Morphology to get clean bubble shapes
    gray_w = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    # adaptive threshold handles uneven lighting
    thresh = cv2.adaptiveThreshold(gray_w, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 25, 10)
    # clean small noise and close holes inside filled bubbles
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)

    # 4) Find bubble contours
    bubble_cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bubble_cnts = imutils.grab_contours(bubble_cnts)

    candidates = []
    for c in bubble_cnts:
        x,y,w,h = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        if area < MIN_BUBBLE_AREA or area > MAX_BUBBLE_AREA:
            continue
        ar = w / float(h)
        if ar < MIN_ASPECT_RATIO or ar > MAX_ASPECT_RATIO:
            continue
        # center coordinates
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        candidates.append((c, (cx, cy), area, (x,y,w,h)))

    if len(candidates) < NUM_QUESTIONS * OPTIONS_PER_QUESTION * 0.4:
        # If very few candidates found, relax thresholds and try a second pass using simpler filter
        # (This can help with very faint sheets)
        bubble_cnts2 = imutils.grab_contours(cv2.findContours(cv2.threshold(gray_w,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)[1], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE))
        for c in bubble_cnts2:
            x,y,w,h = cv2.boundingRect(c)
            area = cv2.contourArea(c)
            ar = w/float(h) if h>0 else 0
            if 30 <= w <= 120 and 30 <= h <= 120 and 0.6 <= ar <= 1.4:
                M = cv2.moments(c)
                if M["m00"] == 0:
                    continue
                cx = int(M["m10"]/M["m00"])
                cy = int(M["m01"]/M["m00"])
                candidates.append((c, (cx, cy), area, (x,y,w,h)))

    if not candidates:
        raise ValueError("No bubble candidates found; try adjusting thresholds or upload clearer scan")

    # 5) Group into rows by Y coordinate clustering
    # Sort by cy
    candidates_sorted = sorted(candidates, key=lambda t: t[1][1])
    rows = []
    row_tol = max(8, int(ROW_TOLERANCE_RATIO * war_h))  # pixel tolerance, scaled to image height
    current_row = [candidates_sorted[0]]
    current_y = candidates_sorted[0][1][1]

    for item in candidates_sorted[1:]:
        cy = item[1][1]
        if abs(cy - current_y) <= row_tol:
            current_row.append(item)
            # update running center y
            current_y = int(np.mean([it[1][1] for it in current_row]))
        else:
            rows.append(current_row)
            current_row = [item]
            current_y = item[1][1]
    rows.append(current_row)

    # Remove rows that don't have at least one bubble
    rows = [r for r in rows if len(r) >= 1]

    # Some sheets have extra small groups; try to merge rows if we have more rows than expected
    # We expect roughly NUM_QUESTIONS rows (one row per question) but CTET sheets often have many columns -> we'll get many rows but group into questions by columns below
    # Convert each row into sorted-by-x list
    processed_rows = []
    for r in rows:
        # sort by x-coordinate (left->right)
        r_sorted = sorted(r, key=lambda t: t[1][0])
        processed_rows.append(r_sorted)

    # Flatten to single list but maintain left-right order by consolidating rows in column-major order:
    # Many OMRs are arranged in multiple columns; to handle that, create a list of all bubble items, then sort primarily by row index then x.
    # Simpler approach: create a single list of contours sorted by (y, x) and then attempt to slice every OPTIONS_PER_QUESTION to form questions.
    flat = sorted(candidates, key=lambda t: (t[1][1], t[1][0]))

    # Attempt to form question groups by scanning flat list and grouping every OPTIONS_PER_QUESTION items that are close in y
    question_groups = []
    i = 0
    while i < len(flat):
        # start a candidate group
        base_cy = flat[i][1][1]
        group = [flat[i]]
        j = i + 1
        while j < len(flat) and len(group) < OPTIONS_PER_QUESTION:
            if abs(flat[j][1][1] - base_cy) <= row_tol:
                group.append(flat[j])
            j += 1
        if len(group) == OPTIONS_PER_QUESTION:
            # sort group by x and append as one question
            group_sorted = sorted(group, key=lambda t: t[1][0])
            question_groups.append(group_sorted)
            # advance i past items used in this group
            # find index in flat of last used element
            last_used_idx = max(flat.index(g) for g in group_sorted)
            i = last_used_idx + 1
        else:
            # couldn't build full group starting at i; skip this element and continue
            i += 1

    # If we didn't get enough groups, try an alternative: partition flat into chunks of OPTIONS_PER_QUESTION
    if len(question_groups) < NUM_QUESTIONS:
        alt_groups = []
        for k in range(0, len(flat) - (OPTIONS_PER_QUESTION - 1), OPTIONS_PER_QUESTION):
            chunk = flat[k:k+OPTIONS_PER_QUESTION]
            if len(chunk) == OPTIONS_PER_QUESTION:
                chunk_sorted = sorted(chunk, key=lambda t: t[1][0])
                alt_groups.append(chunk_sorted)
        if len(alt_groups) >= NUM_QUESTIONS:
            question_groups = alt_groups

    # Now pick the first NUM_QUESTIONS groups (or raise error if too few)
    if len(question_groups) < NUM_QUESTIONS:
        # If we found fewer groups than expected, continue but issue a warning by returning what we have
        # Fill missing with blanks
        pass

    answers = [''] * NUM_QUESTIONS

    # 6) For each question group compute fill ratio and decide bubbled option
    for q_idx, group in enumerate(question_groups[:NUM_QUESTIONS]):
        filled_idx = None
        best_ratio = 0.0
        for opt_idx, item in enumerate(group):
            c = item[0]
            area = cv2.contourArea(c)
            if area <= 0:
                continue
            mask = np.zeros((war_h, war_w), dtype="uint8")
            cv2.drawContours(mask, [c], -1, 255, -1)
            filled = cv2.countNonZero(cv2.bitwise_and(thresh, thresh, mask=mask))
            # ratio relative to contour area
            ratio = filled / float(area)
            # consider as filled if ratio > MIN_FILL_RATIO and best among options
            if ratio > MIN_FILL_RATIO and ratio > best_ratio:
                best_ratio = ratio
                filled_idx = opt_idx
            # debug draw small circles if requested
            if debug:
                (x,y,w,h) = item[3]
                cv2.rectangle(warped, (x,y), (x+w, y+h), (200,200,0), 1)
                cv2.putText(warped, f"{ratio:.2f}", (x, y-6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,255), 1)

        if filled_idx is not None:
            answers[q_idx] = OPTION_MAP.get(filled_idx, '')
        else:
            answers[q_idx] = ''

    # Save debug image if requested
    if debug:
        try:
            os.makedirs(os.path.dirname(DEBUG_SAVE_PATH), exist_ok=True)
            cv2.imwrite(DEBUG_SAVE_PATH, warped)
        except Exception:
            pass

    return answers

# ---- Flask endpoint ----
@app.route('/extract_answers', methods=['POST'])
def extract():
    if 'file' not in request.files:
        return jsonify({'error': 'No file'}), 400
    file = request.files['file']
    img_array = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({'error': 'Could not decode image'}), 400

    debug = request.args.get('debug', '0') == '1'
    try:
        answers = extract_answers(img, debug=debug)
        resp = {'answers': answers}
        if debug:
            resp['debug_image_saved'] = DEBUG_SAVE_PATH
        return jsonify(resp)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)
