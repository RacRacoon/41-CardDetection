import os
import cv2
import numpy as np
import time

# ========================= CONFIG =========================
CAMERA_SOURCE = 1
DATASET_FOLDER = r"C:\Users\Kanz\Documents\Rakan\Codingan\Python_Projects\openCV\TrainingData\DatasetKartu"

CARD_WIDTH  = 90
CARD_HEIGHT = 135
TARGET_SIZE = (CARD_WIDTH, CARD_HEIGHT)

PRE_PROCESSING_METHOD = 'THRESH_BINARY'
CONFIDENCE_THRESHOLD = 0.5


last_log_time = 0
LOG_INTERVAL = 1.0
# =========================================================

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def extract_card(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(blur, 75, 200)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for cnt in contours:
        if cv2.contourArea(cnt) < 18000: continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            rect = order_points(approx.reshape(4, 2))
            dst = np.array([[0,0],[CARD_WIDTH-1,0],[CARD_WIDTH-1,CARD_HEIGHT-1],[0,CARD_HEIGHT-1]], dtype="float32")
            M = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(frame, M, (CARD_WIDTH, CARD_HEIGHT))
            if warped.shape[1] > warped.shape[0]:
                warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
            ratio = warped.shape[1] / warped.shape[0]
            if 0.6 < ratio < 0.8:
                cv2.drawContours(frame, [cnt], -1, (0,255,0), 4)
                return warped
    return None

def preprocess_image(img_gray):
    if PRE_PROCESSING_METHOD == 'THRESH_BINARY':
        _, thresh = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh
    elif PRE_PROCESSING_METHOD == 'CANNY':
        return cv2.Canny(img_gray, 50, 175)
    return img_gray

def load_templates_from_individual_files(folder_path):
    print(f"\nLoading templates dari: {folder_path}\n")
    templates = {}
    for file in os.listdir(folder_path):
        if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            path = os.path.join(folder_path, file)
            img = cv2.imread(path)
            if img is None: continue
            label = os.path.splitext(file)[0]
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, TARGET_SIZE)
            processed = preprocess_image(resized)
            templates[label] = processed
            print(f"  Loaded: {label}")
    print(f"\nTotal {len(templates)} kartu dimuat!\n")
    return templates

def find_best_match(query, templates):
    best_score = -1.0
    best_label = "UNKNOWN"
    for label, templ in templates.items():
        res = cv2.matchTemplate(query, templ, cv2.TM_CCOEFF_NORMED)
        score = res[0][0]
        if score > best_score:
            best_score = score
            best_label = label
    return best_label, best_score

# ========================= MAIN =========================
def run_recognition():
    global last_log_time
    templates = load_templates_from_individual_files(DATASET_FOLDER)
    if not templates:
        print("Dataset kosong!")
        return

    cap = cv2.VideoCapture(CAMERA_SOURCE)
    if not cap.isOpened():
        print("Kamera gagal dibuka!")
        return

    print("LIVE RECOGNITION DIMULAI! Tekan 'q' untuk keluar.\n")

    while True:
        ret, frame = cap.read()
        if not ret: continue

        display = frame.copy()
        card = extract_card(display)

        if card is not None:
            query = preprocess_image(cv2.cvtColor(card, cv2.COLOR_BGR2GRAY))
            label, score = find_best_match(query, templates)

            if time.time() - last_log_time >= LOG_INTERVAL:
                print(f"Detected: {label:25} | Score: {score:.4f}")
                last_log_time = time.time()

            color = (0,255,0) if score >= CONFIDENCE_THRESHOLD else (0,0,255)
            text = label if score >= CONFIDENCE_THRESHOLD else f"? {label}"

            cv2.putText(display, text, (20, 80), cv2.FONT_HERSHEY_DUPLEX, 2.2, color, 5)
            cv2.putText(display, f"{score:.3f}", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 4)

            cv2.imshow("Kartu Terdeteksi (200x300)", card)
            cv2.imshow("Processed Query", query)

        else:
            cv2.putText(display, "Menunggu kartu...", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (200,200,255), 4)
            
            # SAFE WINDOW CLOSE — INI YANG MENGHILANGKAN ERROR!
            for win in ["Kartu Terdeteksi (200x300)", "Processed Query"]:
                try:
                    if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) >= 0:
                        cv2.destroyWindow(win)
                except:
                    pass

        cv2.imshow("Playing Card Recognition - FULL CARD", display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_recognition()