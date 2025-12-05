# ui.py — improved SAD integration, ROI left, templates cached, robust fallback
import tkinter as tk
from tkinter import Label, Frame, messagebox
from PIL import Image, ImageTk
import threading
import queue
import time
import cv2
import numpy as np

# Game logic (PDF)
from gameLogic import Game41
game = Game41()

# SAD utilities (we will use some functions but override matching flow)
from SAD import (
    extract_card,            # attempt to extract/warp a single card from an ROI
    preprocess_image,        # same preprocessing pipeline as SAD uses
    load_templates_from_individual_files,
    CAMERA_SOURCE,
    DATASET_FOLDER,
    CONFIDENCE_THRESHOLD
)

# -----------------------
# Constants / layout
# -----------------------
CARD_W, CARD_H = 140, 210
TEXT_H = 24
CAM_PREVIEW_W, CAM_PREVIEW_H = 560, 420
ROI_RATIO = 0.40   # left 40% of frame used as ROI for scanning

# PIL resample
try:
    RESAMPLE = Image.Resampling.LANCZOS
except Exception:
    RESAMPLE = Image.LANCZOS

# -----------------------
# Template cache
# -----------------------
TEMPLATES = None
def load_templates_once():
    global TEMPLATES
    if TEMPLATES is None:
        TEMPLATES = load_templates_from_individual_files(DATASET_FOLDER)
    return TEMPLATES

# -----------------------
# Template matching helper (robust)
# Input:
#   query_gray_processed: single-channel image already preprocessed to target size
#   templates: dict label -> templ_processed (same preprocessing & target size)
# Returns: (best_label, best_score)
# -----------------------
def match_templates(query_proc, templates):
    best_score = -1.0
    best_label = None
    # Ensure same size as templates (they were processed to TARGET_SIZE inside SAD)
    for label, templ in templates.items():
        try:
            # matchTemplate requires src >= templ; both are same TARGET_SIZE so OK
            res = cv2.matchTemplate(query_proc, templ, cv2.TM_CCOEFF_NORMED)
            score = float(res.max())
        except Exception:
            score = -1.0
        if score > best_score:
            best_score = score
            best_label = label
    return best_label, best_score

# -----------------------
# Small helpers for UI slots
# -----------------------
def create_slot(parent, default_text):
    container = Frame(parent, width=CARD_W, height=CARD_H + TEXT_H, bg="#1e1e1e")
    container.pack_propagate(False)
    img = Label(container, bg="#1e1e1e")
    img.pack(fill="both", expand=True)
    text = Label(container, text=default_text, bg="#1e1e1e", fg="white", font=("Arial", 10))
    text.pack(fill="x")
    return {"container": container, "img": img, "text": text, "cv_img": None, "filled": False, "default": default_text}

def placeholder_cv(label):
    w,h = CARD_W, CARD_H
    img = np.full((h,w,3), 44, dtype=np.uint8)
    txt = label.replace("_"," ")
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    x = max(4,(w-tw)//2); y = max(20,(h+th)//2)
    cv2.putText(img, txt, (x,y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240,240,240), 1, cv2.LINE_AA)
    cv2.rectangle(img,(2,2),(w-3,h-3),(80,80,80),2)
    return img

def update_slot(slot, img_cv2, label):
    if img_cv2 is None:
        img_cv2 = placeholder_cv(label)
    rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb).resize((CARD_W,CARD_H), RESAMPLE)
    tkimg = ImageTk.PhotoImage(pil)
    slot["img"].config(image=tkimg)
    slot["img"].image = tkimg
    slot["text"].config(text=label)
    slot["cv_img"] = img_cv2.copy()
    slot["filled"] = True

def clear_slot(slot):
    slot["img"].config(image="")
    slot["img"].image = None
    slot["text"].config(text=slot["default"])
    slot["cv_img"] = None
    slot["filled"] = False

# -----------------------
# Build UI
# -----------------------
root = tk.Tk()
root.title("Game41 - Camera Left ROI (improved SAD)")
root.geometry("1300x760")
root.configure(bg="#202020")

# left control panel
left = Frame(root, width=260, bg="#282828")
left.pack(side="left", fill="y", padx=8, pady=8)

Label(left, text="LAST DISCARD", fg="white", bg="#282828", font=("Arial",12)).pack(pady=(6,2))
last_slot = create_slot(left, "EMPTY"); last_slot["container"].pack(pady=(0,8))

Label(left, text="CURRENT DISCARD", fg="white", bg="#282828", font=("Arial",12)).pack(pady=(6,2))
current_slot = create_slot(left, "EMPTY"); current_slot["container"].pack(pady=(0,8))

deck_count_lbl = Label(left, text="Deck: 52", fg="white", bg="#282828"); deck_count_lbl.pack(pady=(6,6))

btn_frame = Frame(left, bg="#282828"); btn_frame.pack(pady=6)
def new_round_cb():
    info = game.start_new_round()
    refresh_ui_from_game()
    status_lbl.config(text="New round started")
def reset_cb():
    game.reset()
    refresh_ui_from_game()
    status_lbl.config(text="Reset done")
tk.Button(btn_frame, text="NEW ROUND", command=new_round_cb, bg="green", fg="white").grid(row=0,column=0,padx=4)
tk.Button(btn_frame, text="RESET", command=reset_cb, bg="red", fg="white").grid(row=0,column=1,padx=4)

# draw buttons
draw_frame = Frame(left, bg="#282828"); draw_frame.pack(pady=6)
draw_deck_btn = tk.Button(draw_frame, text="DRAW FROM DECK", bg="#444", fg="white"); draw_deck_btn.grid(row=0,column=0,padx=4)
draw_discard_btn = tk.Button(draw_frame, text="DRAW FROM DISCARD", bg="#444", fg="white"); draw_discard_btn.grid(row=0,column=1,padx=4)

# scan button
scan_btn = tk.Button(left, text="SCAN DISCARD (place card LEFT)", bg="#0066cc", fg="white"); scan_btn.pack(pady=6)

turn_lbl = Label(left, text="Turn: -", fg="white", bg="#282828"); turn_lbl.pack(pady=(6,2))
status_lbl = Label(left, text="Status: Ready", fg="white", bg="#282828"); status_lbl.pack(pady=(4,6))

# right camera + feedback
right = Frame(root, width=480, bg="#282828"); right.pack(side="right", fill="y", padx=8, pady=8)
Label(right, text="CAMERA PREVIEW (place card on LEFT)", fg="white", bg="#282828").pack(pady=(6,4))
cam_preview = Label(right); cam_preview.pack(padx=6, pady=6)

Label(right, text="SCAN FEEDBACK", fg="white", bg="#282828").pack(pady=(8,2))
feedback_slot = create_slot(right, "SCAN"); feedback_slot["container"].pack(pady=(0,8))

Label(right, text="DECK (scan fallback)", fg="white", bg="#282828").pack(pady=(8,2))
deck_slot = create_slot(right, "DECK"); deck_slot["container"].pack(pady=(0,8))

# center board
board = Frame(root, bg="#202020"); board.pack(expand=True, fill="both", padx=8, pady=8)
bot_frame = Frame(board, bg="#202020"); bot_frame.pack(pady=6)
Label(bot_frame, text="BOT", fg="white", bg="#202020", font=("Arial",14)).pack()
bot_slots_frame = Frame(bot_frame, bg="#202020"); bot_slots_frame.pack(pady=6)
bot_slots = []
for i in range(4):
    s = create_slot(bot_slots_frame, f"Bot {i+1}"); s["container"].pack(side="left", padx=6); bot_slots.append(s)

player_frame = Frame(board, bg="#202020"); player_frame.pack(pady=10)
Label(player_frame, text="PLAYER", fg="white", bg="#202020", font=("Arial",14)).pack()
player_slots_frame = Frame(player_frame, bg="#202020"); player_slots_frame.pack(pady=6)
player_slots = []
for i in range(4):
    s = create_slot(player_slots_frame, f"P {i+1}"); s["container"].pack(side="left", padx=6)
    s["container"].bind("<Button-1>", lambda e, slot=s: player_slot_click(slot))
    player_slots.append(s)

# -----------------------
# Refresh UI from game state
# -----------------------
def update_deck_count():
    deck_count_lbl.config(text=f"Deck: {game.get_deck_count()}")

def update_turn():
    turn_lbl.config(text=f"Turn: {game.get_turn().upper()}")

def refresh_ui_from_game():
    # players
    for s in player_slots: clear_slot(s)
    for i, lab in enumerate(game.get_player_hand()):
        if i < len(player_slots):
            update_slot(player_slots[i], placeholder_cv(lab), lab)
    # bots
    for s in bot_slots: clear_slot(s)
    for i, lab in enumerate(game.get_bot_hand()):
        if i < len(bot_slots):
            update_slot(bot_slots[i], placeholder_cv(lab), lab)
    # discard
    top = game.get_discard_top(); last = game.get_last_discard()
    if top: update_slot(current_slot, placeholder_cv(top), top)
    else: clear_slot(current_slot)
    if last: update_slot(last_slot, placeholder_cv(last), last)
    else: clear_slot(last_slot)
    update_deck_count(); update_turn()

# -----------------------
# Player quick discard by click
# -----------------------
def player_slot_click(slot):
    if game.get_turn() != "player":
        status_lbl.config(text="Not your turn")
        return
    if not slot["filled"]:
        status_lbl.config(text="Slot empty")
        return
    lab = slot["text"].cget("text")
    if not messagebox.askyesno("Discard", f"Discard {lab}?"): return
    res = game.player_discard(lab)
    if not res.get("ok", False):
        status_lbl.config(text=f"Cannot discard: {res.get('reason')}")
        return
    update_slot(current_slot, slot["cv_img"], lab)
    clear_slot(slot)
    update_deck_count(); update_turn()
    status_lbl.config(text=f"Discarded {lab}")
    root.after(300, run_bot_turn)

# -----------------------
# Draw buttons
# -----------------------
def on_draw_deck():
    if game.get_turn() != "player":
        status_lbl.config(text="Not your turn"); return
    res = game.player_draw_deck()
    if not res.get("ok", False):
        status_lbl.config(text=res.get("reason"))
        if game.is_game_over(): show_game_over()
        return
    label = res["card"]
    for s in player_slots:
        if not s["filled"]:
            update_slot(s, placeholder_cv(label), label)
            break
    update_deck_count(); status_lbl.config(text=f"Drew {label} from deck")

def on_draw_discard():
    if game.get_turn() != "player":
        status_lbl.config(text="Not your turn"); return
    res = game.player_draw_discard()
    if not res.get("ok", False):
        status_lbl.config(text=res.get("reason")); return
    label = res["card"]
    for s in player_slots:
        if not s["filled"]:
            update_slot(s, placeholder_cv(label), label)
            break
    clear_slot(current_slot)
    update_deck_count(); status_lbl.config(text=f"Drew {label} from discard")

draw_deck_btn.config(command=on_draw_deck)
draw_discard_btn.config(command=on_draw_discard)

# -----------------------
# Bot turn
# -----------------------
def run_bot_turn():
    if game.get_turn() != "bot" or game.is_game_over():
        if game.is_game_over(): show_game_over()
        return
    status_lbl.config(text="Bot thinking...")
    action = game.bot_take_turn()
    refresh_ui_from_game()
    if action.get("discarded"):
        status_lbl.config(text=f"Bot discarded {action['discarded']}")
    else:
        status_lbl.config(text="Bot finished")
    if game.is_game_over(): show_game_over()

def show_game_over():
    w = game.get_winner()
    if w == "draw": messagebox.showinfo("Game Over","Draw")
    else: messagebox.showinfo("Game Over", f"{w.upper()} wins")
    status_lbl.config(text=f"Game Over: {w}")

# -----------------------
# Camera capture thread (keeps latest frame)
# -----------------------
CAM_LOCK = threading.Lock()
LATEST_FRAME = None
CAM_RUN = True
def camera_thread():
    global LATEST_FRAME, CAM_RUN
    cap = cv2.VideoCapture(CAMERA_SOURCE)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    while CAM_RUN:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.02); continue
        with CAM_LOCK:
            LATEST_FRAME = frame.copy()
        time.sleep(0.02)
    cap.release()

# -----------------------
# Preview update
# -----------------------
def draw_roi(frame):
    h,w = frame.shape[:2]
    roi_w = int(w * ROI_RATIO)
    roi_x1 = (w - roi_w) // 2
    roi_x2 = roi_x1 + roi_w
    cv2.rectangle(frame, (roi_x1,2),(roi_x2-2,h-2),(0,220,0),2)
    cv2.putText(frame, "PLACE CARD HERE", (roi_x1+10, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200),1,cv2.LINE_AA)

    cv2.putText(frame, "PLACE CARD HERE", (6,20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200),1,cv2.LINE_AA)
    return frame

def update_preview():
    with CAM_LOCK:
        frame = LATEST_FRAME.copy() if LATEST_FRAME is not None else None
    if frame is not None:
        small = cv2.resize(frame, (CAM_PREVIEW_W, CAM_PREVIEW_H))
        overlay = draw_roi(small)
        rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(img)
        cam_preview.config(image=imgtk); cam_preview.image = imgtk
    root.after(30, update_preview)

# -----------------------
# SCAN logic (uses extract_card + matching fallback)
# -----------------------
def scan_discard_from_camera():
    # ensure player's turn
    if game.get_turn() != "player":
        status_lbl.config(text="Not your turn"); return

    # get latest frame
    with CAM_LOCK:
        frame = LATEST_FRAME.copy() if LATEST_FRAME is not None else None
    if frame is None:
        status_lbl.config(text="Camera not ready"); return

    h, w = frame.shape[:2]
    roi_w = int(w * ROI_RATIO)

# ===========================================
# ROI MIDDLE OF THE SCREEN
# ===========================================
    roi_x1 = (w - roi_w) // 2
    roi_x2 = roi_x1 + roi_w
    roi = frame[:, roi_x1:roi_x2].copy()

    # First attempt: robust extraction via extract_card(roi)
    card_img = extract_card(roi)
    used_img = None
    best_label = None
    best_score = -1.0

    templates = load_templates_once()
    if card_img is not None:
        # got a warped card — run preprocess + match
        gray = cv2.cvtColor(card_img, cv2.COLOR_BGR2GRAY)
        proc = preprocess_image(gray)
        label, score = match_templates(proc, templates)
        best_label, best_score = label, score
        used_img = card_img
    else:
        # fallback: try matching on resized ROI itself (after preprocessing)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        proc = preprocess_image(cv2.resize(gray, (templates[next(iter(templates))].shape[1], templates[next(iter(templates))].shape[0]))) if templates else preprocess_image(gray)
        label, score = match_templates(proc, templates) if templates else (None, -1)
        best_label, best_score = label, score
        used_img = roi

    # show feedback
    if used_img is not None and best_label:
        update_slot(feedback_slot, used_img, f"{best_label} ({best_score:.3f})")
    else:
        update_slot(feedback_slot, roi, "No match")

    # confidence check
    if best_score < CONFIDENCE_THRESHOLD:
        status_lbl.config(text=f"Low confidence: {best_score:.3f}")
        # show in deck slot as fallback
        if best_label:
            update_slot(deck_slot, used_img, f"{best_label} ({best_score:.3f})")
        return

    # if player has the matched label, perform discard
    if best_label in game.get_player_hand():
        res = game.player_discard(best_label)
        if not res.get("ok", False):
            status_lbl.config(text=f"Cannot discard: {res.get('reason')}")
            return
        # move to current discard UI
        update_slot(current_slot, used_img, best_label)
        # remove from player GUI
        for s in player_slots:
            if s["filled"] and s["text"].cget("text") == best_label:
                clear_slot(s); break
        status_lbl.config(text=f"Scanned & discarded {best_label} (score {best_score:.3f})")
        update_deck_count(); update_turn()
        root.after(300, run_bot_turn)
    else:
        status_lbl.config(text=f"Scanned card not in hand: {best_label}")
        update_slot(deck_slot, used_img, best_label)

# bind
scan_btn.config(command=scan_discard_from_camera)

# -----------------------
# Small utilities
# -----------------------
def update_deck_count(): deck_count_lbl.config(text=f"Deck: {game.get_deck_count()}")
def update_turn(): turn_lbl.config(text=f"Turn: {game.get_turn().upper()}")

# start camera & preview loop
threading.Thread(target=camera_thread, daemon=True).start()
root.after(30, update_preview)

# initial UI
refresh_ui_from_game()
root.bind('x', lambda e: (setattr(globals(), 'CAM_RUN', False), root.destroy()))
root.mainloop()
