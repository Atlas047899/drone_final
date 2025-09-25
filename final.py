import time
from typing import List, Tuple
import cv2
import mediapipe as mp
from djitellopy import Tello

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

TIP_IDS = [4, 8, 12, 16, 20]
PIP_IDS = [None, 6, 10, 14, 18]
IP_ID_THUMB = 3

def count_fingers(landmarks, handedness_label: str, image_w: int, image_h: int) -> int:
    if landmarks is None:
        return 0
    pts = [(int(l.x * image_w), int(l.y * image_h)) for l in landmarks]
    fingers = 0
    thumb_tip = pts[TIP_IDS[0]]
    thumb_ip = pts[IP_ID_THUMB]
    if handedness_label == "Right":
        if thumb_tip[0] < thumb_ip[0]:
            fingers += 1
    else:
        if thumb_tip[0] > thumb_ip[0]:
            fingers += 1
    for tip_id, pip_id in zip(TIP_IDS[1:], PIP_IDS[1:]):
        tip = pts[tip_id]; pip = pts[pip_id]
        if tip[1] < pip[1]:
            fingers += 1
    return fingers

def gesture_label_from_count(fingers: int) -> str:
    if fingers == 0:
        return "Fist"
    if fingers == 1:
        return "One"
    if fingers == 2:
        return "Two"
    if fingers == 3:
        return "Three"
    if fingers == 4:
        return "Four"
    if fingers >= 5:
        return "Open 🖐"
    return "Unknown"

def draw_info_panel(image, text_lines: List[str], origin: Tuple[int, int] = (10, 28), line_height: int = 24, color: Tuple[int, int, int] = (255, 255, 255), thickness: int = 2):
    x, y = origin
    for i, line in enumerate(text_lines):
        cv2.putText(image, line, (x, y + i * line_height),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness, cv2.LINE_AA)

def init_tello() -> Tello:
    me = Tello()
    me.connect()
    print(f"[INFO] Battery: {me.get_battery()}%")
    try:
        me.streamoff()
    except Exception:
        pass
    me.streamon()
    time.sleep(0.5)
    return me

SPEED_FB = 30
SPEED_UD = 30

def rc_from_fingers(fingers: int):
    fb = 0
    ud = 0
    if fingers == 1:
        ud = SPEED_UD
    elif fingers == 2:
        fb = SPEED_FB
    elif fingers == 3:
        fb = -SPEED_FB
    elif fingers == 4:
        ud = -SPEED_UD
    elif fingers >= 5:
        fb = 0; ud = 0
    else:
        fb = 0; ud = 0
    return fb, ud

def main():
    disp_w, disp_h = 960, 720
    me = init_tello()
    frame_read = me.get_frame_read()
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    last_time = time.time()
    fps = 0.0
    gesture_control_enabled = False
    airborne = False
    try:
        while True:
            frame = frame_read.frame
            if frame is None or frame.size == 0:
                time.sleep(0.01)
                continue
            frame = cv2.resize(frame, (disp_w, disp_h))
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)
            rgb.flags.writeable = True
            fingers_to_apply = None
            if results.multi_hand_landmarks and results.multi_handedness:
                for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                    label = handedness.classification[0].label
                    score = handedness.classification[0].score
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style(),
                    )
                    xs = [lm.x for lm in hand_landmarks.landmark]
                    ys = [lm.y for lm in hand_landmarks.landmark]
                    xmin, xmax = int(min(xs) * w), int(max(xs) * w)
                    ymin, ymax = int(min(ys) * h), int(max(ys) * h)
                    cv2.rectangle(frame, (xmin - 10, ymin - 10), (xmax + 10, ymax + 10), (0, 255, 0), 2)
                    fingers = count_fingers(hand_landmarks.landmark, label, w, h)
                    gesture = gesture_label_from_count(fingers)
                    info = f"{label} ({score:.2f}) | Fingers: {fingers} | {gesture}"
                    cv2.putText(frame, info, (xmin, max(ymin - 15, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
                    if fingers_to_apply is None:
                        fingers_to_apply = fingers
            now = time.time()
            dt = now - last_time
            if dt > 0:
                fps = 1.0 / dt
            last_time = now
            draw_info_panel(
                frame,
                [
                    f"FPS: {fps:.1f}",
                    f"Battery: {me.get_battery()}%",
                    f"Airborne: {'Yes' if airborne else 'No'}",
                    f"Gesture Control: {'ON' if gesture_control_enabled else 'off'}",
                    "Keys: t=takeoff, l=land, g=toggle gesture RC, q/ESC=quit",
                ],
                origin=(10, 28),
            )
            if gesture_control_enabled and airborne:
                if fingers_to_apply is not None:
                    fb, ud = rc_from_fingers(fingers_to_apply)
                else:
                    fb, ud = 0, 0
                me.send_rc_control(0, fb, ud, 0)
            else:
                me.send_rc_control(0, 0, 0, 0)
            cv2.imshow("Tello Hand Tracking (MediaPipe)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):
                try:
                    if airborne:
                        me.land()
                        airborne = False
                except Exception:
                    pass
                break
            elif key == ord('t'):
                if not airborne:
                    try:
                        me.takeoff()
                        airborne = True
                    except Exception as e:
                        print(f"[WARN] Takeoff failed: {e}")
            elif key == ord('l'):
                if airborne:
                    try:
                        me.land()
                    except Exception as e:
                        print(f"[WARN] Land failed: {e}")
                    airborne = False
            elif key == ord('g'):
                gesture_control_enabled = not gesture_control_enabled
                print(f"[INFO] Gesture control: {'ENABLED' if gesture_control_enabled else 'disabled'}")
    finally:
        hands.close()
        try:
            me.streamoff()
        except Exception:
            pass
        cv2.destroyAllWindows()
        try:
            me.end()
        except Exception:
            pass

if __name__ == "__main__":
    main()
