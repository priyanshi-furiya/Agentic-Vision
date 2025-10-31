# app.py
# FINAL DESKTOP APP VERSION (PyWebView) - SELECTIVE DRAWING
# This version only draws bounding boxes for objects that are
# "highlighted" by the LLM in response to a question.
# It also provides quantitative speed to the LLM.

import torch
from ultralytics import YOLO
from collections import Counter
import google.generativeai as genai
import cv2
import base64
import threading
import webview
import numpy as np
import time

# --- Configuration ---
# --- v v v v v v v v v v v v v v v v v v v v ---
# ---   REPLACE THIS WITH YOUR GOOGLE API KEY   ---
GOOGLE_API_KEY = "your_google_api_key_here"
# --- ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ---

# --- Agentic Vision System Class (Unchanged) ---


class AgenticVisionSystem:
    """
    Wrapper for YOLO object detection and Gemini LLM.
    """

    def __init__(self, yolo_model_name='yolov10s.pt', google_api_key=None):
        print("Initializing the Agentic Vision System...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")

        if not google_api_key or "AIzaSy" not in google_api_key:
            print("WARNING: Using placeholder API Key. LLM calls will fail.")

        try:
            genai.configure(api_key=google_api_key)
            # Use 'gemini-pro' as a reliable model that works with older libraries
            self.llm = genai.GenerativeModel('gemini-2.5-flash')
            print("LLM (Gemini Pro) configured successfully.")
        except Exception as e:
            print(f"Error configuring the Gemini model: {e}")
            self.llm = None

        print(f"Loading YOLO model: {yolo_model_name}...")

        original_torch_load = torch.load
        try:
            torch.load = lambda *args, **kwargs: original_torch_load(
                *args, **{**kwargs, 'weights_only': False})
            self.yolo_model = YOLO(yolo_model_name)
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            raise
        finally:
            torch.load = original_torch_load

        self.yolo_model.to(self.device)
        print("YOLO model loaded.")
        print("Initialization complete.")

    def run_yolo(self, frame_np):
        return self.yolo_model(frame_np, verbose=False, stream=False)

    def get_yolo_names(self):
        return self.yolo_model.names

    def _get_llm_answer(self, description, question):
        if not self.llm:
            print("LLM Error: LLM not configured. Please check API key.")
            return "Error: LLM not configured."

        prompt = f"""You are a visual assistant. Based *only* on the following context, answer the user's question.
Context: "{description}"
User's Question: "{question}"
Answer directly, mentioning the objects that fit the question."""
        try:
            response = self.llm.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            print(f"An error occurred while calling the LLM: {e}")
            return "Error generating answer from LLM."

    def get_answer_from_context(self, context, question):
        return self._get_llm_answer(context, question)


# --- Main Application Logic ---

vision_system = AgenticVisionSystem(google_api_key=GOOGLE_API_KEY)
cap = cv2.VideoCapture(0)
yolo_names = vision_system.get_yolo_names()

# (Unchanged)
shared_state = {
    "last_frame": None,
    "window": None,
    "optical_flow_enabled": True,
    "prev_gray": None,
    "feature_points": None,
    "bg_subtraction_enabled": True,
    "bg_subtractor": None,
    "foreground_mask": None,
    "optical_flow_vectors": [],
    "current_objects": [],
    "labels_to_highlight": [],
    "lock": threading.Lock()  # Thread lock for safe data access
}


def escape_js_string(s):
    """Escapes special characters in a string for use in JavaScript."""
    return s.replace('\\', '\\\\').replace('"', '\\"').replace("'", "\\'").replace('\n', '\\n').replace('\r', '')


class Api:
    # MODIFIED: Provides quantitative speed to LLM
    def _build_llm_context(self, object_list):
        """Creates a human-readable summary of moving and stationary objects *with speed*."""
        if not object_list:
            return "No objects detected in the scene."

        moving_objects = []
        stationary_objects = []

        for o in object_list:
            if o['is_moving']:
                moving_objects.append(o)
            else:
                stationary_objects.append(o)

        def format_object_group(objects, is_moving):
            counts = Counter(o['label'] for o in objects)
            parts = []
            for label, count in counts.items():
                speeds = [o['avg_speed'] for o in objects if o['label']
                          == label and o['avg_speed'] > 0]
                avg_speed = np.mean(speeds) if speeds else 0

                # --- MODIFICATION HERE ---
                # Provide the quantitative speed to the LLM
                speed_desc = ""
                if is_moving:
                    # Format the speed to one decimal place
                    speed_desc = f" (moving at an avg speed of {avg_speed:.1f})"
                # --- END MODIFICATION ---

                part = f"{count} {label}{'s' if count > 1 else ''}{speed_desc}"
                parts.append(part)
            return parts

        context_parts = []
        if moving_objects:
            moving_parts = format_object_group(moving_objects, is_moving=True)
            context_parts.append(f"MOVING: {', '.join(moving_parts)}")

        if stationary_objects:
            stationary_parts = format_object_group(
                stationary_objects, is_moving=False)
            context_parts.append(f"STATIONARY: {', '.join(stationary_parts)}")

        if not context_parts:
            return "Objects were detected, but their motion state is unclear."

        return ". ".join(context_parts) + "."

    # (Unchanged)
    def submit_question(self, question):
        print(f"Question received from UI: {question}")

        current_objects_copy = []
        all_detected_labels = []

        with shared_state["lock"]:
            current_objects_copy = [obj.copy()
                                    for obj in shared_state["current_objects"]]
            all_detected_labels = [obj['label']
                                   for obj in current_objects_copy]

        if not current_objects_copy:
            print("No objects detected to analyze.")
            if shared_state["window"]:
                safe_q = escape_js_string(question)
                safe_a = escape_js_string(
                    "Sorry, I don't see any objects to analyze.")
                shared_state["window"].evaluate_js(
                    f'addAnswer("{safe_q}", "{safe_a}")')
            return

        context = self._build_llm_context(current_objects_copy)
        print(f"LLM Context: {context}")
        llm_answer = vision_system.get_answer_from_context(context, question)
        print(f"LLM Answer: {llm_answer}")

        labels_to_highlight = [label for label in set(all_detected_labels)
                               if label in llm_answer.lower() or (label + 's') in llm_answer.lower()]

        with shared_state["lock"]:
            shared_state["labels_to_highlight"] = labels_to_highlight

        if shared_state["window"]:
            safe_question = escape_js_string(question)
            safe_answer = escape_js_string(llm_answer)
            shared_state["window"].evaluate_js(
                f'addAnswer("{safe_question}", "{safe_answer}")')

    # NEW: Function to clear highlights from the UI
    def clear_highlights(self):
        """Clears all highlights from the screen."""
        print("Highlights cleared.")
        with shared_state["lock"]:
            shared_state["labels_to_highlight"] = []

    # (Unchanged)
    def toggle_optical_flow(self, enabled):
        with shared_state["lock"]:
            shared_state["optical_flow_enabled"] = enabled
            print(f"Optical Flow {'enabled' if enabled else 'disabled'}")
            if not enabled:
                shared_state["prev_gray"] = None
                shared_state["feature_points"] = None
                shared_state["optical_flow_vectors"] = []

    # (Unchanged)
    def toggle_bg_subtraction(self, enabled):
        with shared_state["lock"]:
            shared_state["bg_subtraction_enabled"] = enabled
            print(
                f"Background Subtraction {'enabled' if enabled else 'disabled'}")
            if not enabled:
                shared_state["bg_subtractor"] = None
                shared_state["foreground_mask"] = None
            else:
                shared_state["bg_subtractor"] = cv2.createBackgroundSubtractorMOG2(
                    history=500, varThreshold=16, detectShadows=True)

# MODIFIED: video_loop uses selective drawing


def video_loop():
    """
    Main analysis and drawing engine. Runs in a separate thread.
    Uses brief locks to update/read shared_state.
    Only draws objects that are "highlighted" by the API.
    """
    lk_params = dict(winSize=(15, 15), maxLevel=2,
                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

    feature_params = dict(maxCorners=100, qualityLevel=0.3,
                          minDistance=7, blockSize=7)

    yolo_interval = 0.2  # ~5 FPS for YOLO
    last_yolo_time = 0
    last_yolo_boxes = []  # Store last known boxes

    prev_gray = None
    feature_points = None

    with shared_state["lock"]:
        if shared_state["bg_subtraction_enabled"]:
            shared_state["bg_subtractor"] = cv2.createBackgroundSubtractorMOG2(
                history=500, varThreshold=16, detectShadows=True)

    while True:
        # --- 1. Read Config (Brief Lock) ---
        with shared_state["lock"]:
            optical_flow_enabled = shared_state["optical_flow_enabled"]
            bg_subtraction_enabled = shared_state["bg_subtraction_enabled"]
            bg_subtractor = shared_state["bg_subtractor"]
            labels_to_highlight = shared_state["labels_to_highlight"]

        # --- 2. Capture Frame (No Lock) ---
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        draw_frame = frame.copy()

        # --- 3. Run Analysis (No Lock) ---

        fg_mask = None
        if bg_subtraction_enabled and bg_subtractor:
            fg_mask_raw = bg_subtractor.apply(frame)
            _, fg_mask = cv2.threshold(
                fg_mask_raw, 200, 255, cv2.THRESH_BINARY)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)

        vectors = []
        if optical_flow_enabled:
            if prev_gray is None:
                feature_points = cv2.goodFeaturesToTrack(
                    frame_gray, mask=None, **feature_params)

            if feature_points is not None and len(feature_points) > 0 and prev_gray is not None:
                new_points, status, error = cv2.calcOpticalFlowPyrLK(
                    prev_gray, frame_gray, feature_points, None, **lk_params)

                if new_points is not None:
                    good_new = new_points[status == 1]
                    good_old = feature_points[status == 1]
                    vectors = list(zip(good_new, good_old))
                    feature_points = good_new.reshape(-1, 1, 2)

                    if len(feature_points) < 10:
                        feature_points = cv2.goodFeaturesToTrack(
                            frame_gray, mask=None, **feature_params)

            prev_gray = frame_gray.copy()
        else:
            prev_gray = None
            feature_points = None

        current_time = time.time()
        if (current_time - last_yolo_time) > yolo_interval:
            last_yolo_time = current_time
            results = vision_system.run_yolo(frame)
            last_yolo_boxes = results[0].boxes if results else []

        # --- 4. Correlate & Draw (No Lock) ---
        new_object_list = []

        if last_yolo_boxes:
            for box in last_yolo_boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                label = yolo_names[int(box.cls)]

                is_moving_bgs = False
                if fg_mask is not None:
                    object_bgs_roi = fg_mask[y1:y2, x1:x2]
                    box_area = (x2 - x1) * (y2 - y1)
                    if box_area > 0:
                        motion_pixels = np.count_nonzero(object_bgs_roi)
                        if (motion_pixels / box_area) > 0.1:
                            is_moving_bgs = True

                is_moving_of = False
                object_flow_speeds = []
                if vectors:
                    for new, old in vectors:
                        a, b = new.ravel()
                        if x1 < a < x2 and y1 < b < y2:
                            c, d = old.ravel()
                            speed = np.sqrt((a-c)**2 + (b-d)**2)
                            if speed > 1.0:
                                is_moving_of = True
                                object_flow_speeds.append(speed)

                avg_speed = np.mean(
                    object_flow_speeds) if object_flow_speeds else 0
                is_moving = is_moving_bgs or is_moving_of

                # Check if this object should be highlighted
                is_highlighted = label in labels_to_highlight

                new_object_list.append({
                    "label": label, "bbox": [x1, y1, x2, y2],
                    "is_moving": is_moving, "avg_speed": avg_speed,
                    "is_highlighted": is_highlighted
                })

                # --- MODIFIED DRAWING LOGIC ---
                # Only draw if the object is highlighted by the LLM
                if is_highlighted:
                    color = (0, 255, 0)  # Green for highlighted
                    cv2.rectangle(draw_frame, (x1, y1), (x2, y2), color, 2)

                    # --- This is the NEW code ---
                    display_label = label

                    if is_moving:
                        # Case 1: If BGS is enabled, always show "Moving"
                        # (This covers BGS-on/OF-on and BGS-on/OF-off)
                        if bg_subtraction_enabled:
                            display_label += f" (Moving: {avg_speed:.1f})"

                        # Case 2: If BGS is off AND OF is on, just show speed
                        elif optical_flow_enabled and avg_speed > 1.0:
                            display_label += f" ({avg_speed:.1f})"

                    cv2.putText(draw_frame, display_label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    # --- End of NEW code ---

        # Draw Optical Flow (only if enabled)
        if optical_flow_enabled and vectors:
            for i, (new, old) in enumerate(vectors):
                a, b = new.ravel()
                c, d = old.ravel()
                a, b, c, d = int(a), int(b), int(c), int(d)
                cv2.line(draw_frame, (c, d), (a, b),
                         (0, 255, 255), 2)  # Yellow
                cv2.circle(draw_frame, (a, b), 3, (0, 255, 0), -1)  # Green

        # --- 5. Update Shared State (Brief Lock) ---
        with shared_state["lock"]:
            shared_state["last_frame"] = frame.copy()
            shared_state["foreground_mask"] = fg_mask
            shared_state["optical_flow_vectors"] = vectors
            shared_state["current_objects"] = new_object_list

        # --- 6. Send Frame to UI (No Lock) ---
        _, buffer = cv2.imencode('.jpg', draw_frame)
        jpg_as_text = base64.b64encode(buffer).decode('utf-8')

        if shared_state["window"]:
            shared_state["window"].evaluate_js(f'updateFrame("{jpg_as_text}")')


# --- Application Entry Point ---

if __name__ == '__main__':
    api = Api()

    window = webview.create_window(
        'Agentic Vision (Selective Drawing)',
        'index.html',
        js_api=api,
        width=1000,
        height=850
    )
    shared_state["window"] = window

    video_thread = threading.Thread(target=video_loop)
    video_thread.daemon = True
    video_thread.start()

    webview.start()

    cap.release()
    print("Application closed.")
