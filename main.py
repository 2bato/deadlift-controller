"""Deadlift controller using MediaPipe pose detection.

Stand up (legs extended) = hold space
Bend down (deadlift bottom) = release space
"""

import cv2
import os
import numpy as np
from pynput.keyboard import Controller, Key

EXTEND_THRESHOLD = 0.38
BEND_THRESHOLD = 0.38


class PoseDetector:
    def __init__(self):
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        import urllib.request

        model_path = os.path.join(
            os.path.dirname(__file__), "pose_landmarker_lite.task"
        )
        if not os.path.exists(model_path):
            print("Downloading pose model...")
            url = (
                "https://storage.googleapis.com/mediapipe-models/"
                "pose_landmarker/pose_landmarker_lite/float16/1/"
                "pose_landmarker_lite.task"
            )
            urllib.request.urlretrieve(url, model_path)
            print("Model downloaded!")

        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)
        self.frame_count = 0
        self.extension_ratio = 0.0
        self.is_extended = False

    @staticmethod
    def _mid_y(*landmarks):
        return sum(l.y for l in landmarks) / len(landmarks)

    def detect(self, frame):
        import mediapipe as mp

        self.frame_count += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = int(self.frame_count * 1000 / 30)
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.pose_landmarks and len(result.pose_landmarks) > 0:
            lm = result.pose_landmarks[0]

            shoulder_y = self._mid_y(lm[11], lm[12])
            hip_y = self._mid_y(lm[23], lm[24])
            ankle_y = self._mid_y(lm[27], lm[28])

            total_height = ankle_y - shoulder_y
            torso_len = hip_y - shoulder_y

            if total_height > 0.01:
                self.extension_ratio = torso_len / total_height
            else:
                self.extension_ratio = 0.0

            if self.extension_ratio >= EXTEND_THRESHOLD:
                self.is_extended = True
            elif self.extension_ratio <= BEND_THRESHOLD:
                self.is_extended = False

            self._draw_skeleton(frame, lm)
        else:
            self.extension_ratio = 0.0

        return frame

    def _draw_skeleton(self, frame, lm):
        h, w = frame.shape[:2]

        connections = [
            (23, 24),
            (11, 23),
            (12, 24),
            (23, 25),
            (24, 26),
            (25, 27),
            (26, 28),
            (11, 12),
        ]

        for i, j in connections:
            pt1 = (int(lm[i].x * w), int(lm[i].y * h))
            pt2 = (int(lm[j].x * w), int(lm[j].y * h))
            cv2.line(frame, pt1, pt2, (255, 255, 255), 3)

        key_joints = [11, 12, 23, 24, 25, 26, 27, 28]
        for idx in key_joints:
            pt = (int(lm[idx].x * w), int(lm[idx].y * h))
            color = (0, 255, 0) if self.is_extended else (0, 100, 255)
            cv2.circle(frame, pt, 8, color, -1)
            cv2.circle(frame, pt, 8, (255, 255, 255), 2)


class KeyboardController:
    def __init__(self):
        self.keyboard = Controller()
        self.is_held = False

    def hold(self):
        if not self.is_held:
            self.keyboard.press(Key.space)
            self.is_held = True

    def release(self):
        if self.is_held:
            self.keyboard.release(Key.space)
            self.is_held = False


def draw_hud(frame, extension_ratio, is_active):
    h, w = frame.shape[:2]

    ratio_text = f"Extension: {extension_ratio:.2f}"
    cv2.putText(
        frame, ratio_text, (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2
    )

    bar_x = w - 50
    bar_top = 100
    bar_bottom = h - 50
    bar_h = bar_bottom - bar_top

    cv2.rectangle(
        frame, (bar_x - 10, bar_top), (bar_x + 10, bar_bottom), (50, 50, 50), -1
    )

    fill_ratio = np.clip(extension_ratio / 0.6, 0, 1)
    fill_y = int(bar_bottom - fill_ratio * bar_h)
    bar_color = (0, 255, 100) if is_active else (80, 80, 200)
    cv2.rectangle(frame, (bar_x - 10, fill_y), (bar_x + 10, bar_bottom), bar_color, -1)

    thresh_y = int(bar_bottom - (EXTEND_THRESHOLD / 0.6) * bar_h)
    cv2.line(frame, (bar_x - 20, thresh_y), (bar_x + 20, thresh_y), (0, 255, 255), 2)

    return frame


def main():
    print("Starting Deadlift Controller...")
    print("Stand up = space held  |  Bend down = space released")
    print("Press 'q' to quit\n")

    detector = PoseDetector()
    keyboard = KeyboardController()
    cap = cv2.VideoCapture(1)

    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            frame = detector.detect(frame)

            if detector.is_extended:
                keyboard.hold()
            else:
                keyboard.release()

            frame = draw_hud(frame, detector.extension_ratio, detector.is_extended)
            cv2.imshow("Deadlift Controller", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        keyboard.release()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
