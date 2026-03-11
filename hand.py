import cv2
import mediapipe as mp
import time

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Tạo options
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=4  # số tay tối đa
)

landmarker = HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

while cap.isOpened():

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame,1)

    # convert RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp = int(time.time()*1000)

    result = landmarker.detect_for_video(mp_image, timestamp)

    h, w, _ = frame.shape

    if result.hand_landmarks:

        for hand_id, hand_landmarks in enumerate(result.hand_landmarks):

            for lm in hand_landmarks:

                cx = int(lm.x * w)
                cy = int(lm.y * h)

                cv2.circle(frame,(cx,cy),5,(0,255,0),-1)

            # hiện số tay
            x = int(hand_landmarks[0].x * w)
            y = int(hand_landmarks[0].y * h)

            cv2.putText(frame,f"Hand {hand_id+1}",
                        (x,y-20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,(0,255,0),2)

    cv2.imshow("Hand Landmarker",frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
