import cv2
import mediapipe as mp
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_hands = mp.solutions.hands

def count_fingers():
    cap = cv2.VideoCapture(0)
    counter = 0

    with mp_hands.Hands(
        static_image_mode=False,    # live camera
        model_complexity=0,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as hands:
        while cap.isOpened():
            success, image = cap.read()
            if not success:
                break

            # To improve performance, optionally mark the image as not writeable to
            # pass by reference.
            image.flags.writeable = False
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = hands.process(image)
            counter = 0

            #! Draw the hand annotations on the image.
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        image,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style())

                    THUMB_CMC = hand_landmarks.landmark[1]
                    THUMB_MCP = hand_landmarks.landmark[2]
                    THUMB_TIP = hand_landmarks.landmark[4]

                    INDEX_FINGER_PIP = hand_landmarks.landmark[6]
                    INDEX_FINGER_TIP = hand_landmarks.landmark[8]

                    MIDDLE_FINGER_PIP = hand_landmarks.landmark[10]
                    MIDDLE_FINGER_TIP = hand_landmarks.landmark[12]

                    RING_FINGER_PIP = hand_landmarks.landmark[14]
                    RING_FINGER_TIP = hand_landmarks.landmark[16]

                    PINKY_MCP = hand_landmarks.landmark[17]
                    PINKY_PIP = hand_landmarks.landmark[18]
                    PINKY_TIP = hand_landmarks.landmark[20]

                    if (INDEX_FINGER_PIP.y >= INDEX_FINGER_TIP.y):
                        counter += 1
                    if (MIDDLE_FINGER_PIP.y >= MIDDLE_FINGER_TIP.y):
                        counter += 1
                    if (RING_FINGER_PIP.y >= RING_FINGER_TIP.y):
                        counter += 1
                    if (PINKY_PIP.y >= PINKY_TIP.y):
                        counter += 1

                    #! Need a special algorithm for the thumb because its orientation

                    if (THUMB_CMC.x > PINKY_MCP.x):
                        if (THUMB_TIP.x >= THUMB_MCP.x):
                            counter += 1
                    else:
                        if (THUMB_TIP.x <= THUMB_MCP.x):
                            counter += 1

            # Flip the image horizontally for a selfie-view display.
            image = cv2.flip(image,1)
            cv2.putText(image, f"Count: {counter}", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow('MediaPipe Hands', image)
            if cv2.waitKey(5) & 0xFF == 27: # ESC
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    count_fingers()