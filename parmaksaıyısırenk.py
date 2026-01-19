import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

tip_ids = [4, 8, 12, 16, 20]

def count_fingers(hand_landmarks, hand_label):
    fingers = []

    if hand_label == "Right":  
        fingers.append(1 if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x else 0)
    else:  
        fingers.append(1 if hand_landmarks.landmark[4].x > hand_landmarks.landmark[3].x else 0)

    for i in range(1, 5):
        fingers.append(1 if hand_landmarks.landmark[tip_ids[i]].y < hand_landmarks.landmark[tip_ids[i] - 2].y else 0)

    return sum(fingers)

def get_background_color(finger_count):
    colors = {
        0: (0, 0, 0),        
        1: (255, 0, 0),       
        2: (0, 255, 0),      
        3: (0, 255, 255),   
        4: (0, 128, 255),     
    }
    return colors.get(finger_count, (0, 0, 255))  


cap = cv2.VideoCapture(0)

with mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.7) as hands:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue  
        frame = cv2.flip(frame, 1)
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False  
        results = hands.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        total_fingers = 0  

        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):

                label = handedness.classification[0].label

                total_fingers += count_fingers(hand_landmarks, label)

                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        bg_color = get_background_color(total_fingers)

        color_overlay = np.full(image.shape, bg_color, dtype=np.uint8)

        blended = cv2.addWeighted(image, 0.5, color_overlay, 0.5, 0)

        cv2.putText(blended, f"Parmak: {total_fingers}", (30, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)

        cv2.imshow("Renk Kontrollu Parmak Sayma", blended)

        if cv2.waitKey(10) & 0xFF == 27:
            break
cap.release()
cv2.destroyAllWindows()
