import cv2
import mediapipe as mp
import numpy as np
import time

# Khởi tạo pipe
mp_hands = mp.solutions.hands               #module nhận dạng bàn tay
hands = mp_hands.Hands()                    #nhận biết bàn tay
mp_drawing = mp.solutions.drawing_utils     #vẽ sketon

wave_buffer = []
last_wave_time = 0
BUFFER_LEN = 20
WAVE_COOLDOWN = 1.5  # thời gian chờ giữa hai lần phát hiện 
HOLD_TIME = 1
wave_active = False
wave_start_time = 0

def finger_states(hand_landmarks):
    #Trả về list 5 ngón [thumb, index, middle, ring, pinky]
    fingers = []
    #So sánh theo trục x
    if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
        fingers.append(1)
    else:
        fingers.append(0)
    # Các ngón còn lại thì so sánh theo trục y
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]
    for tip,pip in zip(finger_tips,finger_pips):
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y:
            fingers.append(1)
        else:
            fingers.append(0)
    return fingers


cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame,1)
    frame = cv2.rotate(frame,cv2.ROTATE_90_COUNTERCLOCKWISE)
    #chuyển từ BGR sang RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    #xử lý ảnh và phát hiện bàn tay
    result = hands.process(rgb)
    #Nếu phát hiện ít nhất 1 bàn tay
    gesture = None
    confidence = 0.0
    sign_changes = 0
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame,hand_landmarks,mp_hands.HAND_CONNECTIONS)
            
            fingers = finger_states(hand_landmarks)
            total_open = sum(fingers)

            # Lấy toạ độ X của đầu ngón giữa để phân tích wave
            middle_x = hand_landmarks.landmark[12].x
            wave_buffer.append(middle_x)
            if len(wave_buffer) > BUFFER_LEN:
                wave_buffer.pop(0)
            #Xử lý wave
            if len(wave_buffer) >= 10:
                diff = np.diff(wave_buffer)
                large_moves = diff[np.abs(diff) > 0.02]
                if len(large_moves) >=2:
                    sign_changes = np.sum(np.diff(np.sign(large_moves))!=0)

            
            # Xác định cử chỉ
            if total_open == 5:
                gesture = "open_hand"
                confidence = 0.95

                
            elif fingers == [0, 1, 0, 0, 0]:  # chỉ ngón trỏ duỗi
                gesture = "raise_hand"
                confidence = 0.9
            
            #Kiểm tra wave
            if sign_changes >=2 and (time.time() - last_wave_time) > WAVE_COOLDOWN:
                wave_active = True
                wave_start_time = time.time()
                last_wave_time = time.time()
    # Giữ trạng thái wave trong 1s
    if wave_active:
        if (time.time() - wave_start_time) < HOLD_TIME:
            gesture = "wave"
            confidence = 0.9
        else:
            wave_active = False
    
    
    #in lên khung hình
    if gesture:
        text = f"{gesture} ({confidence:.2f})"
        cv2.putText(frame, text, (50,80), cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
        print({"gesture": gesture, "confidence": confidence})

    cv2.imshow("Hello",frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
    