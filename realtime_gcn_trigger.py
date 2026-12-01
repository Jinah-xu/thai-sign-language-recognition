import cv2
import mediapipe as mp
import torch
import numpy as np
from PIL import ImageFont, ImageDraw, Image
import time

from configs import ALL_NODES, NUM_NODES, SEQ_LEN, NUM_CLASSES
from model import STGCN

# --- CONFIG ---
MODEL_PATH = "stgcn_finetune.pth" 
NUM_CLASSES = 92
CONFIDENCE_THRESHOLD = 0.70 
FONT_PATH = "Sarabun-Light.ttf"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

TSL_LABELS = [
    'ก', 'กินข้าวยัง', 'กินข้าวแล้ว', 'กี่โมง', 'ข', 'ขอบคุณ', 'ขอโทษ', 'ค', 'คิดถึง', 'คุณชื่ออะไร', 
    'ฆ', 'ง', 'ง่วง', 'จ', 'ฉ', 'ฉันหูดี', 'ฉันหูหนวก', 'ช', 'ซ', 'ฌ', 'ญ', 'ฎ', 'ฏ', 'ฐ', 'ฑ', 'ฒ', 
    'ณ', 'ด', 'ต', 'ถ', 'ท', 'ธ', 'น', 'น่ารัก', 'น่ารักมั้ย', 'บ', 'ป', 'ปวดท้อง', 'ปวดหัว', 'ป่วย', 
    'ผ', 'ฝ', 'พ', 'ฟ', 'ภ', 'ม', 'มีความสุข', 'ย', 'ร', 'รัก', 'ร้องไห้', 'ฤ', 'ล', 'ลาก่อน', 'ว', 
    'ศ', 'ษ', 'ส', 'สวัสดี', 'ห', 'หิว', 'หิวมั้ย', 'ฬ', 'อ', 'ฮ', 'ฯ', 'ะ', 'ั', 'า', 'ำ', 'ิ', 'ี', 
    'ึ', 'ื', 'ุ', 'ู', 'เ', 'เศร้า', 'เหงา', 'แ', 'แล้วเจอกัน', 'โ', 'ใ', 'ไ', 'ไม่เป็นไร', 'ไม่ใช่', 
    '็', '่', '้', '๊', '๋', '์'
]

def put_thai_text(img, text, pos, color=(0, 255, 0), size=40):
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype(FONT_PATH, size)
    except:
        font = ImageFont.load_default()
    draw.text(pos, text, font=font, fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def extract_55_landmarks(results):
    full_landmarks = np.zeros((543, 3), dtype=np.float32)
    if results.pose_landmarks:
        for i, lm in enumerate(results.pose_landmarks.landmark):
            full_landmarks[i] = [lm.x, lm.y, lm.z]
    if results.face_landmarks:
        for i, lm in enumerate(results.face_landmarks.landmark):
            full_landmarks[33 + i] = [lm.x, lm.y, lm.z]
    if results.left_hand_landmarks:
        for i, lm in enumerate(results.left_hand_landmarks.landmark):
            full_landmarks[33 + 468 + i] = [lm.x, lm.y, lm.z]
    if results.right_hand_landmarks:
        for i, lm in enumerate(results.right_hand_landmarks.landmark):
            full_landmarks[33 + 468 + 21 + i] = [lm.x, lm.y, lm.z]
            
    filtered = full_landmarks[ALL_NODES, :] 
    return filtered

def main():
    model = STGCN(num_classes=NUM_CLASSES, in_channels=3, dropout=0).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print(f"✨ GCN Model Loaded! (Classes: {NUM_CLASSES})")

    mp_holistic = mp.solutions.holistic
    mp_drawing = mp.solutions.drawing_utils
    cap = cv2.VideoCapture(0)

    current_state = 0 
    countdown_start = 0
    result_start = 0
    frames_buffer = []
    prediction_text = ""
    color = (0, 255, 0)
    
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            
            frame = cv2.flip(frame, 1)
            H, W, _ = frame.shape
            
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(img_rgb)
            
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
            mp_drawing.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

            if current_state == 0:
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, H-100), (W, H), (0, 0, 0), -1)
                frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
                frame = put_thai_text(frame, "กด Spacebar เพื่อเริ่ม", (50, H-80), (255, 255, 255))
                
                key = cv2.waitKey(10) & 0xFF
                if key == 32: 
                    current_state = 1
                    countdown_start = time.time()

            elif current_state == 1:
                elapsed = time.time() - countdown_start
                left = 3 - int(elapsed)
                if left > 0:
                    cv2.putText(frame, str(left), (W//2 - 50, H//2), cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 255, 255), 10)
                else:
                    current_state = 2
                    frames_buffer = [] 

            elif current_state == 2:
                lm = extract_55_landmarks(results)
                frames_buffer.append(lm)
                
                progress = len(frames_buffer) / SEQ_LEN
                cv2.rectangle(frame, (0, 0), (int(W * progress), 30), (0, 0, 255), -1)
                frame = put_thai_text(frame, "ทำท่าเลย!", (20, 50), (0, 0, 255))

                if len(frames_buffer) == SEQ_LEN:
                    np_frames = np.array(frames_buffer, dtype=np.float32)
                    
                    nose_pos = np_frames[:, 0:1, :] 
                    np_frames = np_frames - nose_pos
                    
                    flat_data = np_frames.reshape(SEQ_LEN, -1) 
                    input_tensor = torch.tensor(flat_data).unsqueeze(0).to(DEVICE)
                    
                    with torch.no_grad():
                        out = model(input_tensor)
                        probs = torch.softmax(out, dim=1)
                        conf, idx = torch.max(probs, 1)
                        
                        print(f"Probabilities: {probs.cpu().numpy()}")
                        
                        idx_item = idx.item()
                        
                        if conf.item() > CONFIDENCE_THRESHOLD:
                            prediction_text = f"{TSL_LABELS[idx_item]} ({conf.item()*100:.1f}%)"
                            color = (0, 255, 0)
                        else:
                            prediction_text = f"ไม่ชัวร์.. ({TSL_LABELS[idx_item]}?)"
                            color = (0, 0, 255)
                            
                    current_state = 3
                    result_start = time.time()

            # STATE: RESULT
            elif current_state == 3:
                frame = put_thai_text(frame, prediction_text, (50, H//2), color, size=80)
                
                if time.time() - result_start > 3.0:
                    current_state = 0

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            cv2.imshow('ST-GCN Trigger Mode (Real)', frame)
                
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()