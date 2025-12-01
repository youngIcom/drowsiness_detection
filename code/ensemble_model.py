import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import TimeDistributed, LSTM, Dense, Dropout, GlobalAveragePooling2D, Input
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from collections import deque
import time

# --- KONFIGURASI ---
MODEL_PATH = '/home/yesaya/Documents/yesaya/drownsiness_project/models' # Sesuaikan nama file
model_files = [
    'model_fold0.keras'
]
IMG_SIZE = 224
SEQ_LENGTH = 20
CONFIDENCE_THRESHOLD = 0.5 

models = []

print("memuat model fold...")


# --- 1. DEFINISIKAN ULANG ARSITEKTUR MODEL (Wajib Sama dengan Training) ---
def build_model():
    # Input Layer
    input_layer = Input(shape=(SEQ_LENGTH, IMG_SIZE, IMG_SIZE, 3))
    
    # Backbone: MobileNetV2
    base_cnn = MobileNetV2(include_top=False, weights=None, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    # Kita set weights=None karena nanti akan ditimpa oleh load_weights
    
    # Arsitektur: CNN -> LSTM -> Output
    x = TimeDistributed(base_cnn)(input_layer)
    x = TimeDistributed(GlobalAveragePooling2D())(x)
    x = LSTM(64, return_sequences=False)(x)
    x = Dropout(0.5)(x)
    
    # Output Layer
    # Hapus dtype='float32' di sini agar ikut default CPU (float32)
    output = Dense(1, activation='sigmoid')(x)
    
    return Model(inputs=input_layer, outputs=output)

# --- 2. LOAD MODEL DENGAN AMAN ---
print("Sedang membangun ulang model...")
for mfile in model_files:
    path = f"{MODEL_PATH}/{mfile}"
    try:
        m = build_model()
        m(tf.zeros([1, SEQ_LENGTH, IMG_SIZE, IMG_SIZE, 3]))
        m.load_weights(path)
        models.append(m)
        print(f" Loaded {mfile} successfully")
    except Exception as e:
        print(f" Gagal memuat {mfile} : {e}")
print(f"Total model termuat: {len(models)}")

# --- 3. INISIALISASI MEDIAPIPE ---
import mediapipe as mp
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(min_detection_confidence=0.5)

# Fungsi Smart Crop (Sama persis dengan training)
def smart_crop(image, padding=0.3):
    height, width, _ = image.shape
    # Konversi BGR (OpenCV) ke RGB (MediaPipe)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_detection.process(image_rgb)
    
    if results.detections:
        detection = results.detections[0]
        bboxC = detection.location_data.relative_bounding_box
        
        x = int(bboxC.xmin * width)
        y = int(bboxC.ymin * height)
        w_box = int(bboxC.width * width)
        h_box = int(bboxC.height * height)
        
        # Padding
        x_pad = max(0, int(x - w_box * padding))
        y_pad = max(0, int(y - h_box * padding))
        w_pad = min(width - x_pad, int(w_box * (1 + 2*padding)))
        h_pad = min(height - y_pad, int(h_box * (1 + 2*padding)))
        
        cropped = image[y_pad:y_pad+h_pad, x_pad:x_pad+w_pad]
        if cropped.size > 0:
            return cv2.resize(cropped, (IMG_SIZE, IMG_SIZE))
            
    return cv2.resize(image, (IMG_SIZE, IMG_SIZE))

# --- 4. MULAI WEBCAM ---
cap = cv2.VideoCapture(0) 

# Buffer 30 frame
frame_queue = deque(maxlen=SEQ_LENGTH)

# Variabel UI
label = "Menunggu Data..."
color = (255, 255, 0)
prob = 0.0

print("🎥 Mulai Webcam. Tekan 'q' untuk keluar.")

while True:
    ret, frame = cap.read()
    if not ret: break

    # 1. Preprocessing
    processed_frame = smart_crop(frame, padding=0.3)
    
    # Normalisasi (0-1) - Penting!
    input_frame = processed_frame.astype(np.float32) / 255.0
    
    # Masukkan ke antrian
    frame_queue.append(input_frame)
    
    # 2. Prediksi (Setiap 30 frame penuh, atau skip frame biar ringan)
    # Tips: Prediksi setiap frame mungkin berat di CPU, bisa pakai 'if len(...) == 30 and frame_count % 5 == 0:'
    if len(frame_queue) == SEQ_LENGTH:
        sequence = np.array(frame_queue)
        sequence = np.expand_dims(sequence, axis=0) # (1, 30, 224, 224, 3)
        
        # Prediksi tunggal
        # pred = model.predict(sequence, verbose=0)[0][0]
        # prob = pred

        #prediksi ensemble
        preds = []
        for m in models:
            p = m.predict(sequence, verbose=0)[0][0]
            preds.append(p)

        pred = np.mean(preds)
        prob = pred
        
        if pred > CONFIDENCE_THRESHOLD:
            label = "NGANTUK!"
            color = (0, 0, 255) # Merah
        else:
            label = "FOKUS"
            color = (0, 255, 0) # Hijau

    # 3. Visualisasi
    cv2.rectangle(frame, (0, 0), (450, 60), (0, 0, 0), -1) 
    cv2.putText(frame, f"{label} ({prob:.1%})", (10, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    
    # Tampilkan wajah yang dilihat model
    preview = cv2.resize(processed_frame, (100, 100))
    # Tempel di pojok kanan bawah
    h, w, _ = frame.shape
    frame[h-100:h, w-100:w] = preview

    cv2.imshow('Drowsiness Detector', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
