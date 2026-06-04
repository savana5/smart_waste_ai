import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
# Menggunakan fungsi preprocessing khusus MobileNetV2 untuk akurasi maksimal
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import os

# Menyembunyikan log teknis TensorFlow agar terminal lebih bersih
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Path dinamis ke file model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'model_sampah.h5')

# Memuat model yang sudah dilatih (Arsitektur CNN)
model = tf.keras.models.load_model(MODEL_PATH)

# Urutan label (Pastikan urutan ini sama persis dengan urutan folder saat training)
LABELS = ['Cardboard', 'Glass', 'Metal', 'Paper', 'Plastic', 'Trash']

def predict_waste(img_path):
    """
    Fungsi untuk memproses gambar dan mengembalikan hasil klasifikasi
    berdasarkan standar preprocessing MobileNetV2.
    """
    # 1. Memuat gambar dan merubah ukuran ke 224x224 (Target size MobileNetV2)
    img = image.load_img(img_path, target_size=(224, 224))
    
    # 2. Merubah gambar menjadi array matriks pixel
    img_array = image.img_to_array(img)
    
    # 3. Preprocessing Tahap Lanjut:
    # - Menambahkan dimensi batch (menjadi 1, 224, 224, 3)
    img_array = np.expand_dims(img_array, axis=0)
    
    # - Normalisasi menggunakan fungsi asli MobileNetV2
    # Ini akan merubah rentang piksel agar identik dengan data saat training
    img_array = preprocess_input(img_array)
    
    # 4. Melakukan Prediksi (Inference)
    predictions = model.predict(img_array)
    
    # 5. Ekstraksi Hasil
    # Mengambil index dengan nilai probabilitas tertinggi (Softmax output)
    predicted_class_index = np.argmax(predictions)
    score = predictions[0][predicted_class_index] # Nilai desimal (0.0 - 1.0)
    
    label = LABELS[predicted_class_index]
    confidence_text = f"{score * 100:.2f}%"
    
    # Mengembalikan 3 variabel untuk diproses oleh logika threshold di app.py
    return label, score, confidence_text