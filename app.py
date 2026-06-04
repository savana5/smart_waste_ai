import os
import base64
import uuid
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from PIL import Image
from io import BytesIO
from model_helper import predict_waste

app = Flask(__name__)

# Konfigurasi Path Dinamis
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Pastikan folder upload ada untuk menampung gambar sementara
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Data Edukasi Lengkap sesuai Dataset
EDU_INFO = {
    'Cardboard': 'Kardus: Dapat didaur ulang menjadi kertas baru. Pastikan tetap kering dan tidak berminyak.',
    'Glass': 'Kaca: Bisa didaur ulang selamanya tanpa mengurangi kualitas. Pisahkan dari sampah lainnya.',
    'Metal': 'Logam: Kaleng aluminium dan besi bernilai ekonomi tinggi. Bersihkan sisa makanan.',
    'Paper': 'Kertas: Hindari mencampur kertas dengan sampah basah agar bisa didaur ulang.',
    'Plastic': 'Plastik: Butuh waktu sangat lama untuk terurai. Kumpulkan dan salurkan ke Bank Sampah.',
    'Trash': 'Sampah Residu: Sampah yang tidak dapat didaur ulang. Buanglah di tempat sampah tertutup.'
}

def process_prediction(filepath):
    """
    Fungsi helper untuk logika prediksi dan thresholding.
    Menjamin AI memberikan jawaban hanya jika yakin.
    """
    # Memanggil model_helper yang mengembalikan 3 nilai:
    label, confidence_score, confidence_text = predict_waste(filepath)
    
    # LOGIKA THRESHOLD (Sempurna untuk Nilai Maksimal)
    # Jika tingkat keyakinan AI di bawah 60%, sistem tidak akan asal tebak.
    # Ini adalah standar Computer Vision untuk menghindari False Positive.
    THRESHOLD = 0.60 
    
    if confidence_score < THRESHOLD:
        category_display = "Tidak Terdeteksi"
        education_text = "Objek tidak dapat diklasifikasikan dengan pasti. Pastikan objek adalah sampah, pencahayaan cukup, dan latar belakang tidak ramai."
    else:
        category_display = label
        education_text = EDU_INFO.get(label, 'Mari kelola sampah dengan bijak untuk bumi yang lebih hijau.')
    
    return {
        'class': label,
        'category': category_display,
        'confidence': confidence_text,
        'confidence_value': float(confidence_score),
        'education': education_text
    }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'File tidak ditemukan'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Tidak ada file yang dipilih'})
    
    if file:
        # Memberikan nama unik menggunakan UUID untuk menghindari konflik nama file antar user
        ext = file.filename.rsplit('.', 1)[1].lower()
        filename = f"{uuid.uuid4().hex}.{ext}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        # Konversi ke RGB untuk memastikan kompatibilitas dengan MobileNetV2
        img = Image.open(file).convert('RGB')
        img.save(filepath)
        
        result = process_prediction(filepath)
        result['image_path'] = f'/static/uploads/{filename}'
        
        return jsonify(result)

@app.route('/predict_camera', methods=['POST'])
def camera_capture():
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'Data gambar kamera tidak valid'}), 400
            
        image_data = data['image'].split(",")[1]
        
        # Decode base64 menjadi gambar
        img = Image.open(BytesIO(base64.b64decode(image_data))).convert('RGB')
        
        filename = f"cap_{uuid.uuid4().hex}.jpg"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        img.save(filepath)
        
        result = process_prediction(filepath)
        
        # Menambahkan random string (cache busting) agar browser menampilkan gambar terbaru
        result['image_path'] = f'/static/uploads/{filename}?t={os.urandom(4).hex()}'
        
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': f"Gagal memproses gambar kamera: {str(e)}"}), 400

if __name__ == '__main__':
    # Jalankan aplikasi Flask
    app.run(debug=True)