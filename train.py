import os
import zipfile
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# =====================================================
# 1. EKSTRAK DATASET & CARI FOLDER
# =====================================================
zip_name = 'Garbage classification.zip'
extract_to = 'data_sampah'

if not os.path.exists(extract_to):
    print("Mengekstrak dataset...")
    with zipfile.ZipFile(zip_name, 'r') as zip_ref:
        zip_ref.extractall(extract_to)

base_path = ""
for root, dirs, files in os.walk(extract_to):
    dir_lower = [d.lower() for d in dirs]
    if 'plastic' in dir_lower or 'glass' in dir_lower:
        base_path = root
        break

if not base_path:
    print("Dataset tidak ditemukan!")
    exit()

# =====================================================
# 2. FUNGSI MEMBUAT MODEL
# =====================================================
def build_model(num_classes, learning_rate):
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))
    for layer in base_model.layers:
        layer.trainable = False  # Freeze base model

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# =====================================================
# 3. PARAMETER EKSPERIMEN (YANG SUDAH DIPANGKAS)
# =====================================================
# Membandingkan Train:Test -> 60:40 dan 80:20 (Sesuai catatan: fokus ke 60:40 dulu)
split_list = [0.4, 0.2] 
batch_size_list = [32]      # Dikunci di 32 agar adil dan cepat
learning_rate_list = [0.001, 0.0001] # LR terbaik hasil screening awal
MAX_EPOCH = 15              # Kita rekam performa hingga epoch 15

results = []
history_records = {} # Untuk menyimpan data grafik komparasi

# =====================================================
# 4. PROSES EKSPERIMEN
# =====================================================
for split in split_list:
    train_pct = int((1-split)*100)
    test_pct = int(split*100)
    print(f"\n==================== RUNNING SPLIT {train_pct}:{test_pct} ====================")

    datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=split,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True
    )

    for batch_size in batch_size_list:
        train_gen = datagen.flow_from_directory(
            base_path, target_size=(224,224), batch_size=batch_size, class_mode='categorical', subset='training'
        )
        val_gen = datagen.flow_from_directory(
            base_path, target_size=(224,224), batch_size=batch_size, class_mode='categorical', subset='validation'
        )
        
        num_classes = train_gen.num_classes

        for lr in learning_rate_list:
            print(f"\n--> Training: BS={batch_size}, LR={lr}")
            
            model = build_model(num_classes, lr)
            
            # Train full 15 epoch tanpa early stopping agar kita punya data epoch 5, 8, 15
            history = model.fit(
                train_gen,
                validation_data=val_gen,
                epochs=MAX_EPOCH,
                verbose=1
            )
            
            # Simpan history untuk bahan grafik laporan
            exp_name = f"Split_{train_pct}_{test_pct}_LR_{lr}"
            history_records[exp_name] = history.history

            # Ambil sample data di epoch ke-5, 8, dan 15 untuk tabel komparasi dosen
            for ep in [5, 8, 15]:
                idx = ep - 1 # index array mulai dari 0
                results.append({
                    "Train:Test": f"{train_pct}:{test_pct}",
                    "Batch Size": batch_size,
                    "Learning Rate": lr,
                    "Evaluasi di Epoch": ep,
                    "Train Acc": round(history.history['accuracy'][idx], 4),
                    "Val Acc": round(history.history['val_accuracy'][idx], 4),
                    "Train Loss": round(history.history['loss'][idx], 4),
                    "Val Loss": round(history.history['val_loss'][idx], 4)
                })

# =====================================================
# 5. SIMPAN HASIL & GRAFIK KOMPARASI
# =====================================================
df = pd.DataFrame(results)
df.to_csv("tabel_komparasi_parameter.csv", index=False)
print("\nEksperimen Selesai! Tabel 'tabel_komparasi_parameter.csv' berhasil dibuat.")

# Membuat grafik komparasi Split untuk laporan
plt.figure(figsize=(12, 5))
for name, hist in history_records.items():
    plt.plot(hist['val_accuracy'], label=f"Val Acc {name}")
plt.title('Perbandingan Akurasi Validasi Antar Parameter')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig('analisis_parameter_dosen.png')
print("Grafik 'analisis_parameter_dosen.png' berhasil disimpan.")