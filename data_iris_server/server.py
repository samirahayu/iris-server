from flask import Flask, request, jsonify
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# =======================================================
# 1. Memuat Model (Pickle) Saat Server Menyala
# =======================================================
try:
    with open("model_numpy.pkl", "rb") as f_num:
        model_numpy = pickle.load(f_num)
        
    with open("model_pandas.pkl", "rb") as f_pan:
        model_pandas = pickle.load(f_pan)
    print("✓ Kedua model .pkl berhasil dimuat ke server.")
except Exception as e:
    print(f"✗ Gagal memuat file model. Pastikan file ada di folder yang sama. Error: {e}")

# Mapping angka hasil prediksi ke nama kelas spesies bunga Iris asli
target_names = ['Setosa', 'Versicolor', 'Virginica']


# =======================================================
# 2. Endpoint Khusus Jalur Tipe Data NumPy Array
# =======================================================
@app.route('/predict/numpy', methods=['POST'])
def predict_numpy():
    try:
        # Menerima data JSON dari Client
        data = request.json
        
        # Ekstrak nilai fitur ke dalam list
        features = [
            data['sepal_length'],
            data['sepal_width'],
            data['petal_length'],
            data['petal_width']
        ]
        
        # Ubah menjadi format NumPy Array 2D: [[sl, sw, pl, pw]]
        input_array = np.array([features])
        
        # Eksekusi prediksi model
        prediction = model_numpy.predict(input_array)
        hasil_spesies = target_names[int(prediction[0])]
        
        return jsonify({
            'status': 'success',
            'data_type_received': str(type(input_array)),
            'prediction': hasil_spesies
        }), 200
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400


# =======================================================
# 3. Endpoint Khusus Jalur Tipe Data Pandas DataFrame
# =======================================================
@app.route('/predict/pandas', methods=['POST'])
def predict_pandas():
    try:
        # Menerima data JSON dari Client
        data = request.json
        
        # Ekstrak nilai fitur ke dalam list
        features = [
            data['sepal_length'],
            data['sepal_width'],
            data['petal_length'],
            data['petal_width']
        ]
        
        # Sesuaikan susunan nama kolom di bawah dengan nama kolom dataset Iris Anda saat melatih model
        nama_kolom = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
        
        # Ubah menjadi format Pandas DataFrame 2D
        input_dataframe = pd.DataFrame([features], columns=nama_kolom)
        
        # Eksekusi prediksi model
        prediction = model_pandas.predict(input_dataframe)
        hasil_spesies = target_names[int(prediction[0])]
        
        return jsonify({
            'status': 'success',
            'data_type_received': str(type(input_dataframe)),
            'prediction': hasil_spesies
        }), 200
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400


# =======================================================
# 4. Menjalankan Server
# =======================================================
if __name__ == '__main__':
    # Server akan berjalan di localhost port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)