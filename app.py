
from flask import Flask, render_template, request, send_from_directory
from tf_keras.models import load_model
from tf_keras.preprocessing.image import img_to_array, load_img
from werkzeug.utils import secure_filename
import numpy as np
import os
import uuid

app = Flask(__name__)

# Folder configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
MODEL_PATH = os.path.join(BASE_DIR, 'model.h5')

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load CNN model
model = load_model(MODEL_PATH, compile=False)

# Class labels
class_dict = {
    0: 'Cat (Kucing)',
    1: 'Dog (Anjing)'
}

ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'webp'}


def allowed_file(filename):
    return (
        '.' in filename
        and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def predict_label(img_path):
    # Load and resize image
    loaded_img = load_img(
        img_path,
        target_size=(256, 256),
        color_mode='rgb'
    )

    # Convert image to array and normalize
    img_array = img_to_array(loaded_img) / 255.0

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    # Model prediction
    prediction = model.predict(img_array, verbose=0)[0][0]

    # Convert probability into class
    predicted_bit = 1 if prediction >= 0.5 else 0

    return class_dict[predicted_bit]


@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':

        image = request.files.get('image')

        if image is None or image.filename == '':
            return render_template(
                'index.html',
                error='Silakan pilih gambar terlebih dahulu.'
            )

        if not allowed_file(image.filename):
            return render_template(
                'index.html',
                error='Format gambar harus JPG, JPEG, PNG, atau WEBP.'
            )

        # Secure and generate unique filename
        original_filename = secure_filename(image.filename)
        extension = original_filename.rsplit('.', 1)[1].lower()
        filename = f"{uuid.uuid4().hex}.{extension}"

        img_path = os.path.join(
            app.config['UPLOAD_FOLDER'],
            filename
        )

        image.save(img_path)

        try:
            prediction = predict_label(img_path)

            return render_template(
                'index.html',
                uploaded_image=filename,
                prediction=prediction
            )

        except Exception as e:
            app.logger.exception("Prediction failed")
            return render_template(
                'index.html',
                error='Gagal memproses gambar. Silakan coba gambar lain.'
            )

    return render_template('index.html')


@app.route('/display/<filename>')
def send_uploaded_image(filename):
    return send_from_directory(
        app.config['UPLOAD_FOLDER'],
        filename
    )


if __name__ == '__main__':
    app.run(debug=True)
