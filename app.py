import gradio as gr
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

# Load model
model = tf.keras.models.load_model("plant_model.h5")
class_names = [line.strip() for line in open("class_names.txt", encoding='utf-8')]

def predict_plant(img):
    # Resize ảnh về 224x224
    img = img.resize((224,224))
    x = image.img_to_array(img)/255.0
    x = np.expand_dims(x, axis=0)
    
    # Dự đoán
    preds = model.predict(x)
    idx = np.argmax(preds)
    return class_names[idx]

# Tạo giao diện web với Gradio
demo = gr.Interface(
    fn=predict_plant,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="Nhận diện cây cảnh",
    description="Upload ảnh cây cảnh, AI sẽ dự đoán tên cây"
)

demo.launch()
