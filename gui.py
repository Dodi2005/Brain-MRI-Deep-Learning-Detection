import numpy as np
import tkinter as tk
import tensorflow as tf
from PIL import Image, ImageTk
from tkinter import filedialog
from tensorflow.keras.applications.efficientnet import preprocess_input

model = tf.keras.models.load_model("effNet.keras")
class_names = [
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]

root = tk.Tk()
root.title("Brain MRI Detection")
root.geometry("700x700")

title_label = tk.Label(root, text="Brain MRI Tumor Detection", font=("Arial", 20, "bold"))
title_label.pack(pady=20)

image_label = tk.Label(root)
image_label.pack(pady=10)

prediction_label = tk.Label(
    root,
    text="Prediction will appear here",
    font=("Arial", 16)
)
prediction_label.pack(pady=10)

probability_label = tk.Label(
    root,
    text="",
    font=("Arial", 13),
    justify="left"
)
probability_label.pack(pady=10)

def upload_image():
    file_path = filedialog.askopenfilename(
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png")
        ]
    )
    if not file_path:
        return
    image = Image.open(file_path).convert("RGB")
    display_image = image.resize((300, 300))
    photo = ImageTk.PhotoImage(display_image)
    image_label.config(image=photo)
    image_label.image = photo
    img = image.resize((224,224))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    predictions = model.predict(img_array)[0]
    predicted_class = np.argmax(predictions)
    prediction_label.config(
        text=f"Prediction: {class_names[predicted_class]}"
    )
    probability_text = ""
    for i, prob in enumerate(predictions):
        probability_text += (
            f"{class_names[i]}: "
            f"{prob:.3f}\n"
        )
    probability_label.config(text=probability_text)

upload_button = tk.Button(root, text="Upload MRI Image", command=upload_image, font=("Arial", 14))
upload_button.pack(pady=20)
root.mainloop()