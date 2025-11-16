import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import mnist

# -------------------------------
# Load MNIST dataset (for sample display)
# -------------------------------
(X_train, y_train), (X_test, y_test) = mnist.load_data()
X_test_norm = X_test.astype('float32') / 255.0
X_test_norm = X_test_norm.reshape(-1, 28, 28, 1)

# -------------------------------
# Load trained CNN model
# -------------------------------
# Place your saved model (e.g., model.h5) in the same directory
model = load_model("mnist_cnn_model.h5")

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("MNIST Handwritten Digit Classifier")

st.write("""
Upload an image of a handwritten digit (28x28 grayscale) or select from test dataset.
The CNN will predict the digit.
""")

# Option to select random test image
if st.checkbox("Use a random test image"):
    idx = np.random.randint(0, X_test.shape[0])
    image = X_test[idx]
    st.image(image, width=150, caption=f"True Label: {y_test[idx]}")
    input_img = X_test_norm[idx].reshape(1,28,28,1)

else:
    uploaded_file = st.file_uploader("Upload a 28x28 grayscale image", type=["png", "jpg"])
    if uploaded_file is not None:
        from PIL import Image
        img = Image.open(uploaded_file).convert("L").resize((28,28))
        st.image(img, width=150)
        input_img = np.array(img).astype('float32') / 255.0
        input_img = input_img.reshape(1,28,28,1)

# Predict button
if st.button("Predict"):
    if 'input_img' in locals():
        pred = model.predict(input_img)
        pred_class = np.argmax(pred, axis=1)[0]
        st.success(f"Predicted Digit: {pred_class}")
    else:
        st.warning("Please upload an image or select a random test image!")

# Display a 3x3 grid of random test predictions
st.subheader("Sample Predictions from Test Set")
fig, axes = plt.subplots(3,3, figsize=(6,6))
for i, ax in enumerate(axes.flat):
    idx = np.random.randint(0, X_test.shape[0])
    ax.imshow(X_test[idx], cmap='gray')
    pred = model.predict(X_test_norm[idx].reshape(1,28,28,1))
    pred_class = np.argmax(pred, axis=1)[0]
    ax.set_title(f"Pred: {pred_class}")
    ax.axis('off')
st.pyplot(fig)
