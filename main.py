
import os
import streamlit as st
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt

from PIL import Image
from streamlit_drawable_canvas import st_canvas


# ==========================================
# SETTINGS
# ==========================================

MODEL_PATH = "digit_alphabet_model.keras"

st.set_page_config(
    page_title="Handwriting Recognition AI",
    page_icon="✍️",
    layout="wide"
)

st.title("✍️ Handwriting Recognition AI")
st.write("Draw a digit (0-9) or a capital alphabet (A-Z).")


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):

    image = image.convert("L")
    img = np.array(image)

    if np.mean(img) > 127:
        img = 255 - img

    img[img < 40] = 0

    coords = np.argwhere(img > 0)

    if len(coords) == 0:
        return None

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    img = img[y_min:y_max + 1, x_min:x_max + 1]

    h, w = img.shape
    scale = 20 / max(h, w)

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    image = Image.fromarray(img)

    image = image.resize(
        (new_w, new_h),
        Image.Resampling.LANCZOS
    )

    canvas = np.zeros((28, 28), dtype=np.uint8)

    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2

    canvas[
        y_offset:y_offset + new_h,
        x_offset:x_offset + new_w
    ] = np.array(image)

    return canvas.astype("float32") / 255.0


# ==========================================
# LOAD EMNIST DATASET
# ==========================================

def load_emnist():

    st.info("Loading EMNIST Letters dataset...")

    train_ds, test_ds = tfds.load(
        "emnist/letters",
        split=["train", "test"],
        as_supervised=True
    )

    x_train_letters = []
    y_train_letters = []

    for images, labels in tfds.as_numpy(train_ds.batch(2048)):
        x_train_letters.append(images)
        y_train_letters.append(labels)

    x_test_letters = []
    y_test_letters = []

    for images, labels in tfds.as_numpy(test_ds.batch(2048)):
        x_test_letters.append(images)
        y_test_letters.append(labels)

    x_train_letters = np.concatenate(x_train_letters)
    y_train_letters = np.concatenate(y_train_letters)

    x_test_letters = np.concatenate(x_test_letters)
    y_test_letters = np.concatenate(y_test_letters)

    if x_train_letters.ndim == 4:
        x_train_letters = x_train_letters.squeeze(-1)

    if x_test_letters.ndim == 4:
        x_test_letters = x_test_letters.squeeze(-1)

    # EMNIST orientation transformation
    x_train_letters = np.flip(
        np.transpose(x_train_letters, (0, 2, 1)),
        axis=2
    )

    x_test_letters = np.flip(
        np.transpose(x_test_letters, (0, 2, 1)),
        axis=2
    )

    x_train_letters = (
        x_train_letters.astype("float32") / 255.0
    )

    x_test_letters = (
        x_test_letters.astype("float32") / 255.0
    )

    # Labels 1-26 become 10-35
    y_train_letters = y_train_letters.astype("int32") + 9
    y_test_letters = y_test_letters.astype("int32") + 9

    return (
        x_train_letters,
        y_train_letters,
        x_test_letters,
        y_test_letters
    )


# ==========================================
# BALANCE DATASET
# ==========================================

def balance_data(x, y, samples_per_class=4500):

    rng = np.random.default_rng(42)
    selected = []

    for class_id in range(36):

        indices = np.where(y == class_id)[0]

        count = min(samples_per_class, len(indices))

        if count == 0:
            continue

        chosen = rng.choice(
            indices,
            size=count,
            replace=False
        )

        selected.extend(chosen)

    selected = np.array(selected)
    rng.shuffle(selected)

    return x[selected], y[selected]


# ==========================================
# TRAIN CNN MODEL
# ==========================================

def train_model():

    st.info("Loading MNIST digit dataset...")

    (x_digits, y_digits), (
        x_digits_test,
        y_digits_test
    ) = tf.keras.datasets.mnist.load_data()

    x_digits = x_digits.astype("float32") / 255.0
    x_digits_test = x_digits_test.astype("float32") / 255.0

    (
        x_letters,
        y_letters,
        x_letters_test,
        y_letters_test
    ) = load_emnist()

    # Combine digits and alphabets
    x_train = np.concatenate(
        [x_digits, x_letters],
        axis=0
    )

    y_train = np.concatenate(
        [y_digits, y_letters],
        axis=0
    )

    x_test = np.concatenate(
        [x_digits_test, x_letters_test],
        axis=0
    )

    y_test = np.concatenate(
        [y_digits_test, y_letters_test],
        axis=0
    )

    st.info("Balancing training dataset...")

    x_train, y_train = balance_data(
        x_train,
        y_train,
        samples_per_class=4500
    )

    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)

    st.info("Building CNN model...")

    model = tf.keras.Sequential([

        tf.keras.layers.Input(shape=(28, 28, 1)),

        tf.keras.layers.Conv2D(
            32, (3, 3), activation="relu"
        ),

        tf.keras.layers.MaxPooling2D((2, 2)),

        tf.keras.layers.Conv2D(
            64, (3, 3), activation="relu"
        ),

        tf.keras.layers.MaxPooling2D((2, 2)),

        tf.keras.layers.Conv2D(
            128, (3, 3), activation="relu"
        ),

        tf.keras.layers.Flatten(),

        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Dense(
            128, activation="relu"
        ),

        tf.keras.layers.Dense(
            36, activation="softmax"
        )
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    st.info("Training CNN model. Please wait...")

    progress = st.progress(0)

    class ProgressCallback(tf.keras.callbacks.Callback):

        def on_epoch_end(self, epoch, logs=None):
            progress.progress((epoch + 1) / 8)

    model.fit(
        x_train,
        y_train,
        epochs=8,
        batch_size=128,
        validation_split=0.1,
        callbacks=[ProgressCallback()],
        verbose=1
    )

    st.info("Testing model...")

    loss, accuracy = model.evaluate(
        x_test,
        y_test,
        verbose=0
    )

    st.success(
        f"Model Test Accuracy: {accuracy * 100:.2f}%"
    )

    model.save(MODEL_PATH)

    return model


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def get_model():

    if os.path.exists(MODEL_PATH):
        return tf.keras.models.load_model(MODEL_PATH)

    return train_model()


with st.spinner("Loading AI Model..."):
    model = get_model()


# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict(image, mode):

    processed = preprocess_image(image)

    if processed is None:
        st.warning("Please draw a clear digit or alphabet.")
        return None

    input_image = processed.reshape(1, 28, 28, 1)

    prediction = model.predict(
        input_image,
        verbose=0
    )[0]

    if mode == "digit":

        selected_probs = prediction[:10].copy()
        selected_labels = list("0123456789")

    else:

        selected_probs = prediction[10:].copy()
        selected_labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

    total = np.sum(selected_probs)

    if total > 0:
        selected_probs = selected_probs / total

    index = int(np.argmax(selected_probs))

    result_data = {
        "result": selected_labels[index],
        "confidence": float(selected_probs[index] * 100),
        "processed": processed.copy(),
        "probabilities": selected_probs.copy()
    }

    return result_data


# ==========================================
# SHOW PREDICTION
# ==========================================

def show_prediction(result_data, mode):

    if result_data is None:
        return

    if mode == "digit":
        st.subheader("🔢 Digit Prediction Result")
    else:
        st.subheader("🔤 Alphabet Prediction Result")

    st.success(
        f"Prediction: {result_data['result']}"
    )

    st.info(
        f"Confidence: {result_data['confidence']:.2f}%"
    )

    st.image(
        result_data["processed"],
        width=120,
        caption="Processed Image"
    )

    selected_probs = result_data["probabilities"]

    # DIGIT PIE CHART
    if mode == "digit":

        st.subheader("0-9 Digits - Pie Chart")

        fig, ax = plt.subplots(
            figsize=(3.4, 2.8),
            constrained_layout=True
        )

        ax.pie(
            selected_probs,
            labels=list("0123456789"),
            autopct="%1.1f%%",
            startangle=90
        )

        ax.set_title("Digit Prediction Probability")

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # ALPHABET BAR CHART
    else:

        st.subheader("A-Z Alphabets - Bar Chart")

        fig, ax = plt.subplots(
            figsize=(5.0, 2.8),
            constrained_layout=True
        )

        ax.bar(
            list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
            selected_probs
        )

        ax.set_title("Alphabet Prediction Probability")
        ax.set_xlabel("Alphabets")
        ax.set_ylabel("Probability")
        ax.set_ylim(0, 1)

        ax.grid(
            axis="y",
            alpha=0.3
        )

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


# ==========================================
# TWO SEPARATE INPUT SCREENS
# ==========================================

digit_col, alphabet_col = st.columns(2, gap="large")


# ==========================================
# DIGIT INPUT SCREEN
# ==========================================

with digit_col:

    st.header("🔢 Digit Recognition")
    st.write("Draw only numbers from 0 to 9.")

    digit_canvas = st_canvas(
        fill_color="rgba(255, 255, 255, 0)",
        stroke_width=15,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=300,
        width=300,
        drawing_mode="freedraw",
        key="digit_canvas"
    )

    digit_result = None

    if st.button(
        "🔍 Predict Digit",
        key="digit_predict",
        use_container_width=True
    ):

        if digit_canvas.image_data is not None:

            rgba = digit_canvas.image_data.astype(np.uint8)
            drawing = Image.fromarray(rgba, mode="RGBA")

            background = Image.new(
                "RGBA",
                drawing.size,
                (0, 0, 0, 255)
            )

            background.alpha_composite(drawing)
            final_image = background.convert("RGB")

            digit_result = predict(final_image, "digit")

        else:
            st.warning("Please draw a digit first.")

    st.divider()
    st.subheader("Or Upload Digit Image")

    digit_upload = st.file_uploader(
        "Upload digit image",
        type=["png", "jpg", "jpeg"],
        key="digit_upload"
    )

    if digit_upload is not None:

        digit_image = Image.open(digit_upload).convert("RGB")

        st.image(
            digit_image,
            caption="Uploaded Digit",
            width=200
        )

        if st.button(
            "Predict Uploaded Digit",
            key="digit_upload_predict",
            use_container_width=True
        ):

            digit_result = predict(digit_image, "digit")

    show_prediction(digit_result, "digit")


# ==========================================
# ALPHABET INPUT SCREEN
# ==========================================

with alphabet_col:

    st.header("🔤 Alphabet Recognition")
    st.write("Draw only capital English letters from A to Z.")

    alphabet_canvas = st_canvas(
        fill_color="rgba(255, 255, 255, 0)",
        stroke_width=15,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=300,
        width=300,
        drawing_mode="freedraw",
        key="alphabet_canvas"
    )

    alphabet_result = None

    if st.button(
        "🔍 Predict Alphabet",
        key="alphabet_predict",
        use_container_width=True
    ):

        if alphabet_canvas.image_data is not None:

            rgba = alphabet_canvas.image_data.astype(np.uint8)
            drawing = Image.fromarray(rgba, mode="RGBA")

            background = Image.new(
                "RGBA",
                drawing.size,
                (0, 0, 0, 255)
            )

            background.alpha_composite(drawing)
            final_image = background.convert("RGB")

            alphabet_result = predict(final_image, "alphabet")

        else:
            st.warning("Please draw an alphabet first.")

    st.divider()
    st.subheader("Or Upload Alphabet Image")

    alphabet_upload = st.file_uploader(
        "Upload alphabet image",
        type=["png", "jpg", "jpeg"],
        key="alphabet_upload"
    )

    if alphabet_upload is not None:

        alphabet_image = Image.open(alphabet_upload).convert("RGB")

        st.image(
            alphabet_image,
            caption="Uploaded Alphabet",
            width=200
        )

        if st.button(
            "Predict Uploaded Alphabet",
            key="alphabet_upload_predict",
            use_container_width=True
        ):

            alphabet_result = predict(alphabet_image, "alphabet")

    show_prediction(alphabet_result, "alphabet")
