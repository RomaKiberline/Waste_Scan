from pathlib import Path

import streamlit as st
import torch
import pandas as pd

from PIL import Image, UnidentifiedImageError
from model import load_classifier


# ==========================================
# НАЛАШТУВАННЯ
# ==========================================

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "artifacts" / "baseline_cnn" / "best_model.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ==========================================
# НАЛАШТУВАННЯ СТОРІНКИ
# ==========================================

st.set_page_config(
    page_title="WasteScan | AI Waste Classifier",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==========================================
# CSS ДИЗАЙН
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #101C19;
    color: #E8F2ED;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

h1, h2, h3 {
    color: #E8F2ED !important;
}

p, label {
    color: #B8CCC2;
}

.hero {
    background: linear-gradient(135deg, #193D32, #102820);
    border: 1px solid #285344;
    border-radius: 22px;
    padding: 35px;
    margin-bottom: 30px;
}

.hero-title {
    font-size: 42px;
    font-weight: 800;
    color: #E8F2ED;
    margin-bottom: 8px;
}

.hero-subtitle {
    font-size: 17px;
    color: #B8CCC2;
    line-height: 1.6;
}

.section-title {
    font-size: 23px;
    font-weight: 700;
    margin-bottom: 15px;
    color: #E8F2ED;
}

.info-card {
    background-color: #192B25;
    border: 1px solid #2B473B;
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 15px;
}

.result-card {
    background: linear-gradient(135deg, #1D4536, #193328);
    border: 1px solid #39765A;
    border-radius: 18px;
    padding: 28px;
    margin-top: 15px;
    margin-bottom: 20px;
}

.result-category {
    font-size: 32px;
    font-weight: 800;
    color: #8DE0AE;
    margin: 8px 0;
}

.result-confidence {
    font-size: 18px;
    color: #C5E8D2;
}

.small-label {
    color: #91AA9D;
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 1px;
}

div.stButton > button {
    background-color: #55B77C;
    color: #10251B;
    border: none;
    border-radius: 12px;
    padding: 13px 25px;
    font-weight: 700;
    min-height: 48px;
    transition: 0.2s;
}

div.stButton > button:hover {
    background-color: #76D99D;
    color: #10251B;
    border: none;
}

div[data-testid="stFileUploader"] {
    background-color: #192B25;
    border: 1px dashed #4D8065;
    border-radius: 16px;
    padding: 15px;
}

div[data-testid="stImage"] {
    border-radius: 15px;
    overflow: hidden;
}

div[data-testid="stProgress"] > div > div {
    background-color: #55B77C;
}

hr {
    border-color: #294237;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# ЗАВАНТАЖЕННЯ МОДЕЛІ
# ==========================================

@st.cache_resource
def get_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Файл моделі не знайдено: {MODEL_PATH}"
        )

    model, transform, class_names = load_classifier(
        MODEL_PATH,
        device=DEVICE
    )

    return model, transform, class_names


# ==========================================
# ШАПКА ЗАСТОСУНКУ
# ==========================================

st.markdown("""
<div class="hero">
    <div class="hero-title">♻️ WasteScan</div>
    <div class="hero-subtitle">
        Розумна класифікація побутових відходів за допомогою
        згорткової нейронної мережі.
        <br>
        Завантаж фотографію предмета та дізнайся,
        до якої категорії відходів він належить.
    </div>
</div>
""", unsafe_allow_html=True)


# ==========================================
# ІНФОРМАЦІЯ ПРО МОДЕЛЬ
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <div class="small-label">Модель</div>
        <h3>WasteCNN</h3>
        <span>Convolutional Neural Network</span>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <div class="small-label">Категорії</div>
        <h3>12 класів</h3>
        <span>Побутові відходи</span>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="info-card">
        <div class="small-label">Обчислення</div>
        <h3>{DEVICE.upper()}</h3>
        <span>Пристрій для інференсу</span>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# ЗАВАНТАЖЕННЯ ФОТО
# ==========================================

st.markdown(
    '<div class="section-title">Завантаження зображення</div>',
    unsafe_allow_html=True
)

st.write(
    "Завантаж фотографію одного предмета. "
    "Для кращого результату використовуй чітке фото з хорошим освітленням."
)

uploaded_file = st.file_uploader(
    "Обери зображення",
    type=["jpg", "jpeg", "png"],
    help="Підтримуються формати JPG, JPEG та PNG."
)


# ==========================================
# ПОПЕРЕДНІЙ ПЕРЕГЛЯД
# ==========================================

image = None

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        image.verify()

        uploaded_file.seek(0)

        image = Image.open(uploaded_file)
        image.load()

        left, right = st.columns([1, 1])

        with left:
            st.markdown("#### Попередній перегляд")
            st.image(
                image,
                caption="Завантажене зображення",
                use_container_width=True
            )

        with right:
            st.markdown("#### Інформація про файл")

            st.markdown(f"""
            <div class="info-card">
                <div class="small-label">Назва файлу</div>
                <b>{uploaded_file.name}</b>
                <br><br>
                <div class="small-label">Розмір</div>
                <b>{image.size[0]} × {image.size[1]} px</b>
                <br><br>
                <div class="small-label">Формат</div>
                <b>{image.format or "Зображення"}</b>
            </div>
            """, unsafe_allow_html=True)

    except (UnidentifiedImageError, OSError, ValueError):
        st.error(
            "Не вдалося прочитати зображення. "
            "Спробуй завантажити інший JPG, JPEG або PNG файл."
        )
        image = None


# ==========================================
# КЛАСИФІКАЦІЯ
# ==========================================

st.markdown("---")

st.markdown(
    '<div class="section-title">Результат класифікації</div>',
    unsafe_allow_html=True
)

if image is None:
    st.info("Завантаж зображення, щоб розпочати класифікацію.")

elif st.button(
    "Класифікувати відходи",
    use_container_width=True
):

    try:
        with st.spinner("Аналізуємо зображення..."):

            model, transform, class_names = get_model()

            input_tensor = transform(image).unsqueeze(0).to(DEVICE)

            with torch.inference_mode():
                outputs = model(input_tensor)
                probabilities = torch.softmax(outputs, dim=1)[0]

            if not torch.isfinite(probabilities).all():
                raise ValueError(
                    "Модель повернула некоректні значення."
                )

            predicted_index = probabilities.argmax().item()

            predicted_class = class_names[predicted_index]

            confidence = probabilities[predicted_index].item() * 100

            probability_values = probabilities.cpu().tolist()

        st.success("Класифікацію успішно завершено!")

        st.markdown(f"""
        <div class="result-card">
            <div class="small-label">Передбачена категорія</div>
            <div class="result-category">{predicted_class}</div>
            <div class="result-confidence">
                Впевненість моделі: <b>{confidence:.2f}%</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Ймовірності всіх класів

        st.markdown("#### Ймовірності категорій")

        results_df = pd.DataFrame({
            "Категорія": class_names,
            "Ймовірність (%)": [
                value * 100 for value in probability_values
            ]
        })

        results_df = results_df.sort_values(
            by="Ймовірність (%)",
            ascending=False
        )

        chart_data = results_df.set_index("Категорія")[["Ймовірність (%)"]]

        st.bar_chart(
            chart_data,
            horizontal=True,
            height=450
        )

        with st.expander("Переглянути точні значення"):
            st.dataframe(
                results_df.style.format({
                    "Ймовірність (%)": "{:.2f}%"
                }),
                use_container_width=True,
                hide_index=True
            )

    except FileNotFoundError as error:
        st.error(str(error))

    except Exception as error:
        st.error(
            f"Під час класифікації виникла помилка: {error}"
        )


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown("""
<div style="text-align:center; color:#789487; padding:15px;">
    WasteScan · AI Waste Classification
    <br>
    Powered by PyTorch and Streamlit
</div>
""", unsafe_allow_html=True)
