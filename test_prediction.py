from pathlib import Path

import torch
from PIL import Image

from model import load_classifier


# Шляхи до файлів
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "artifacts" / "baseline_cnn" / "best_model.pt"

# Вкажи шлях до фотографії, яку тестував у Streamlit
IMAGE_PATH = BASE_DIR / "test_image.jpg"


def predict_image(image_path, model, transform, class_names, device):
    """Виконує класифікацію фотографії."""

    image = Image.open(image_path)

    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    predicted_index = probabilities.argmax().item()

    return (
        class_names[predicted_index],
        probabilities[predicted_index].item() * 100,
        probabilities.cpu().tolist(),
    )


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Завантаження моделі
    model, transform, class_names = load_classifier(
        MODEL_PATH,
        device=device,
    )

    # Передбачення
    category, confidence, probabilities = predict_image(
        IMAGE_PATH,
        model,
        transform,
        class_names,
        device,
    )

    print("\n===== CNN PREDICTION =====")
    print(f"Device: {device}")
    print(f"Predicted category: {category}")
    print(f"Confidence: {confidence:.2f}%")

    print("\nAll class probabilities:")

    for name, probability in zip(class_names, probabilities):
        print(f"{name}: {probability * 100:.2f}%")


if __name__ == "__main__":
    main()
