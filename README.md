# Waste_Scan
Розпізнавання та класифікація побутових відходів за фотографіями.

## Мета
Створити сервіс, у якому користувач завантажує фотографію
предмета й отримує передбачену категорію відходів.

## Датасет
Garbage Classification Dataset — Kaggle.

## Команда
- Фенюк Сергій — підготовка даних та оцінювання моделі.
- Чупирчук Роман — розробка й навчання нейромережі.
- Ходак Ярослав — Streamlit-застосунок та інтеграція моделі.

## План роботи
- [x] Аналіз і підготовка даних.
- [x] Навчання нейромережі.
<<<<<<< HEAD
- [x] Оцінювання якості.
- [x] Створення Streamlit-застосунку.
=======
- [ ] Оцінювання якості.
- [ ] Створення Streamlit-застосунку.
>>>>>>> Waste_Scan/main
- [ ] Підготовка презентації.

## Навчання базової CNN

Навчання використовує готові `splits/train.csv` та `splits/val.csv`. CSV містять
колонки `path,label`; шляхи відносні до кореня репозиторію. Фотографії з Kaggle
мають лежати в `data/raw/<class>/<file>`. Розподіл даних повторно не створюється.
Тестова вибірка залишається для фінального оцінювання після вибору моделі.

### Середовище

Перевірено на Python 3.12, PyTorch 2.14.1 та NVIDIA RTX 2050 (4 GB).
Для Windows із NVIDIA GPU:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

Для CPU встановіть залежності з `requirements.txt`; скрипт автоматично обере CPU,
якщо CUDA недоступна. У VS Code оберіть інтерпретатор `.venv` для Python і Jupyter.

У ноутбуці повторне навчання вимкнено за замовчуванням через
`RUN_TRAINING = False`: **Run All** виконує аналіз і показує збережені результати.
Щоб запустити нове навчання з ноутбука, явно встановіть `RUN_TRAINING = True`
та додайте до `TRAIN_COMMAND` параметр `--output-dir` з новою порожньою папкою.

### Запуск

Швидка перевірка всього конвеєра на 48 навчальних і 24 валідаційних фотографіях:

```powershell
.\.venv\Scripts\python.exe train.py --smoke-test
```

Результати цього запуску позначені `smoke_test: true` і не є оцінкою якості.
Повне навчання:

```powershell
.\.venv\Scripts\python.exe train.py --epochs 15 --batch-size 32 --device cuda
```

Для CPU використайте `--device cpu`. Для меншого використання пам'яті оберіть
`--batch-size 16`. За замовчуванням `--workers 0` підходить для Windows.
Скрипт показує прогрес кожні 100 батчів і підсумок кожної епохи.
Папка результатів має бути порожня. Для нового експерименту задайте іншу папку,
наприклад `--output-dir artifacts/baseline_cnn_v2`.

### Метод

- CNN навчається з нуля: чотири блоки Conv2d → BatchNorm → ReLU → MaxPool
  із 32, 64, 128 та 256 каналами; далі global average pooling, dropout і 12 виходів.
- Вхід: RGB, 128×128; нормалізація mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5].
- Лише train: випадкове горизонтальне віддзеркалення та поворот до 10 градусів.
- AdamW, learning rate 0.001, batch size 32, до 15 епох, seed 42.
- Модель обирається за validation macro F1, щоб кожен клас мав однакову вагу.
- Learning rate зменшується за відсутності покращення; early stopping — після
  5 епох без покращення. На CUDA застосовується mixed precision.

### Результати та передача моделі

Повне навчання записує в `artifacts/baseline_cnn/`:

- `best_model.pt` — ваги, порядок класів і параметри підготовки зображень;
- `metadata.json` — найкраща епоха, валідаційні метрики та параметри моделі;
- `config.json` — конфігурація, версія PyTorch і SHA-256 навчальних CSV;
- `history.csv` — loss, accuracy та macro F1 для train і validation;
- `training_curves.png` — графіки навчання.

Результати повного базового запуску наведено нижче. Фактичні метрики,
графік і висновки також додані до notebooks/research.ipynb.
Ваги `.pt` виключено з Git: передайте `best_model.pt` через спільний Google Drive
і додайте посилання до README. Графіки, CSV та metadata можна додати до Git.

Приклад для інтеграції в Streamlit:

```python
import torch
from PIL import Image
from model import load_classifier

model, transform, class_names = load_classifier("artifacts/baseline_cnn/best_model.pt")
image = Image.open("example.jpg")
with torch.inference_mode():
    probabilities = model(transform(image).unsqueeze(0)).softmax(dim=1)[0]
index = probabilities.argmax().item()
print(class_names[index], probabilities[index].item())
```

Функція завантаження використовує збережений порядок класів і ті самі
перетворення фотографій, що й валідація під час навчання.

## Базовий результат навчання

Повний запуск: 15 епох, 10,838 train / 2,328 validation,
найкраща епоха — 15.

| Валідаційна метрика | Значення |
|---|---:|
| Accuracy | 77.36% |
| Macro F1 | 0.7194 |
| Loss | 0.6833 |

![Криві навчання базової CNN](artifacts/baseline_cnn/training_curves.png)

Це валідаційні результати вибору моделі. Фінальне тестове оцінювання ще
належить виконати на splits/test.csv. Ваги:
artifacts/baseline_cnn/best_model.pt (передаються через Google Drive).
<<<<<<< HEAD

### Запуск застосунку

З кореневої папки репозиторію виконайте:
```powershell
python -m streamlit run app.py
```

Після запуску застосунок буде доступний у браузері за адресою:

http://localhost:8501

# Використання:

1. Відкрийте Streamlit-застосунок.

2. Завантажте фотографію одного предмета у форматі JPG, JPEG або PNG.

3. Перегляньте завантажене зображення.

4. Натисніть кнопку «Класифікувати відходи».

5. Перегляньте передбачену категорію та впевненість моделі.

6. За потреби перегляньте ймовірності для всіх категорій.

## Запуск перевірки:

```powershell
python test_prediction.py
```

Результати класифікації та значення впевненості порівнюються з результатами, отриманими у Streamlit-застосунку.
=======
>>>>>>> Waste_Scan/main
