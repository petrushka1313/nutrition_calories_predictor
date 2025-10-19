import os

class Config:
    # Пути к данным
    DATA_PATH = "data/"
    INGREDIENTS_CSV = os.path.join(DATA_PATH, "ingredients.csv")
    DISH_CSV = os.path.join(DATA_PATH, "dish.csv")
    IMAGES_DIR = os.path.join(DATA_PATH, "images")
    
    # Модели (более легкие для CPU)
    IMAGE_MODEL_NAME = "tf_efficientnet_b0"  # Хорошо для CPU
    TEXT_MODEL_NAME = "bert-base-uncased"
    
    # Параметры модели (увеличим емкость)
    HIDDEN_DIM = 512  # Увеличили для лучшего обучения
    DROPOUT = 0.2  # Уменьшили для лучшего обучения
    
    # Обучение
    SEED = 44
    BATCH_SIZE = 16  # Уменьшили для стабильности на CPU
    EPOCHS = 150
    LEARNING_RATE = 2e-4  # Увеличили learning rate
    WEIGHT_DECAY = 1e-5  # Уменьшили регуляризацию
    
    # Стратегия разморозки (БОЛЕЕ АГРЕССИВНАЯ)
    TEXT_MODEL_UNFREEZE = "encoder.layer.7|encoder.layer.8|encoder.layer.9|encoder.layer.10|encoder.layer.11|pooler"
    IMAGE_MODEL_UNFREEZE = "blocks.3|blocks.4|blocks.5|blocks.6|conv_head|bn2|classifier"
    
    # Разные learning rates (БОЛЕЕ АГРЕССИВНЫЕ)
    TEXT_LR = 5e-5
    IMAGE_LR = 1e-4
    REGRESSOR_LR = 3e-4
    
    # Планировщик обучения
    SCHEDULER_STEP_SIZE = 20
    SCHEDULER_GAMMA = 0.8
    
    # Сохранение модели
    SAVE_PATH = "models/best_model.pth"
    
    # Целевая метрика
    TARGET_MAE = 50.0

config = Config()