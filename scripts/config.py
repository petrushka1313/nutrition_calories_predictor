import os

class Config:
    # Пути к данным
    DATA_PATH = "data/"
    INGREDIENTS_CSV = os.path.join(DATA_PATH, "ingredients.csv")
    DISH_CSV = os.path.join(DATA_PATH, "dish.csv")
    IMAGES_DIR = os.path.join(DATA_PATH, "images")
    
    # 🎯 ВЫБРАННЫЕ МОДЕЛИ
    IMAGE_MODEL_NAME = "efficientnet_b0"  # 20MB, Apache 2.0
    TEXT_MODEL_NAME = "huawei-noah/TinyBERT_General_4L_312D"  # 55MB, Apache 2.0
    
    # Параметры модели (увеличим емкость)
    HIDDEN_DIM = 512  # Увеличили для лучшего обучения
    DROPOUT = 0.2  # Уменьшили для лучшего обучения
    
    # Обучение
    SEED = 44
    BATCH_SIZE = 16  # Уменьшили для стабильности на CPU
    EPOCHS = 150
    LEARNING_RATE = 2e-4  # Увеличили learning rate
    WEIGHT_DECAY = 1e-5  # Уменьшили регуляризацию
    
    # Разморозка слоев для TinyBERT (4 слоя)
    TEXT_MODEL_UNFREEZE = "encoder.layer.1|encoder.layer.2|encoder.layer.3|pooler"
    # Разморозка для EfficientNet
    IMAGE_MODEL_UNFREEZE = "blocks.3|blocks.4|blocks.5|blocks.6|conv_head|bn2"
    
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