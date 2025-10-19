import os

class Config:
    # Пути к данным
    DATA_PATH = "data/"
    INGREDIENTS_CSV = os.path.join(DATA_PATH, "ingredients.csv")
    DISH_CSV = os.path.join(DATA_PATH, "dish.csv")
    IMAGES_DIR = os.path.join(DATA_PATH, "images")
    
    # Модели
    # TEXT_MODEL_NAME = "bert-base-uncased"
    # IMAGE_MODEL_NAME = "resnet50"
    IMAGE_MODEL_NAME = "tf_efficientnet_b0"
    TEXT_MODEL_NAME = "huawei-noah/TinyBERT_General_4L_312D"
    
    
    # Параметры модели
    HIDDEN_DIM = 512
    DROPOUT = 0.3
    
    # Обучение
    SEED = 42
    BATCH_SIZE = 32
    EPOCHS = 100
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 0.01
    
    # Заморозка слоев
    TEXT_MODEL_UNFREEZE = "encoder.layer.10|encoder.layer.11|pooler"
    IMAGE_MODEL_UNFREEZE = "blocks.5|blocks.6|conv_head|bn2"
    
    # Разные learning rates
    TEXT_LR = 1e-5
    IMAGE_LR = 1e-5
    REGRESSOR_LR = 1e-4
    
    # Сохранение модели
    SAVE_PATH = "models/best_model.pth"
    
    # Целевая метрика
    TARGET_MAE = 50.0

# Создаем экземпляр конфигурации
config = Config()