import torch
from torch.utils.data import Dataset
from PIL import Image
import timm
import numpy as np
import pandas as pd
from transformers import AutoTokenizer
import albumentations as A
from albumentations.pytorch import ToTensorV2
import os
from config import Config


class NutritionDataset(Dataset):
    def __init__(self, config: Config, transforms, ds_type="train"):
        # Загрузка данных
        self.dishes_df = pd.read_csv(config.DISH_CSV)
        self.ingredients_df = pd.read_csv(config.INGREDIENTS_CSV)
        
        # Фильтрация по сплиту
        if ds_type == "train":
            self.df = self.dishes_df[self.dishes_df['split'] == 'train'].reset_index(drop=True)
        else:
            self.df = self.dishes_df[self.dishes_df['split'] == 'test'].reset_index(drop=True)
            
        # Создание словаря ингредиентов
        self.ingr_dict = dict(zip(self.ingredients_df['id'], self.ingredients_df['ingr']))
        
        # Модели и трансформации
        self.image_cfg = timm.get_pretrained_cfg(config.IMAGE_MODEL_NAME)
        self.tokenizer = AutoTokenizer.from_pretrained(config.TEXT_MODEL_NAME)
        self.transforms = transforms
        self.images_dir = config.IMAGES_DIR

        # статистика для нормализации
        self.calories_mean = self.df['total_calories'].mean()
        self.calories_std = self.df['total_calories'].std()
        self.mass_mean = self.df['total_mass'].mean() 
        self.mass_std = self.df['total_mass'].std()
        
        print(f"📊 Статистика калорий: mean={self.calories_mean:.1f}, std={self.calories_std:.1f}")
        print(f"📊 Статистика массы: mean={self.mass_mean:.1f}, std={self.mass_std:.1f}")

    def __len__(self):
        return len(self.df)

    def _get_ingredients_text(self, ingredients_str):
        """Преобразует ID ингредиентов в текст"""
        ingr_ids = ingredients_str.split(';')
        ingr_texts = [self.ingr_dict.get(int(ingr_id.split('_')[1]), '') for ingr_id in ingr_ids]
        return ', '.join([ingr for ingr in ingr_texts if ingr])

    def __getitem__(self, idx):
        # Получение данных
        dish_id = self.df.loc[idx, "dish_id"]
        total_calories = self.df.loc[idx, "total_calories"]
        ingredients_str = self.df.loc[idx, "ingredients"]
        total_mass = self.df.loc[idx, "total_mass"]
        
        # Текст ингредиентов
        text = self._get_ingredients_text(ingredients_str)
        
        # Загрузка изображения
        img_path = os.path.join(self.images_dir, dish_id, "rgb.png")
        try:
            image = Image.open(img_path).convert('RGB')
            image = np.array(image)
        except:
            # Заглушка если изображение не найдено
            image = np.random.randint(0, 255, 
                                    (self.image_cfg.input_size[1], 
                                     self.image_cfg.input_size[2], 
                                     self.image_cfg.input_size[0]), 
                                    dtype=np.uint8)

        # Применение трансформаций
        image = self.transforms(image=image)["image"]

        normalized_calories = (total_calories - self.calories_mean) / self.calories_std
        normalized_mass = (total_mass - self.mass_mean) / self.mass_std
        
        return {
            "calories": normalized_calories,  # НОРМАЛИЗОВАННЫЕ
            "total_mass": normalized_mass,    # НОРМАЛИЗОВАННЫЕ
            "image": image,
            "text": text,
            "dish_id": dish_id
        }


def collate_fn(batch, tokenizer):
    """Функция для объединения данных в батчи"""
    texts = [item["text"] for item in batch]
    images = torch.stack([item["image"] for item in batch])
    calories = torch.FloatTensor([item["calories"] for item in batch])
    dish_ids = [item["dish_id"] for item in batch]
    total_masses = torch.FloatTensor([item["total_mass"] for item in batch]) 

    # Токенизация текста
    tokenized_input = tokenizer(
        texts,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=128
    )

    return {
        "calories": calories,
        "image": images,
        "input_ids": tokenized_input["input_ids"],
        "attention_mask": tokenized_input["attention_mask"],
        "dish_ids": dish_ids,
        "total_mass": total_masses
    }


def get_transforms():
    config = Config()
    """Трансформации для изображений"""
    cfg = timm.get_pretrained_cfg(config.IMAGE_MODEL_NAME)

    train_transform = A.Compose(
        [
            A.SmallestMaxSize(
                max_size=max(cfg.input_size[1], cfg.input_size[2]), p=1.0),
            A.RandomCrop(
                height=cfg.input_size[1], width=cfg.input_size[2], p=1.0),
            A.Affine(scale=(0.8, 1.2),
                     rotate=(-15, 15),
                     translate_percent=(-0.1, 0.1),
                     shear=(-10, 10),
                     fill=0,
                     p=0.8),
            A.CoarseDropout(
                num_holes_range=(2, 8),
                hole_height_range=(int(0.07 * cfg.input_size[1]),
                                       int(0.15 * cfg.input_size[1])),
                hole_width_range=(int(0.1 * cfg.input_size[2]),
                                      int(0.15 * cfg.input_size[2])),fill=0,p=0.5),
            A.ColorJitter(brightness=0.2,
                          contrast=0.2,
                          saturation=0.2,
                          hue=0.1,p=0.7),
            A.Normalize(mean=cfg.mean, std=cfg.std),
            A.ToTensorV2(p=1.0)
            ],
            seed=config.SEED,
        )
    val_transform = A.Compose(
        [
            A.SmallestMaxSize(
                max_size=max(cfg.input_size[1], cfg.input_size[2]), p=1.0),
            A.CenterCrop(
                height=cfg.input_size[1], width=cfg.input_size[2], p=1.0),
            A.Normalize(mean=cfg.mean, std=cfg.std),
            A.ToTensorV2(p=1.0)
        ],
        seed=42,
        )

    return train_transform, val_transform