import os
import random
from functools import partial
import numpy as np
import timm
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from dataset import NutritionDataset, collate_fn, get_transforms
from model import NutritionModel
from config import Config
import sys
import time
from torch.optim.lr_scheduler import StepLR
from tqdm.auto import tqdm
import torchmetrics  


def seed_everything(seed: int):
    """Установка сидов для воспроизводимости"""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def set_requires_grad(module: nn.Module, unfreeze_pattern="", verbose=False):
    """Замораживание/разморозка слоев модели"""
    if len(unfreeze_pattern) == 0:
        for param in module.parameters():
            param.requires_grad = False
        return

    pattern = unfreeze_pattern.split("|")

    for name, param in module.named_parameters():
        if any([p in name for p in pattern]):
            param.requires_grad = True
            if verbose:
                print(f"Разморожен слой: {name}")
        else:
            param.requires_grad = False


def train_epoch(model, train_loader, optimizer, criterion, device, mae_metric, scheduler=None):
    """Обучение на одной эпохе"""
    model.train()
    total_loss = 0.0
    
    mae_metric.reset()
    
    pbar = tqdm(train_loader, desc="Training", leave=False)
    
    for batch_idx, batch in enumerate(pbar):
        inputs = {
            'input_ids': batch['input_ids'].to(device),
            'attention_mask': batch['attention_mask'].to(device),
            'image': batch['image'].to(device),
            'total_mass': batch['total_mass'].to(device)
        }
        calories = batch['calories'].to(device)

        # Forward pass
        optimizer.zero_grad()
        pred_calories = model(**inputs)
        loss = criterion(pred_calories, calories)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping для стабильности
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()

        total_loss += loss.item()
        mae_metric.update(pred_calories, calories)

        current_loss = total_loss / (batch_idx + 1)
        current_mae = mae_metric.compute()
        pbar.set_postfix({
            'Loss': f'{current_loss:.4f}',
            'MAE': f'{current_mae:.4f}'
        })
    
    if scheduler:
        scheduler.step()
    
    train_mae = mae_metric.compute().item()
    return total_loss / len(train_loader), train_mae

def validate(model, val_loader, criterion, device, mae_metric):
    """Валидация модели"""
    model.eval()
    total_loss = 0.0

    # Сброс метрики перед валидацией
    mae_metric.reset()

    # Прогресс-бар для валидации
    pbar = tqdm(val_loader, desc="Validation", leave=False,
                bar_format='{l_bar}{bar:20}{r_bar}{bar:-20b}')
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(pbar):
            inputs = {
                'input_ids': batch['input_ids'].to(device),
                'attention_mask': batch['attention_mask'].to(device),
                'image': batch['image'].to(device),
                'total_mass': batch['total_mass'].to(device)
            }
            calories = batch['calories'].to(device)

            pred_calories = model(**inputs)
            loss = criterion(pred_calories, calories)

            total_loss += loss.item()
            
            # ОБНОВЛЕНИЕ METRIC MAE 
            mae_metric.update(pred_calories, calories)

            # Обновляем прогресс-бар
            current_mae = mae_metric.compute()
            pbar.set_postfix({
                'MAE': f'{current_mae:.2f}'
            })

    # ВЫЧИСЛЯЕМ MAE и УМНОЖАЕМ НА std чтобы получить настоящие калории
    val_mae = mae_metric.compute().item()
    
    return total_loss / len(val_loader), val_mae

def train(config: Config, device, train_dataset, val_dataset):
    """Основная функция обучения"""
    seed_everything(config.SEED)
    
    os.makedirs(os.path.dirname(config.SAVE_PATH), exist_ok=True)

    calories_mean = train_dataset.calories_mean
    calories_std = train_dataset.calories_std
    print(f"📊 Нормализация калорий: mean={calories_mean:.1f}, std={calories_std:.1f}")

    # Инициализация модели
    print("🔄 Инициализация модели...")
    model = NutritionModel(config).to(device)
    tokenizer = AutoTokenizer.from_pretrained(config.TEXT_MODEL_NAME)

    # ЗАМОРОЗКА ТОЛЬКО ПЕРВЫХ СЛОЕВ
    print("🔓 АГРЕССИВНАЯ РАЗМОРОЗКА СЛОЕВ...")
    set_requires_grad(model.text_model, 
                     unfreeze_pattern=config.TEXT_MODEL_UNFREEZE, 
                     verbose=False)  # Включим verbose чтобы видеть что размораживается
    
    set_requires_grad(model.image_model, 
                     unfreeze_pattern=config.IMAGE_MODEL_UNFREEZE, 
                     verbose=False)

    # Оптимизатор с разными LR
    optimizer = AdamW([
        {'params': model.text_model.parameters(), 'lr': config.TEXT_LR},
        {'params': model.image_model.parameters(), 'lr': config.IMAGE_LR},
        {'params': model.text_proj.parameters(), 'lr': config.REGRESSOR_LR},
        {'params': model.image_proj.parameters(), 'lr': config.REGRESSOR_LR},
        {'params': model.mass_proj.parameters(), 'lr': config.REGRESSOR_LR},
        {'params': model.regressor.parameters(), 'lr': config.REGRESSOR_LR}
    ], weight_decay=config.WEIGHT_DECAY)

    # Планировщик обучения
    scheduler = StepLR(optimizer, step_size=config.SCHEDULER_STEP_SIZE, gamma=config.SCHEDULER_GAMMA)

    criterion = nn.L1Loss()

    mae_metric_train = torchmetrics.MeanAbsoluteError().to(device)
    mae_metric_val = torchmetrics.MeanAbsoluteError().to(device)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        collate_fn=partial(collate_fn, tokenizer=tokenizer)
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=partial(collate_fn, tokenizer=tokenizer)
    )

    # Обучение
    best_mae = float('inf')
    patience = 15  # Early stopping patience
    patience_counter = 0
    
    history = {'train_loss': [], 'val_loss': [], 'train_mae': [], 'val_mae': []}
    
    print("\n🚀 НАЧАЛО ОБУЧЕНИЯ С АГРЕССИВНОЙ РАЗМОРОЗКОЙ...")
    print("=" * 60)

    for epoch in range(config.EPOCHS):
        epoch_start = time.time()
        print(f"\nЭпоха {epoch+1}/{config.EPOCHS}")
        print("-" * 40)

        # Обучение со scheduler
        train_loss, train_mae = train_epoch(model, train_loader, optimizer, criterion, device, mae_metric_train, scheduler)
        
        # Валидация
        val_loss, val_mae = validate(model, val_loader, criterion, device, mae_metric_val)
        
        epoch_time = time.time() - epoch_start

        # Сохранение истории
        history['train_loss'].append(train_loss)
        history['train_mae'].append(train_mae)
        history['val_loss'].append(val_loss)
        history['val_mae'].append(val_mae)

        # Денормализуем MAE
        val_mae_real = val_mae * calories_std
        train_mae_real = train_mae * calories_std
        
        current_lr = scheduler.get_last_lr()[0] if scheduler else config.LEARNING_RATE
        
        print(f"Epoch {epoch+1}/{config.EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | Train MAE: {train_mae_real:.2f} | "
            f"Val Loss: {val_loss:.4f} | Val MAE: {val_mae_real:.2f} | "
            f"LR: {current_lr:.2e} | Time: {epoch_time:.1f}s")
        
        # Early stopping и сохранение лучшей модели
        if val_mae_real < best_mae:
            best_mae = val_mae_real
            torch.save(model.state_dict(), config.SAVE_PATH)
            patience_counter = 0
            print(f"✅ Новая лучшая модель сохранена! MAE: {val_mae_real:.2f} ккал")
        else:
            patience_counter += 1
            print(f"⏳ Patience: {patience_counter}/{patience}")
            
        if val_mae_real <= config.TARGET_MAE:
            print(f"🎯 Target MAE achieved! Stopping training.")
            break
            
        if patience_counter >= patience:
            print(f"🛑 Early stopping triggered after {epoch+1} epochs")
            break
                
        print("-" * 40)
    
    print("=" * 60)
    print(f"🏁 Обучение завершено!")
    print(f"🏆 Лучший MAE: {best_mae:.2f} ккал")
    print(f"🎯 Цель {'ДОСТИГНУТА ✅' if best_mae <= config.TARGET_MAE else 'НЕ ДОСТИГНУТА ❌'}")
    
    return history, best_mae