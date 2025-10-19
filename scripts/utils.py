import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
import torch


def plot_training_history(history):
    """Визуализация истории обучения"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss
    ax1.plot(history['train_loss'], label='Train Loss')
    ax1.plot(history['val_loss'], label='Val Loss')
    ax1.set_title('Loss during training')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # MAE
    ax2.plot(history['train_mae'], label='Train MAE')
    ax2.plot(history['val_mae'], label='Val MAE')
    ax2.axhline(y=50, color='r', linestyle='--', label='Target MAE')
    ax2.set_title('MAE during training')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('MAE')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()


def evaluate_model(model, data_loader, device, tokenizer):
    """Оценка модели на данных"""
    model.eval()
    all_predictions = []
    all_targets = []
    all_dish_ids = []
    
    with torch.no_grad():
        for batch in data_loader:
            inputs = {
                'input_ids': batch['input_ids'].to(device),
                'attention_mask': batch['attention_mask'].to(device),
                'image': batch['image'].to(device)
            }
            calories = batch['calories'].numpy()
            
            pred_calories = model(**inputs).cpu().numpy()
            
            all_predictions.extend(pred_calories)
            all_targets.extend(calories)
            all_dish_ids.extend(batch['dish_ids'])
    
    # Расчет метрик
    mae = mean_absolute_error(all_targets, all_predictions)
    mse = mean_squared_error(all_targets, all_predictions)
    rmse = np.sqrt(mse)
    
    return {
        'mae': mae,
        'mse': mse, 
        'rmse': rmse,
        'predictions': np.array(all_predictions),
        'targets': np.array(all_targets),
        'dish_ids': all_dish_ids
    }


def plot_predictions_vs_actual(results):
    """Визуализация предсказаний vs реальных значений"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Scatter plot
    ax1.scatter(results['targets'], results['predictions'], alpha=0.6)
    max_val = max(results['targets'].max(), results['predictions'].max())
    ax1.plot([0, max_val], [0, max_val], 'r--', alpha=0.8)
    ax1.set_xlabel('Actual Calories')
    ax1.set_ylabel('Predicted Calories')
    ax1.set_title(f'Predictions vs Actual\nMAE: {results["mae"]:.2f}')
    ax1.grid(True)
    
    # Error distribution
    errors = np.abs(results['predictions'] - results['targets'])
    ax2.hist(errors, bins=50, alpha=0.7, edgecolor='black')
    ax2.axvline(x=50, color='r', linestyle='--', label='Target MAE')
    ax2.set_xlabel('Absolute Error (calories)')
    ax2.set_ylabel('Count')
    ax2.set_title('Error Distribution')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()