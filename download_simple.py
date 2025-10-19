#!/usr/bin/env python3
"""
Скрипт для загрузки ЛЕГКИХ моделей
"""

import os
from transformers import AutoTokenizer, AutoModel
import timm
import torch

def main():
    print("🚀 Загружаем ЛЕГКИЕ модели...")
    
    # Создаем директории
    os.makedirs('models', exist_ok=True)
    os.makedirs('cache', exist_ok=True)
    
    # 1. MiniLM текстовые модели (очень легкие)
    light_text_models = [
        "microsoft/MiniLM-L6-H384-uncased",      # 80MB
        "microsoft/MiniLM-L12-H384-uncased",     # 120MB  
        "huawei-noah/TinyBERT_General_4L_312D",  # 55MB
    ]
    
    for model_name in light_text_models:
        try:
            print(f"📥 {model_name}...")
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name)
            
            local_name = model_name.replace('/', '_')
            model.save_pretrained(f"./cache/{local_name}")
            tokenizer.save_pretrained(f"./cache/{local_name}")
            print(f"✅ {local_name} - {sum(p.numel() for p in model.parameters()):,} параметров")
            
        except Exception as e:
            print(f"❌ {model_name}: {e}")
    
    # 2. Легкие image модели
    light_image_models = [
        "mobilenetv3_small_100",    # 2.5MB
        "mobilenetv3_large_100",    # 5.4MB
        "efficientnet_b0",          # 20MB
        "resnet18",                 # 45MB
    ]
    
    for model_name in light_image_models:
        try:
            print(f"📥 {model_name}...")
            model = timm.create_model(model_name, pretrained=True, num_classes=0)
            
            # Сохраняем только state_dict (меньше размер)
            torch.save(model.state_dict(), f"./cache/{model_name}.pth")
            
            # Получаем информацию о размере
            param_count = sum(p.numel() for p in model.parameters())
            print(f"✅ {model_name} - {param_count:,} параметров")
            
        except Exception as e:
            print(f"❌ {model_name}: {e}")
    
    print("🎉 Все легкие модели загружены!")

if __name__ == "__main__":
    main()