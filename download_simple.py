#!/usr/bin/env python3
"""
Простой скрипт для загрузки только основных моделей
"""

import os
from transformers import AutoTokenizer, AutoModel
import timm
import torch

def main():
    print("🚀 Загружаем основные модели...")
    
    # Создаем директории
    os.makedirs('cache', exist_ok=True)
    
    # 1. BERT модель
    print("📥 BERT-base...")
    try:
        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        model = AutoModel.from_pretrained("bert-base-uncased")
        model.save_pretrained("./cache/bert_base_uncased")
        tokenizer.save_pretrained("./cache/bert_base_uncased")
        print("✅ BERT загружен")
    except Exception as e:
        print(f"❌ BERT: {e}")
    
    # 2. EfficientNet модель
    print("📥 EfficientNet-b0...")
    try:
        model = timm.create_model("tf_efficientnet_b0", pretrained=True, num_classes=0)
        torch.save(model.state_dict(), "./cache/efficientnet_b0.pth")
        print("✅ EfficientNet загружен")
    except Exception as e:
        print(f"❌ EfficientNet: {e}")
    
    print("🎉 Загрузка завершена!")

if __name__ == "__main__":
    main()