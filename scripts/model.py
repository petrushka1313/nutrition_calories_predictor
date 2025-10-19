import torch
import torch.nn as nn
import timm
from transformers import AutoModel


class NutritionModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Текстовая модель - РАЗМОРАЖИВАЕМ БОЛЬШЕ СЛОЕВ
        self.text_model = AutoModel.from_pretrained(config.TEXT_MODEL_NAME)
        
        # Визуальная модель - РАЗМОРАЖИВАЕМ БОЛЬШЕ СЛОЕВ
        self.image_model = timm.create_model(
            config.IMAGE_MODEL_NAME,
            pretrained=True,
            num_classes=0
        )

        # Получаем реальные размеры фичей
        text_feat_size = self.text_model.config.hidden_size  # 768 для BERT
        image_feat_size = self.image_model.num_features      # 1280 для EfficientNet-b0
        
        print(f"📊 Размеры фичей: text={text_feat_size}, image={image_feat_size}")
        
        # УВЕЛИЧИВАЕМ ЕМКОСТЬ ПРОЕКЦИЙ
        self.text_proj = nn.Sequential(
            nn.Linear(self.text_model.config.hidden_size, config.HIDDEN_DIM),
            nn.BatchNorm1d(config.HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.HIDDEN_DIM, config.HIDDEN_DIM // 2),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT)
        )
        
        self.image_proj = nn.Sequential(
            nn.Linear(self.image_model.num_features, config.HIDDEN_DIM),
            nn.BatchNorm1d(config.HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.HIDDEN_DIM, config.HIDDEN_DIM // 2),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT)
        )
        
        self.mass_proj = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, config.HIDDEN_DIM // 4),
            nn.ReLU()
        )
        regressor_input_size = config.HIDDEN_DIM + (config.HIDDEN_DIM // 4)

        # УСИЛИВАЕМ РЕГРЕССОР
        self.regressor = nn.Sequential(
            nn.Linear(regressor_input_size, config.HIDDEN_DIM),
            nn.BatchNorm1d(config.HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(config.HIDDEN_DIM, config.HIDDEN_DIM // 2),
            nn.BatchNorm1d(config.HIDDEN_DIM // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(config.HIDDEN_DIM // 2, config.HIDDEN_DIM // 4),
            nn.ReLU(),
            
            nn.Linear(config.HIDDEN_DIM // 4, 1)
        )

        self._init_weights()
        print(f"✅ Модель инициализирована. Вход регрессора: {regressor_input_size}")

    def _init_weights(self):
        """Инициализация весов регрессора методом Xavier."""
        for module in self.regressor:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, input_ids, attention_mask, image, total_mass):
        # Текстовая ветка
        text_features = self.text_model(
            input_ids=input_ids, 
            attention_mask=attention_mask
        ).last_hidden_state[:, 0, :]  # [CLS] токен
        
        # Визуальная ветка
        image_features = self.image_model(image)
        
        # Проекция в общее пространство
        text_emb = self.text_proj(text_features)
        image_emb = self.image_proj(image_features)

        mass_emb = self.mass_proj(total_mass.unsqueeze(1))
        
        # Объединение признаков
        combined = torch.cat([text_emb, image_emb, mass_emb], dim=1)
        
        # Предсказание калорийности
        calories_pred = self.regressor(combined)
        
        return calories_pred.squeeze()
    
    def get_trainable_parameters(self):
        """Возвращает количество обучаемых параметров."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total_params, trainable_params