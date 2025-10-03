import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')



class VQATrainer:
    def __init__(self, model, train_loader, val_loader, num_answers, device='cuda'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_answers = num_answers


        # 损失函数和优化器
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],  # 只优化需要梯度的参数
            lr=2e-5,
            weight_decay=2e-6
        )
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=50)

        # 训练记录
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        progress_bar = tqdm(self.train_loader, desc=f'Epoch {epoch + 1} Training')

        for batch_idx, batch in enumerate(progress_bar):
            # 移动到设备
            pixel_values = batch['pixel_values'].to(self.device)
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)

            # 前向传播
            self.optimizer.zero_grad()
            logits, _ = self.model(pixel_values, input_ids, attention_mask)
            loss = self.criterion(logits, labels)

            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_loss = total_loss / len(self.train_loader)
        self.train_losses.append(avg_loss)
        return avg_loss

    def validate(self, epoch):
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            progress_bar = tqdm(self.val_loader, desc=f'Epoch {epoch + 1} Validation')

            for batch in progress_bar:
                pixel_values = batch['pixel_values'].to(self.device)
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)

                logits, _ = self.model(pixel_values, input_ids, attention_mask)
                loss = self.criterion(logits, labels)

                total_loss += loss.item()
                _, predicted = torch.max(logits, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

                accuracy = 100 * correct / total
                progress_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{accuracy:.2f}%'
                })

        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100 * correct / total

        self.val_losses.append(avg_loss)
        self.val_accuracies.append(accuracy)

        return avg_loss, accuracy

    def train(self, num_epochs=50,save_dir=r"/home/zhouyuqing/Models/MoEBiomedVQA", save_pth_name='best_model.pth'):
        best_accuracy = 0

        print("Starting training...")
        for epoch in range(num_epochs):
            # 训练
            train_loss = self.train_epoch(epoch)

            # 验证
            val_loss, val_accuracy = self.validate(epoch)

            # 学习率调度
            self.scheduler.step()

            print(f'Epoch {epoch + 1}/{num_epochs}:')
            print(f'  Train Loss: {train_loss:.4f}')
            print(f'  Val Loss: {val_loss:.4f}')
            print(f'  Val Accuracy: {val_accuracy:.2f}%')
            print(f'  Learning Rate: {self.optimizer.param_groups[0]["lr"]:.2e}')

            # 保存最佳模型
            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_accuracy': val_accuracy,
                    'val_loss': val_loss
                }, os.path.join(save_dir,save_pth_name))
                print(f'  New best model saved with accuracy: {val_accuracy:.2f}%')

            print('-' * 50)

        print(f'Training completed. Best validation accuracy: {best_accuracy:.2f}%')
        return best_accuracy

