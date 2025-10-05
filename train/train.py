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

    def train(self, num_epochs,save_dir=r"/home/zhouyuqing/Models/MoEBiomedVQA", save_pth_name='best_model.pth'):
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

class MOEVQATrainer:
    def __init__(self,model,train_loader,val_loader,
                 num_answers,device="cuda:0"):
        self.model=model.to(device)

        self.train_loader=train_loader
        self.val_loader=val_loader

        self.device=device
        self.num_answers=num_answers

        #损失函数和优化器
        self.criterion=nn.CrossEntropyLoss()
        self.optimizer=optim.AdamW(
            model.parameters(),
            lr=2e-5,
            weight_decay=0.01
        )
        self.scheduler=CosineAnnealingLR(self.optimizer,T_max=50)

        #训练记录
        self.train_losses=[]
        self.val_losses=[]
        self.val_accuracies=[]
        self.aux_losses=[]

    def train_epoch(self,epoch):
        self.model.train()

        total_loss = 0
        total_aux_loss=0
        progress_bar=tqdm(self.train_loader, desc=f'Epoch {epoch + 1} Training')

        for batch_idx,batch in enumerate(progress_bar):
            # 移动到设备
            pixel_values = batch['pixel_values'].to(self.device)
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)

            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model(pixel_values, input_ids, attention_mask)
            logits = outputs['logits']
            aux_loss = outputs['auxiliary_loss']

            # 计算总损失
            main_loss = self.criterion(logits, labels)
            loss = main_loss + aux_loss

            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += main_loss.item()
            total_aux_loss += aux_loss.item() if aux_loss > 0 else 0

            progress_bar.set_postfix({
                'main_loss': f'{main_loss.item():.4f}',
                'aux_loss': f'{aux_loss.item():.4f}' if aux_loss > 0 else '0.0000'
            })

        avg_loss = total_loss / len(self.train_loader)
        avg_aux_loss = total_aux_loss / len(self.train_loader)
        self.train_losses.append(avg_loss)
        self.aux_losses.append(avg_aux_loss)

        return avg_loss, avg_aux_loss

    def validate(self, epoch):
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            progress_bar = tqdm(self.val_loader, desc=f'Epoch {epoch+1} Validation')

            for batch in progress_bar:
                pixel_values = batch['pixel_values'].to(self.device)
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)

                outputs = self.model(pixel_values, input_ids, attention_mask)
                logits = outputs['logits']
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

    def analyze_expert_usage(self, dataloader):
        """分析专家使用情况"""
        self.model.eval()
        fusion_gate_weights = []
        classifier_gate_weights = []

        with torch.no_grad():
            for batch in dataloader:
                pixel_values = batch['pixel_values'].to(self.device)
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)

                outputs = self.model(pixel_values, input_ids, attention_mask)
                fusion_gate_weights.append(outputs['fusion_gate_weights'].cpu())
                classifier_gate_weights.append(outputs['classifier_gate_weights'].cpu())

        fusion_weights = torch.cat(fusion_gate_weights, dim=0)
        classifier_weights = torch.cat(classifier_gate_weights, dim=0)

        fusion_expert_usage = fusion_weights.mean(dim=0)
        classifier_expert_usage = classifier_weights.mean(dim=0)

        print("Expert Usage Analysis:")
        print(f"Fusion Experts: {fusion_expert_usage.tolist()}")
        print(f"Classifier Experts: {classifier_expert_usage.tolist()}")

        return fusion_expert_usage, classifier_expert_usage

    def train(self, num_epochs=50, save_path='best_moe_model.pth'):
        best_accuracy = 0

        print("Starting MOE-enhanced training...")
        for epoch in range(num_epochs):
            # 训练
            train_loss, aux_loss = self.train_epoch(epoch)

            # 验证
            val_loss, val_accuracy = self.validate(epoch)

            # 学习率调度
            self.scheduler.step()

            print(f'Epoch {epoch + 1}/{num_epochs}:')
            print(f'  Train Main Loss: {train_loss:.4f}')
            print(f'  Train Aux Loss: {aux_loss:.4f}')
            print(f'  Val Loss: {val_loss:.4f}')
            print(f'  Val Accuracy: {val_accuracy:.2f}%')
            print(f'  Learning Rate: {self.optimizer.param_groups[0]["lr"]:.2e}')

            # 每5个epoch分析专家使用情况
            if (epoch + 1) % 5 == 0:
                self.analyze_expert_usage(self.val_loader)

            # 保存最佳模型
            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_accuracy': val_accuracy,
                    'val_loss': val_loss,
                    'train_loss': train_loss,
                    'aux_loss': aux_loss
                }, save_path)
                print(f'  New best model saved with accuracy: {val_accuracy:.2f}%')

            print('-' * 50)

        print(f'Training completed. Best validation accuracy: {best_accuracy:.2f}%')
        return best_accuracy
