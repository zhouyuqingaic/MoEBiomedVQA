import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from tqdm import tqdm
import warnings
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
from typing import List,Tuple
from math import isfinite

def get_param_groups(
    model: torch.nn.Module,
    backbone_patterns: List[str] = None,
    head_patterns: List[str] = None,
) -> Tuple[list, list]:
    """
    基于“参数名包含的关键字”来分组:
      - 命中 backbone_patterns -> 归为 backbone
      - 否则 -> 归为 head
    你可以根据自己模型的命名规则调整默认 patterns
    """
    if backbone_patterns is None:
        backbone_patterns = [
            # 主干：优先匹配，最大限度兜住
            "visual.",  # 显式加点，避免误伤如 'text_feature_projection'
            "text.",  # 显式加点，保证 text.* 都进 backbone
            "image_encoder", "text_encoder", "clip",
            "model.", "encoder.", "vision",
            # === 新增，适配你的封装层级 ===
            "backbone.",          # 直接命中所有 *.backbone.*
            "main.backbone.",     # Ensembler 下的主模型主干
            "bypass.backbone.",   # （通常冻结）旁路主干
        ]

    if head_patterns is None:
        head_patterns = [
            # 你的新头/融合层
            "mhca_", "mhca_m2a",
            "linear_merge", "linear_merge_image",
            "text_feature_projection",
            "memo", "att_transform", "query_projection",
            "fusion", "classifier", "gate"
            # 去掉 "proj" 这个过于宽泛的词
        ]

    def _match(name: str, patterns: List[str]) -> bool:
        return any(p in name for p in patterns)

    backbone, head = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if _match(n, backbone_patterns):
            backbone.append(p)
        elif _match(n, head_patterns):
            head.append(p)
        else:
            # 默认策略：不匹配到任何 pattern 的参数放到 head（更安全）
            head.append(p)

    # 打印一下分组信息，防止分错
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    b_params = sum(p.numel() for p in backbone)
    h_params = sum(p.numel() for p in head)
    print(f"[Param Groups] total={total:,}  backbone={b_params:,}  head={h_params:,}")

    # 若 backbone 为空，多半是 pattern 没匹配到；提醒你检查
    if len(backbone) == 0:
        print("[WARN] No backbone params matched. "
              "Please adjust backbone_patterns in get_param_groups().")
    return backbone, head


class UnifiedVQATrainer:
    def __init__(self, model, train_loader, val_loader, num_answers,
                 device="cuda", freeze_backbone_epochs=5,
                 aux_weight=0.1, use_amp=True):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_answers = num_answers
        self.device = device
        self.aux_weight = aux_weight
        self.use_amp = use_amp

        # 分组 + 先冻结（来自你现有实现）
        backbone_params, head_params = get_param_groups(self.model)
        self.freeze_backbone_epochs = freeze_backbone_epochs
        for p in backbone_params:
            p.requires_grad = False

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW([
            {'params': backbone_params, 'lr': 5e-6, 'weight_decay': 1e-5},
            {'params': head_params,     'lr': 2e-4, 'weight_decay': 1e-4},
        ])
        # 初始化
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)

        self.train_losses, self.val_losses, self.val_accs, self.aux_losses = [], [], [], []

    # 统一解析模型输出：支持 dict 或 tuple
    def _parse_outputs(self, outputs):
        if isinstance(outputs, dict):
            logits = outputs['logits']
            aux = outputs.get('auxiliary_loss', torch.tensor(0.0, device=logits.device))
            fusion_probs = outputs.get('fusion_gate_weights', None)
            cls_probs = outputs.get('classifier_gate_weights', None)
        else:
            # 兼容 (logits, fusion_probs) 样式
            logits, fusion_probs = outputs
            aux = torch.tensor(0.0, device=logits.device)
            cls_probs = None
        return logits, aux, fusion_probs, cls_probs

    def _maybe_set_gate_temperature(self, epoch, num_epochs, t0=2.5, t1=1.0):
        # 如果模型提供了 setter，则退火门控温度；否则忽略
        if hasattr(self.model, "set_gate_temperature"):
            tau = t1 + (t0 - t1) * max(0, (num_epochs - 1 - epoch)) / max(1, num_epochs - 1)
            self.model.set_gate_temperature(float(tau))

    def train_epoch(self, epoch, num_epochs):
        self.model.train()
        self._maybe_set_gate_temperature(epoch, num_epochs)

        total_main, total_aux = 0.0, 0.0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1} Training")
        for batch in pbar:
            pixel_values = batch['pixel_values'].to(self.device)
            input_ids     = batch['input_ids'].to(self.device)
            attention_mask= batch['attention_mask'].to(self.device)
            labels        = batch['labels'].to(self.device)

            self.optimizer.zero_grad(set_to_none=True)

            # 前向
            with torch.amp.autocast('cuda', enabled=self.use_amp):
                outputs = self.model(pixel_values, input_ids, attention_mask)
                logits, aux, _, _ = self._parse_outputs(outputs)
                main = self.criterion(logits, labels)
                loss = main + self.aux_weight * aux

            self.scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            m, a = float(main.detach().cpu()), float(aux.detach().cpu())
            total_main += m; total_aux += max(a, 0.0)
            pbar.set_postfix(main=f"{m:.4f}", aux=f"{a:.4f}")

        return total_main/len(self.train_loader), total_aux/len(self.train_loader)

    @torch.no_grad()
    def validate(self, epoch):
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0
        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch+1} Validation")
        for batch in pbar:
            pixel_values = batch['pixel_values'].to(self.device)
            input_ids     = batch['input_ids'].to(self.device)
            attention_mask= batch['attention_mask'].to(self.device)
            labels        = batch['labels'].to(self.device)

            # with torch.cuda.amp.autocast(enabled=self.use_amp):
            with torch.amp.autocast('cuda', enabled=self.use_amp):
                outputs = self.model(pixel_values, input_ids, attention_mask)
                logits, _, _, _ = self._parse_outputs(outputs)
                loss = self.criterion(logits, labels)

            total_loss += float(loss.detach().cpu())
            pred = logits.argmax(dim=1)
            correct += int((pred == labels).sum().item())
            total   += int(labels.size(0))
            pbar.set_postfix(loss=f"{loss:.4f}", acc=f"{100*correct/total:.2f}%")

        return total_loss/len(self.val_loader), 100.0*correct/max(total,1)

    def train(self, num_epochs=300, save_path="checkpoints/best.pth"):
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        # scheduler = CosineAnnealingLR(self.optimizer, T_max=num_epochs)

        warmup_epochs = 10  # 也可设为 5
        warmup = LinearLR(
            self.optimizer,
            start_factor=0.01,  # 从 1% 线性抬到 100%
            end_factor=1.0,
            total_iters=warmup_epochs
        )
        cosine = CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, num_epochs - warmup_epochs)
        )
        scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_epochs]
        )

        best_acc = 0.0
        for epoch in range(num_epochs):
            # 渐进解冻
            if epoch == self.freeze_backbone_epochs:
                for g in self.optimizer.param_groups:
                    for p in g['params']:
                        p.requires_grad = True
                # 轻抬 backbone LR
                self.optimizer.param_groups[0]['lr'] = 1e-5

            tr_main, tr_aux = self.train_epoch(epoch, num_epochs)
            val_loss, val_acc = self.validate(epoch)
            scheduler.step()

            self.train_losses.append(tr_main); self.aux_losses.append(tr_aux)
            self.val_losses.append(val_loss);  self.val_accs.append(val_acc)

            print(f"Epoch {epoch+1}/{num_epochs} | "
                  f"train_main {tr_main:.4f} | train_aux {tr_aux:.4f} | "
                  f"val_loss {val_loss:.4f} | val_acc {val_acc:.2f}% | "
                  f"lr {self.optimizer.param_groups[0]['lr']:.2e}")

            if isfinite(val_acc) and val_acc > best_acc:
                best_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_accuracy': val_acc,
                    'val_loss': val_loss
                }, save_path)
                print(f"[best] saved to {save_path} ({best_acc:.2f}%)")

        print(f"Training done. Best acc = {best_acc:.2f}%")
        return best_acc