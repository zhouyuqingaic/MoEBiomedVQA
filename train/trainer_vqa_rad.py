# -*- coding: utf-8 -*-
"""
重构版 VQA-RAD 训练脚本（中文注释 + 中文日志输出）
------------------------------------------------
目标
- 让训练主流程更清晰：配置 → 数据 → 模型 → 训练 → 验证；
- 保留你们原有功能（AMP、门控温度退火、只训练头部、EXTREME 专家组合、Top-K 稀疏路由、辅助损失等）；
- 代码注释与日志输出全部中文化，便于团队协作与排障。

运行方式
- 本文件不再使用命令行参数解析（argparse）。
- 你可以直接在 main() 中修改 args 字典来配置：
    args = {
        "json": "/path/VQA_RAD_Dataset_Public.json",
        "images": "/path/Images",
        "backbone": "/home/zhouyuqing/Models/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        "save_dir": "/home/zhouyuqing/Models/MoEBiomedVQA",
        "epochs": 600,
        "batch": 32,
        "extreme": True,              # 是否启用 EXTREME 专家大集合
        "compute_only_topk": True     # 仅计算 Top-K 路由的专家
    }

备注
- 默认“只训练头部”，冻结 BiomedCLIP 主干，避免灾难性遗忘；
- 验证阶段启用 eval_temperature 做温度缩放以提升校准，不影响 argmax；
- 仍使用 CosineAnnealingLR，训练期线性退火门控温度 tau（τ）。
"""

import os

os.environ['http_proxy'] = 'http://10.109.70.128:7897'
os.environ['https_proxy'] = 'http://10.109.70.128:7897'


from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

# ==== 项目内模块（按你们仓库实际文件名导入） ====
from backbones.BiomedCLIP_backbone import BiomedCLIPBackbone
from datasets.datas_vqa_rad import create_data_loaders_from_backbone
from models.vqa_model import MoEBiomedVQAModel

# EXTREME 专家工厂（可选）
from models.fursion_experts import (
    DeepPerceiverResamplerFusionExpert,
    QFormerXLFusionExpert,
    MultiHeadMUTANXLFusionExpert,
)
from models.classify_experts import (
    DeepCoTransformerClsExpert,
    HierTuckerBilinearClsExpert,
    HyperKronLoRAClsExpert,
    ProtoAdaptiveClsExpert,
)


# =============================
# 1) 训练配置（结构化 + 中文字段说明）
# =============================
@dataclass
class TrainConfig:
    # 数据
    json: str                 # 标注 JSON 路径（VQA-RAD 官方 JSON）
    images: str               # 图像目录路径

    # 主干 / 模型
    backbone: str             # BiomedCLIP 本地目录（含 open_clip_config.json + bin/pt）
    proj_norm: bool = True    # backbone 输出特征是否做 LayerNorm

    # 训练超参
    epochs: int = 100
    batch: int = 32
    lr_head: float = 2e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    max_grad_norm: float = 1.0
    amp: bool = True          # 是否启用 AMP（自动混合精度）
    seed: int = 42
    resume: str = ""          # 断点恢复文件路径（可空）

    # 专家 / 门控
    extreme: bool = False         # 是否注入 EXTREME 大集合专家
    compute_only_topk: bool = True

    # 输出
    save_dir: str = "./checkpoints"
    save_name: str = "moe_biomed_vqa.pth"

    # 温度（门控退火 + 验证温度）
    tau_start: float = 1.5
    tau_end: float = 1.0
    eval_temp: float = 1.8


    # 开关与权重，以及可选的 MaPLe 深度/提示数
    # 对齐/提示（新）
    use_itc: bool = True
    use_itm: bool = True
    lambda_itc: float = 0.5
    lambda_itm: float = 0.5
    itc_temp: float = 0.07           # 与 CLIP 一致

    maple_num_layers: int = 6        # MaPLe 注入层数 L
    maple_num_prompts: int = 8       # 每层提示个数 N
    maple_dropout: float = 0.1

# =============================
# 2) 通用工具
# =============================
def seed_everything(seed: int) -> None:
    """固定随机种子，保证实验可复现。"""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(path: Path, state: dict) -> None:
    """保存断点到指定路径。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


# =============================
# 3) EXTREME 专家工厂（可选）
# =============================
def make_extreme_fusion_experts(in_dim: int, img_dim: int, txt_dim: int, out_dim: int):
    """构造 12 个以上融合专家：6×QFormerXL，4×Perceiver，2×MUTAN。"""
    ex = []
    for _ in range(6):
        ex.append(QFormerXLFusionExpert(in_dim=in_dim, img_dim=img_dim, txt_dim=txt_dim, out_dim=out_dim))
    for _ in range(4):
        ex.append(DeepPerceiverResamplerFusionExpert(in_dim=in_dim, img_dim=img_dim, txt_dim=txt_dim, out_dim=out_dim))
    for _ in range(2):
        ex.append(MultiHeadMUTANXLFusionExpert(in_dim=in_dim, img_dim=img_dim, txt_dim=txt_dim, out_dim=out_dim))
    return ex


def make_extreme_head_experts(in_dim: int, img_dim: int, txt_dim: int, num_classes: int):
    """构造 16 个以上分类专家：6×DeepCoT，4×HierTucker，4×HyperKron，2×Proto。"""
    H = max(512, in_dim // 2)
    ex = []
    for _ in range(6):
        ex.append(DeepCoTransformerClsExpert(in_dim=in_dim, img_dim=img_dim, txt_dim=txt_dim, hid_dim=H, num_classes=num_classes))
    for _ in range(4):
        ex.append(HierTuckerBilinearClsExpert(in_dim=in_dim, img_dim=img_dim, txt_dim=txt_dim, hid_dim=H, num_classes=num_classes))
    for _ in range(4):
        ex.append(HyperKronLoRAClsExpert(in_dim=in_dim, img_dim=img_dim, txt_dim=txt_dim, hid_dim=H, num_classes=num_classes))
    for _ in range(2):
        ex.append(ProtoAdaptiveClsExpert(in_dim=in_dim, num_classes=num_classes, img_dim=img_dim, txt_dim=txt_dim, hid=max(512, H), cosine=True))
    return ex


# =============================
# 4) 模型构建器
# =============================
def build_model(num_classes: int,
                backbone_path: str,
                proj_norm: bool = True,
                extreme: bool = False,
                compute_only_topk: bool = True,
                maple_num_layers: int = 6,
                maple_num_prompts: int = 8,
                maple_dropout: float = 0.1
                ) -> nn.Module:
    """构建 MoE Biomed VQA 模型，并（可选）注入 EXTREME 专家集合。"""
    fusion_dim = 2048  # 融合特征统一维度
    model = MoEBiomedVQAModel(
        num_classes=num_classes,
        backbone_path=backbone_path,
        proj_norm=proj_norm,
        fusion_gate_topk=4 if extreme else 3,
        head_gate_topk=5 if extreme else 4,
        fusion_out_dim=fusion_dim,
        fusion_post_hidden_mult=2.0,
        fusion_post_dropout=0.1,
        fusion_droppath=0.1,
        head_post_calibration=True,
        head_post_hidden_mult=2.0,
        head_post_dropout=0.1,
        aux_weight=0.02,
        compute_only_topk=compute_only_topk,

        maple_num_layers=maple_num_layers,
        maple_num_prompts=maple_num_prompts,
        maple_dropout=maple_dropout,
    )

    if extreme:
        try:
            Di, Dt = model.backbone.img_dim, model.backbone.txt_dim
            in_dim = Di + Dt
            fusion_experts = make_extreme_fusion_experts(in_dim, Di, Dt, out_dim=fusion_dim)
            head_experts = make_extreme_head_experts(in_dim, Di, Dt, num_classes=num_classes)
            if hasattr(model, "set_experts"):
                model.set_experts(fusion_experts=fusion_experts, head_experts=head_experts)  # type: ignore
        except Exception as e:
            print(f"【警告】EXTREME 专家注入失败，回退到默认专家：{e!r}")

    return model


# =============================
# 5) 训练器（中文日志 + 清晰职责）
# =============================
class Trainer:
    """仅训练头部的训练器：支持 AMP、余弦学习率、门控温度退火、验证温度校准。"""
    def __init__(self,
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 device: str = "cuda",
                 lr_head: float = 2e-4,
                 weight_decay: float = 1e-4,
                 label_smoothing: float = 0.1,
                 max_grad_norm: float = 1.0,
                 use_amp: bool = True,
                 epochs: int = 100,
                 save_dir: str = "./checkpoints",
                 save_name: str = "moe_biomed_vqa.pth",
                 tau_start: float = 1.5,
                 tau_end: float = 1.0,
                 eval_temp: float = 1.8,
                 resume: Optional[str] = None) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.epochs = int(epochs)
        self.save_dir = Path(save_dir); self.save_dir.mkdir(parents=True, exist_ok=True)
        self.save_path = self.save_dir / save_name
        self.best_acc = -1.0
        self.tau_start, self.tau_end = float(tau_start), float(tau_end)
        self.eval_temp = float(eval_temp)
        self.use_amp = bool(use_amp)
        self.amp_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

        self.max_grad_norm = max_grad_norm

        # 1) 冻结 backbone：只训练头部
        if hasattr(self.model, "backbone"):
            for p in self.model.backbone.parameters():
                p.requires_grad = False

        # 2) 优化器（仅包含可训练参数）
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = optim.AdamW(params, lr=lr_head, weight_decay=weight_decay, betas=(0.9, 0.98), eps=1e-8)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=self.epochs)

        # 3) 损失（标签平滑）
        self.criterion = nn.CrossEntropyLoss(label_smoothing=float(label_smoothing))

        # 4) GradScaler（仅当 AMP 使用 fp16 时启用）
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp and self.amp_dtype is torch.float16)

        # 5) 断点恢复
        if resume:
            self._load(resume)

        # 冻结骨干后，把配置覆盖到模型
        # 把配置覆盖到模型（ITC/ITM & MaPLe），若模型支持这些属性（新）
        if hasattr(self.model, "use_itc"): self.model.use_itc = True
        if hasattr(self.model, "use_itm"): self.model.use_itm = True
        if hasattr(self.model, "lambda_itc"): self.model.lambda_itc = 0.5
        if hasattr(self.model, "lambda_itm"): self.model.lambda_itm = 0.5
        if hasattr(self.model, "itc_temp"): self.model.itc_temp = 0.07

    # --------- 工具 ---------
    def _set_gate_tau(self, tau: float) -> None:
        if hasattr(self.model, "set_gate_temperature"):
            self.model.set_gate_temperature(tau)

    def _toggle_eval_temperature(self, on: bool) -> None:
        if hasattr(self.model, "eval_temperature"):
            self.model.eval_temperature = (self.eval_temp if on else 1.0)

    def _save(self, epoch: int, acc: float) -> None:
        save_checkpoint(self.save_path, {
            "epoch": epoch,
            "acc": acc,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
        })

    def _load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt.get("model", ckpt), strict=False)
        if "optimizer" in ckpt and "scheduler" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])  # type: ignore
            self.scheduler.load_state_dict(ckpt["scheduler"])  # type: ignore
        print(f"【恢复】已从 {path} 加载断点。")

    # --------- 退火 τ ---------
    def _anneal_tau(self, epoch: int) -> float:
        """线性退火门控温度 τ：从 tau_start → tau_end。"""
        t = self.tau_start + (self.tau_end - self.tau_start) * (epoch / max(self.epochs - 1, 1))
        self._set_gate_tau(t)
        return t

    # --------- 训练一个 epoch ---------
    def train_one_epoch(self, epoch: int) -> Tuple[float, float]:
        self.model.train()
        tau = self._anneal_tau(epoch)
        main_meter, aux_meter, n = 0.0, 0.0, 0
        pbar = tqdm(self.train_loader, desc=f"第 {epoch+1}/{self.epochs} 轮 训练中 (τ={tau:.2f})")

        for batch in pbar:
            pixel_values = batch["pixel_values"].to(self.device, non_blocking=True)
            input_ids = batch["input_ids"].to(self.device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)
            labels = batch["labels"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type='cuda', dtype=self.amp_dtype, enabled=self.use_amp):
                # 注释原来的
                # out = self.model(pixel_values, input_ids, attention_mask)
                # logits = out["logits"]
                # aux = out.get("aux_loss", torch.tensor(0.0, device=logits.device, dtype=logits.dtype))
                # loss_main = self.criterion(logits.float(), labels)
                # loss = loss_main + aux

                # 把 ITC/ITM 加权进总损失
                out = self.model(pixel_values, input_ids, attention_mask)
                logits = out["logits"]
                aux = out.get("aux_loss", torch.tensor(0.0, device=logits.device, dtype=logits.dtype))
                loss_main = self.criterion(logits.float(), labels)
                # === 新增：旁路对齐损失（训练期模型会返回这两项；推理/验证期默认不算） ===
                loss_itc = out.get("loss_itc", torch.tensor(0.0, device=logits.device, dtype=logits.dtype))
                loss_itm = out.get("loss_itm", torch.tensor(0.0, device=logits.device, dtype=logits.dtype))
                loss = loss_main + aux \
                       + getattr(self.model, "lambda_itc", 0.0) * loss_itc \
                       + getattr(self.model, "lambda_itm", 0.0) * loss_itm



            if self.scaler.is_enabled():
                self.scaler.scale(loss).backward()
                if self.max_grad_norm > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

            main_meter += float(loss_main)
            aux_meter += float(aux)
            n += 1
            # pbar.set_postfix(主损=f"{float(loss_main):.4f}", 辅损=f"{float(aux):.4f}")

            # 把进度条的 set_postfix 加两项
            pbar.set_postfix(
                主损=f"{float(loss_main):.4f}",
                辅损=f"{float(aux):.4f}",
                ITC=f"{float(loss_itc):.4f}",
                ITM=f"{float(loss_itm):.4f}",
            )

        return main_meter / max(n, 1), aux_meter / max(n, 1)

    # --------- 验证 ---------
    @torch.no_grad()
    def validate(self, epoch: int) -> Tuple[float, float]:
        self.model.eval()
        self._toggle_eval_temperature(True)
        loss_meter, correct, count = 0.0, 0, 0
        pbar = tqdm(self.val_loader, desc=f"第 {epoch+1} 轮 验证中")

        for batch in pbar:
            pixel_values = batch["pixel_values"].to(self.device, non_blocking=True)
            input_ids = batch["input_ids"].to(self.device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)
            labels = batch["labels"].to(self.device, non_blocking=True)

            with torch.autocast(device_type='cuda', dtype=self.amp_dtype, enabled=self.use_amp):
                out = self.model(pixel_values, input_ids, attention_mask)
                logits = out["logits"]
                loss = self.criterion(logits.float(), labels)

            loss_meter += float(loss)
            preds = logits.argmax(dim=-1)
            correct += int((preds == labels).sum().item())
            count += labels.size(0)
            acc = 100.0 * correct / max(count, 1)
            pbar.set_postfix(损失=f"{float(loss):.4f}", 准确率=f"{acc:.2f}%")

        self._toggle_eval_temperature(False)
        return loss_meter / max(len(self.val_loader), 1), 100.0 * correct / max(count, 1)

    # --------- 完整训练循环 ---------
    def train(self) -> float:
        best_acc = -1.0
        for epoch in range(self.epochs):
            tr_main, tr_aux = self.train_one_epoch(epoch)
            val_loss, val_acc = self.validate(epoch)
            self.scheduler.step()

            tqdm.write(
                f"第 {epoch+1:03d} 轮：训练主损={tr_main:.4f} 辅损={tr_aux:.4f} | 验证损失={val_loss:.4f} 验证准确率={val_acc:.2f}%"
            )

            if val_acc > best_acc:
                best_acc = val_acc
                self._save(epoch, best_acc)
        return best_acc


# =============================
# 6) 入口（在此处直接定义 args 字典）
# =============================
def main():
    # —— 这里按你的要求：直接在 main 中定义 args 字典 ——
    args = {
        "json": "/home/zhouyuqing/datasets/VQA-RAD/VQA_RAD_Dataset_Public.json",
        "images": "/home/zhouyuqing/datasets/VQA-RAD/Images",
        "backbone": "/home/zhouyuqing/Models/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        "save_dir": "/home/zhouyuqing/Models/MoEBiomedVQA",
        "epochs": 600,
        "batch": 32,
        "extreme": True,
        "compute_only_topk": True,
        # 以下是可选默认项（如需覆盖，直接在此修改）：
        "proj_norm": True,
        "lr_head": 2e-4,
        "weight_decay": 1e-4,
        "label_smoothing": 0.1,
        "max_grad_norm": 1.0,
        "amp": True,
        "seed": 42,
        "resume": "",
        "tau_start": 1.5,
        "tau_end": 1.0,
        "eval_temp": 1.8,
        "save_name": "moe_biomed_vqa.pth",

        # === 对齐与提示（新增覆盖） ===
        "use_itc": True,
        "use_itm": False,
        "lambda_itc": 0.5,
        "lambda_itm": 0.5,
        "itc_temp": 0.07,
        "maple_num_layers": 6,
        "maple_num_prompts": 8,
        "maple_dropout": 0.1,

    }

    cfg = TrainConfig(**args)
    seed_everything(cfg.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备：{device}")
    print("配置：", asdict(cfg))

    # 1) 构建 backbone（极简版：只支持“本地目录 + config + bin/pt”）
    backbone = BiomedCLIPBackbone(
        model_path=cfg.backbone,
        proj_norm=cfg.proj_norm
    )

    # 2) 数据加载器（直接复用 backbone 的 preprocess/tokenize）
    train_loader, val_loader, num_answers, _ = create_data_loaders_from_backbone(
        backbone=backbone,
        json_path=cfg.json,
        image_dir=cfg.images,
        batch_size=cfg.batch,
        answer_type="CLOSED",
        stratified=True,
    )
    print(f"已加载样本总数：{len(train_loader.dataset) + len(val_loader.dataset)}")
    print(f"唯一答案类别数：{num_answers}")

    # 3) 构建模型（MoE + 稀疏路由 + 专家集合）
    model = build_model(
        num_classes=num_answers,
        backbone_path=cfg.backbone,
        proj_norm=cfg.proj_norm,
        extreme=bool(cfg.extreme),
        compute_only_topk=bool(cfg.compute_only_topk),
        # ↓↓↓ 把 cfg 的值透传进去 ↓↓↓
        maple_num_layers=cfg.maple_num_layers,
        maple_num_prompts=cfg.maple_num_prompts,
        maple_dropout=cfg.maple_dropout,
    )
    model.use_itc = args['use_itc']
    model.use_itm = args['use_itm']
    model.lambda_itc = args['lambda_itc']
    model.lambda_itm = args['lambda_itm']
    model.itc_temp = args['itc_temp']


    # 调用之后、构造 Trainer 之前，用这些 cfg 值把模型和 maple 参数覆盖一次
    # 用 cfg 覆盖模型的 ITC/ITM & MaPLe 超参（保持可配置）
    if hasattr(model, "use_itc"):      model.use_itc = bool(cfg.use_itc)
    if hasattr(model, "use_itm"):      model.use_itm = bool(cfg.use_itm)
    if hasattr(model, "lambda_itc"):   model.lambda_itc = float(cfg.lambda_itc)
    if hasattr(model, "lambda_itm"):   model.lambda_itm = float(cfg.lambda_itm)
    if hasattr(model, "itc_temp"):     model.itc_temp = float(cfg.itc_temp)

    # 4) 训练器
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        lr_head=cfg.lr_head,
        weight_decay=cfg.weight_decay,
        label_smoothing=cfg.label_smoothing,
        max_grad_norm=cfg.max_grad_norm,
        use_amp=cfg.amp,
        epochs=cfg.epochs,
        save_dir=cfg.save_dir,
        save_name=cfg.save_name,
        tau_start=cfg.tau_start if cfg.extreme else max(cfg.tau_start - 0.3, 1.2),
        tau_end=cfg.tau_end,
        eval_temp=cfg.eval_temp,
        resume=(cfg.resume or None),
    )

    # 5) 开始训练
    best = trainer.train()
    print(f"训练完成。最佳验证准确率：{best:.2f}%")


if __name__ == "__main__":
    main()