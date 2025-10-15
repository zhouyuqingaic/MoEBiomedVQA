# -*- coding: utf-8 -*-
"""
VQA-RAD 数据管线（面向 BiomedCLIPBackbone 的优化重构版）

设计目标
--------
1) 与 BiomedCLIPBackbone 严格对齐（processor / tokenizer 均从 backbone 获取）
2) 代码可读性强：数据流清晰、注释密、错误提示友好
3) 更工程化：健壮字段解析、文件存在性检查、可选分层切分、调试子集、统计可视

典型用法
--------
from BiomedCLIP_backbone import BiomedCLIPBackbone
from datas_vqa_rad import create_data_loaders_from_backbone

backbone = BiomedCLIPBackbone(model_path="/path/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
train_loader, val_loader, num_answers, label_encoder = create_data_loaders_from_backbone(
    backbone=backbone,
    json_path="/path/VQA_RAD_Dataset_Public.json",
    image_dir="/path/Images",
    batch_size=32,
    answer_type="CLOSED",           # or "OPEN" / "ALL"
    stratified=True,                # 分层切分（更稳）
    debug_samples=0,                # 调试模式：>0 时仅使用前 N 条样本
)
"""

from __future__ import annotations
import json
import random
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Iterable, Callable

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from backbones.BiomedCLIP_backbone import BiomedCLIPBackbone


# ---------------------------------------------------------------------
# 文本规范化与答案编码器
# ---------------------------------------------------------------------
def normalize_answer(text: str, lower: bool = True, strip_punct: bool = False) -> str:
    """最小化的答案规范化：小写 + 可选去标点 + 去重空格"""
    t = (text or "").strip()
    if lower:
        t = t.lower()
    if strip_punct:
        import string
        table = str.maketrans("", "", string.punctuation)
        t = t.translate(table).strip()
        t = " ".join(t.split())
    return t


class AnswerEncoder:
    """把字符串答案映射到 [0..C-1] 的编码器，同时保存 classes_ 以便反解。"""
    def __init__(self) -> None:
        self._cls2id: Dict[str, int] = {}
        self.classes_: List[str] = []

    def fit(self, answers: Iterable[str], sort: bool = True) -> "AnswerEncoder":
        uniq = list({a for a in (normalize_answer(a) for a in answers) if a})
        if sort:
            uniq.sort()
        self.classes_ = uniq
        self._cls2id = {c: i for i, c in enumerate(self.classes_)}
        return self

    def to_id(self, a: str) -> int:
        key = normalize_answer(a)
        if key not in self._cls2id:
            raise KeyError(f"未知答案：{a!r}（规范化为 {key!r} 不在 label space 中）")
        return self._cls2id[key]

    def to_text(self, idx: int) -> str:
        return self.classes_[idx]

    def __len__(self) -> int:
        return len(self.classes_)


# ---------------------------------------------------------------------
# JSON 读取与条目解析
# ---------------------------------------------------------------------
def _load_vqa_json(json_path: str) -> List[Dict[str, Any]]:
    """读取 VQA-RAD 风格 JSON，支持根键 'questions' 或直接列表。"""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "questions" in data:
        data = data["questions"]
    if not isinstance(data, list):
        raise ValueError("VQA-RAD JSON 格式错误：应为列表或包含 'questions' 的字典。")
    return data


def _extract_item(raw: Dict[str, Any]) -> Optional[Tuple[str, str, str, Optional[str]]]:
    """抽取单条记录里关键信息；缺任何核心字段则返回 None。"""
    image_file = str(raw.get("image_name") or raw.get("image") or "").strip()
    question = str(raw.get("question") or "").strip()
    answer = str(raw.get("answer") or "").strip()
    answer_type = raw.get("answer_type", raw.get("question_type"))
    answer_type = str(answer_type).strip().upper() if isinstance(answer_type, str) else answer_type

    if not image_file or not question or not answer:
        return None
    return image_file, question, answer, answer_type


def _filter_and_clean_records(
    records: List[Dict[str, Any]],
    image_dir: str,
    answer_type: str = "CLOSED",
    drop_missing_file: bool = True,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """按 answer_type 过滤，检查图像存在性，返回清洗过的行。"""
    at = (answer_type or "ALL").upper()
    keep, bad = [], 0
    for r in records:
        parsed = _extract_item(r)
        if parsed is None:
            bad += 1
            continue
        image_file, q, a, rtype = parsed
        if at != "ALL" and isinstance(rtype, str) and rtype.upper() != at:
            continue
        if drop_missing_file:
            path = Path(image_dir) / image_file
            if not path.is_file():
                bad += 1
                continue
        keep.append({"image": image_file, "question": q, "answer": a, "answer_type": rtype})
    if verbose and bad > 0:
        warnings.warn(f"[Data] 跳过异常/缺失样本 {bad} 条（字段缺失或图像不存在）。")
    return keep


# ---------------------------------------------------------------------
# 从 backbone 取预处理与分词（避免 transformers 兜底）
# ---------------------------------------------------------------------
def build_processors_from_backbone(backbone: BiomedCLIPBackbone):
    """
    直接使用 backbone.preprocess(_val) 和 backbone.tokenizer。
    - preprocess: torchvision.transforms.Compose，可将 PIL -> 归一化 Tensor
    - tokenizer : open_clip.get_tokenizer(...) 返回的 tokenizer
    """
    # 图像预处理
    preprocess = getattr(backbone, "preprocess", None) or getattr(backbone, "preprocess_val", None)
    if preprocess is None:
        raise RuntimeError(
            "backbone 未暴露 preprocess/preprocess_val；请在 BiomedCLIPBackbone.__init__ 中把 "
            "create_model_and_transforms(...) 返回的 preprocess_val 保存在 self.preprocess 上。"
        )

    # 文本 tokenizer
    tokenizer = getattr(backbone, "tokenizer", None)
    if tokenizer is None:
        raise RuntimeError(
            "backbone 未暴露 tokenizer；请在 BiomedCLIPBackbone.__init__ 中把 "
            "open_clip.get_tokenizer(...) 的结果保存到 self.tokenizer 上。"
        )

    context_len = int(getattr(backbone, "context_length", 256))

    class _ImageProcessorAdapter:
        """把 open_clip 的 transform 适配成 dataset 期望的 {pixel_values: Tensor} 接口"""
        def __init__(self, transform): self.transform = transform
        def __call__(self, img, return_tensors="pt"):
            x = self.transform(img)  # [3,H,W] float32 已归一化
            if return_tensors == "pt":
                return {"pixel_values": x.unsqueeze(0)}
            return {"pixel_values": x}

    class _TokenizerAdapter:
        """把 open_clip tokenizer 适配成返回 input_ids / attention_mask 的接口"""
        def __init__(self, tok, ctx_len: int):
            self.tok = tok
            self.ctx_len = ctx_len
        def __call__(self, text, return_tensors="pt", padding="max_length", truncation=True, max_length=None):
            import torch
            texts = [text] if isinstance(text, str) else list(text)
            max_len = max_length or self.ctx_len

            # # A) open_clip 风格（标准）：支持 context_length + truncate
            # try:
            #     input_ids = self.tok(texts, context_length=max_len, truncate=truncation)
            #     if not torch.is_tensor(input_ids):
            #         input_ids = torch.tensor(input_ids, dtype=torch.long)
            #     attention_mask = (input_ids != 0).long()
            #     return {"input_ids": input_ids, "attention_mask": attention_mask}
            # except TypeError:
            #     pass  # 不支持该签名就继续尝试
            #
            # # B) HF 风格（位置参数，不用 text= 关键字，避免某些包装器不支持）
            # try:
            #     enc = self.tok(
            #         texts,  # 作为第一个位置参数传入
            #         padding=True,
            #         truncation=truncation,
            #         max_length=max_len,
            #         return_tensors="pt",
            #     )
            #     attn = enc.get("attention_mask")
            #     if attn is None:
            #         attn = (enc["input_ids"] != 0).long()
            #     return {"input_ids": enc["input_ids"], "attention_mask": attn}
            # except TypeError:
            #     pass  # 仍不支持则进入兜底

            # C) 兜底：最小调用（无任何 kw），我们自己做 pad/trunc（pad id=0）
            # 适用于某些 open_clip/HF 包装器仅支持 tok(texts) 的“极简”签名
            ids = self.tok(texts)  # 期望返回 list[tokens] / ndarray / Tensor
            if not torch.is_tensor(ids):
                ids = torch.tensor(ids, dtype=torch.long)

            # 手工右侧pad/截断到 max_len（pad_id=0）
            L = ids.shape[-1]
            if L < max_len:
                pad = torch.zeros((ids.shape[0], max_len - L), dtype=torch.long)
                ids = torch.cat([ids, pad], dim=1)
            elif L > max_len:
                ids = ids[:, :max_len]

            attention_mask = (ids != 0).long()
            return {"input_ids": ids, "attention_mask": attention_mask}

    return _ImageProcessorAdapter(preprocess), _TokenizerAdapter(tokenizer, context_len)


# ---------------------------------------------------------------------
# Dataset（支持可选增强回调）
# ---------------------------------------------------------------------
@dataclass
class VQARADItem:
    pixel_values: torch.Tensor       # [3,H,W]
    input_ids: torch.Tensor          # [L]
    attention_mask: torch.Tensor     # [L]
    label: int
    meta: Dict[str, Any]


class VQARADDataset(Dataset):
    """
    VQA-RAD 数据集（与 BiomedCLIP 对齐；含增强接口）
    - 图像：PIL -> (可选 image_aug) -> preprocess -> pixel_values
    - 文本：str  -> (可选 text_aug)  -> tokenizer -> input_ids/attention_mask
    """
    def __init__(
        self,
        rows: List[Dict[str, Any]],
        image_dir: str,
        image_processor: Callable[[Image.Image], Dict[str, torch.Tensor]],
        tokenizer: Any,
        label_encoder: AnswerEncoder,
        max_text_len: int = 32,
        image_aug: Optional[Callable[[Image.Image], Image.Image]] = None,
        text_aug: Optional[Callable[[str], str]] = None,
        apply_augment: bool = False,
    ) -> None:
        super().__init__()
        self.rows = rows
        self.image_dir = Path(image_dir)
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.label_encoder = label_encoder
        self.max_text_len = int(max_text_len)
        self.image_aug = image_aug
        self.text_aug = text_aug
        self.apply_augment = bool(apply_augment)

    def __len__(self) -> int:
        return len(self.rows)

    def _load_image(self, image_file: str) -> Image.Image:
        path = self.image_dir / image_file
        img = Image.open(path).convert("RGB")
        return img

    def __getitem__(self, idx: int) -> VQARADItem:
        row = self.rows[idx]
        image_file, question, answer = row["image"], row["question"], row["answer"]

        # 1) 图像
        img = self._load_image(image_file)
        if self.apply_augment and self.image_aug is not None:
            try:
                img = self.image_aug(img)  # 保持 PIL->PIL
            except Exception as e:
                warnings.warn(f"[Aug][image] 增强失败（保持原图）：{e!r}")
        pv = self.image_processor(img, return_tensors="pt")["pixel_values"].squeeze(0).to(torch.float32)

        # 2) 文本
        txt = question
        if self.apply_augment and self.text_aug is not None:
            try:
                txt = self.text_aug(txt)
            except Exception as e:
                warnings.warn(f"[Aug][text] 增强失败（保持原文本）：{e!r}")
        tok = self.tokenizer(
            txt, return_tensors="pt", padding="max_length", truncation=True, max_length=self.max_text_len
        )
        input_ids = tok["input_ids"].squeeze(0).to(torch.long)
        attention_mask = tok["attention_mask"].squeeze(0).to(torch.long)

        # 3) 标签
        y = self.label_encoder.to_id(answer)

        return VQARADItem(
            pixel_values=pv,
            input_ids=input_ids,
            attention_mask=attention_mask,
            label=y,
            meta={"image": image_file, "question": question, "answer": answer},
        )


# ---------------------------------------------------------------------
# 切分/编码器
# ---------------------------------------------------------------------
def _stratified_split(rows: List[Dict[str, Any]], val_ratio: float = 0.1, seed: int = 42):
    """按归一化答案做分层切分。"""
    rnd = random.Random(seed)
    bucket: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        a = normalize_answer(r["answer"])
        bucket.setdefault(a, []).append(r)
    train, val = [], []
    for _, items in bucket.items():
        rnd.shuffle(items)
        n_val = max(1, int(round(len(items) * val_ratio))) if len(items) > 1 else 0
        val.extend(items[:n_val])
        train.extend(items[n_val:])
    rnd.shuffle(train); rnd.shuffle(val)
    return train, val


def _random_split(rows: List[Dict[str, Any]], val_ratio: float = 0.1, seed: int = 42):
    """随机切分。"""
    rnd = random.Random(seed)
    idx = list(range(len(rows))); rnd.shuffle(idx)
    n_val = max(1, int(round(len(rows) * val_ratio)))
    val_idx = set(idx[:n_val])
    train, val = [], []
    for i, r in enumerate(rows):
        (val if i in val_idx else train).append(r)
    return train, val


def _build_answer_encoder(rows: List[Dict[str, Any]]) -> AnswerEncoder:
    return AnswerEncoder().fit((r["answer"] for r in rows), sort=True)


# ---------------------------------------------------------------------
# collate 与 worker 初始化
# ---------------------------------------------------------------------
def _collate_fn(batch: List[VQARADItem]) -> Dict[str, torch.Tensor]:
    pixel_values = torch.stack([b.pixel_values for b in batch], dim=0)
    input_ids = torch.stack([b.input_ids for b in batch], dim=0)
    attention_mask = torch.stack([b.attention_mask for b in batch], dim=0)
    labels = torch.tensor([b.label for b in batch], dtype=torch.long)
    return {
        "pixel_values": pixel_values,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def _seed_worker(worker_id: int):
    """
    让 DataLoader 的每个 worker 拥有不同且可复现的随机种子，
    以便 image_aug/text_aug 使用 random/np.random 时也可复现。
    """
    worker_seed = torch.initial_seed() % 2**32
    import random as pyrandom, numpy as np
    pyrandom.seed(worker_seed)
    np.random.seed(worker_seed)


# ---------------------------------------------------------------------
# DataLoader 主入口
# ---------------------------------------------------------------------
def create_data_loaders_from_backbone(
    backbone: BiomedCLIPBackbone,
    json_path: str,
    image_dir: str,
    batch_size: int = 32,
    answer_type: str = "CLOSED",
    max_text_len: int = 32,
    val_ratio: float = 0.1,
    stratified: bool = True,
    debug_samples: int = 0,
    seed: int = 42,
    num_workers: int = 4,
    pin_memory: bool = True,
    persistent_workers: bool = True,
    # 新增：增强
    image_aug: Optional[Callable[[Image.Image], Image.Image]] = None,
    text_aug: Optional[Callable[[str], str]] = None,
    augment_in: str = "train",  # {"train","val","both","none"}
) -> Tuple[DataLoader, DataLoader, int, AnswerEncoder]:
    """从 backbone 构建与其严格对齐的训练/验证 DataLoader。"""
    # 1) 读/滤/清
    raw = _load_vqa_json(json_path)
    rows = _filter_and_clean_records(raw, image_dir=image_dir, answer_type=answer_type,
                                     drop_missing_file=True, verbose=True)
    if debug_samples and debug_samples > 0:
        rows = rows[:debug_samples]
        warnings.warn(f"[Debug] 仅使用前 {debug_samples} 条样本进行调试。")

    # 2) 切分
    if stratified:
        train_rows, val_rows = _stratified_split(rows, val_ratio=val_ratio, seed=seed)
    else:
        train_rows, val_rows = _random_split(rows, val_ratio=val_ratio, seed=seed)

    # 3) 处理器/分词器
    image_processor, tokenizer = build_processors_from_backbone(backbone)

    # 4) 答案空间
    label_encoder = _build_answer_encoder(rows)
    num_answers = len(label_encoder)

    # 5) Dataset（根据 augment_in 决定是否启用增强）
    aug_train = augment_in in ("train", "both")
    aug_val = augment_in in ("val", "both")

    train_set = VQARADDataset(
        rows=train_rows,
        image_dir=image_dir,
        image_processor=image_processor,
        tokenizer=tokenizer,
        label_encoder=label_encoder,
        max_text_len=max_text_len,
        image_aug=image_aug,
        text_aug=text_aug,
        apply_augment=aug_train,
    )
    val_set = VQARADDataset(
        rows=val_rows,
        image_dir=image_dir,
        image_processor=image_processor,
        tokenizer=tokenizer,
        label_encoder=label_encoder,
        max_text_len=max_text_len,
        image_aug=image_aug,
        text_aug=text_aug,
        apply_augment=aug_val,
    )

    # 6) DataLoader（带 worker_init_fn）
    generator = torch.Generator()
    generator.manual_seed(seed)
    common = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(persistent_workers and num_workers > 0),
        drop_last=False,
        collate_fn=_collate_fn,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    train_loader = DataLoader(train_set, shuffle=True, **common)
    val_loader = DataLoader(val_set, shuffle=False, **common)

    # 7) 统计打印
    def _count_by_answer(_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        from collections import Counter
        c = Counter(normalize_answer(r["answer"]) for r in _rows)
        return {"n": len(_rows), "unique": len(c), "top10": dict(c.most_common(10))}

    tr_stat, va_stat = _count_by_answer(train_rows), _count_by_answer(val_rows)
    print(
        f"[Data] total={len(rows)} | train={tr_stat['n']} (uniq={tr_stat['unique']}) | "
        f"val={va_stat['n']} (uniq={va_stat['unique']}) | answers={num_answers} | "
        f"answer_type={answer_type} | augment(train={aug_train}, val={aug_val})\n"
        f"[Data] train top10: {tr_stat['top10']}\n"
        f"[Data]   val top10: {va_stat['top10']}"
    )

    return train_loader, val_loader, num_answers, label_encoder
