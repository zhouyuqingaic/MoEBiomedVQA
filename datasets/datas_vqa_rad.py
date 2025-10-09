import os
os.environ['http_proxy'] = 'http://10.109.70.3:7897'
os.environ['https_proxy'] = 'http://10.109.70.3:7897'

from utils.load_biomedclip import load_biomedclip_model
import json
import torch
import numpy as np
from torch.utils.data import Dataset,Subset
from sklearn.model_selection import train_test_split
import numpy as np
from PIL import Image
from transformers import AutoTokenizer, AutoFeatureExtractor,CLIPTokenizer,CLIPFeatureExtractor
import pandas as pd
from sklearn.preprocessing import LabelEncoder


class VQARadDataset(Dataset):
    def __init__(self, json_path, image_dir,preprocess,tokenizer, is_train=True,answer_type="CLOSED"):
        self.json_path = json_path
        self.image_dir = image_dir
        self.is_train = is_train

        # 加载数据
        with open(json_path, 'r') as f:
            self.data = json.load(f)

        # 转换为DataFrame便于处理
        self.df = pd.DataFrame(self.data)

        # 过滤掉answer_type为 answert_type 的样本（如果需要）
        self.df = self.df[self.df['answer_type'].str.upper() == answer_type]

        # 准备答案标签
        self._prepare_answers()

        #加载BiomedCLIP预处理和tokenizer
        # _,self.preprocess,self.tokenizer=load_biomedclip_model(model_path)
        self.preprocess,self.tokenizer=preprocess,tokenizer

        print(f"Loaded {len(self.df)} samples")
        print(f"Number of unique answers: {len(self.answer_vocab)}")

    def _prepare_answers(self):
        """准备答案标签"""
        # 收集所有答案
        all_answers = []
        for _, row in self.df.iterrows():
            answer = str(row['answer']).strip().lower()
            all_answers.append(answer)

        # 创建标签编码器
        self.label_encoder = LabelEncoder()
        self.encoded_answers = self.label_encoder.fit_transform(all_answers)
        self.answer_vocab = {str(cls): idx for idx, cls in enumerate(self.label_encoder.classes_)}
        self.num_answers = len(self.label_encoder.classes_)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        item = self.df.iloc[idx]

        # 图像处理 - 使用BiomedCLIP的预处理
        image_path = os.path.join(self.image_dir, item['image_name'])
        image = Image.open(image_path).convert('RGB')
        pixel_values = self.preprocess(image)  # 返回tensor [3, 224, 224]

        # 文本处理 - 使用BiomedCLIP的tokenizer
        question = str(item['question'])
        text_tokens = self.tokenizer([question])  # 返回tensor [1, 77]
        input_ids = text_tokens.squeeze(0)  # [77]
        
        # 创建attention_mask (非零位置为1)
        attention_mask = (input_ids != 0).long()

        #答案处理
        answer=str(item['answer']).strip().lower()
        answer_label=self.encoded_answers[idx]

        return {
            'pixel_values': pixel_values,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': torch.tensor(answer_label,dtype=torch.long),
            'image_name': item['image_name'],
            'question': question,
            'answer': answer
        }


def create_data_loaders(preprocess,tokenizer,json_path, image_dir, batch_size=32, max_length=77, answer_type="CLOSED"):
    """创建训练和验证数据加载器"""

    # CLIP 模型的最大序列长度是77，所以限制为77
    max_length = min(max_length, 77)

    # 加载完整数据集
    full_dataset = VQARadDataset(
        preprocess=preprocess,
        tokenizer=tokenizer,
        json_path=json_path,
        image_dir=image_dir,
        answer_type=answer_type
    )

    # 分割训练集和验证集 (80%训练, 20%验证)
    # train_size = int(0.8 * len(full_dataset))
    # val_size = len(full_dataset) - train_size
    # #随机划分
    # train_dataset, val_dataset = torch.utils.data.random_split(
    #     full_dataset, [train_size, val_size]
    # )

    """
    训练集包含所有“只出现 1 次”的类别样本（否则无法分层）；
    验证集的类别都至少出现过 2 次，更符合分层要求；
    整体仍尽量保持原来的 8:2 比例（极端情况下会略有偏差）。
    """
    
    # … 创建 full_dataset 后
    indices = np.arange(len(full_dataset))
    y = full_dataset.encoded_answers

    # 1) 找到“只出现 1 次”的类别与样本索引
    counts = np.bincount(y)
    singleton_classes = np.where(counts < 2)[0]  # 只出现 1 次的类
    singleton_mask = np.isin(y, singleton_classes)
    idx_singleton = indices[singleton_mask]  # 这些样本 => 全部进训练集
    idx_rest = indices[~singleton_mask]
    y_rest = y[~singleton_mask]

    # 2) 对剩余样本做分层切分（若仍无法分层则退回随机切分）
    from sklearn.model_selection import train_test_split
    if len(y_rest) > 0 and (np.bincount(y_rest) >= 2).all() and len(np.unique(y_rest)) >= 2:
        train_idx_rest, val_idx = train_test_split(
            idx_rest, test_size=0.2, random_state=42, stratify=y_rest
        )
    else:
        # 退化：样本或类别仍不满足分层要求，就随机切分
        train_idx_rest, val_idx = train_test_split(
            idx_rest, test_size=0.2, random_state=42, shuffle=True
        )

    # 3) 合并训练索引（包含所有 singleton）
    train_idx = np.concatenate([idx_singleton, train_idx_rest])

    # 4) 构建 Subset
    train_dataset = Subset(full_dataset, train_idx.tolist())
    val_dataset = Subset(full_dataset, val_idx.tolist())



    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=4,  # ↑
        pin_memory=True,  # ↑
        # persistent_workers=True,  # ↑ 复用 worker，稳定吞吐
        # prefetch_factor=12,  # ↑ 每 worker 预取更多 batch
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=4,  # ↑
        pin_memory=True,  # ↑
        # persistent_workers=True,  # ↑ 复用 worker，稳定吞吐
        # prefetch_factor=12,  # ↑ 每 worker 预取更多 batch
    )




    return train_loader, val_loader, full_dataset.num_answers, full_dataset.label_encoder


if __name__ == '__main__':

    model_path=r"/home/zhouyuqing/Models/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    _,preprocess,tokenizer=load_biomedclip_model(model_path)
    train_loader, val_loader, num_answers, label_encoder = create_data_loaders(
        preprocess=preprocess,
        tokenizer=tokenizer,
        json_path=r"/home/zhouyuqing/datasets/VQA-RAD/VQA_RAD_Dataset_Public.json",
        image_dir=r"/home/zhouyuqing/datasets/VQA-RAD/Images"
    )

    # 测试数据加载器
    print("训练集批次:")
    for i, batch in enumerate(train_loader):
        print(f"批次 {i}:")
        print(f"  pixel_values: {batch['pixel_values'].shape}")
        print(f"  input_ids: {batch['input_ids'].shape}")
        print(f"  attention_mask: {batch['attention_mask'].shape}")
        print(f"  labels: {batch['labels'].shape}")
        if i >= 2:  # 只显示前3个批次
            break

    print("\n验证集批次:")
    for i, batch in enumerate(val_loader):
        print(f"批次 {i}:")
        print(f"  pixel_values: {batch['pixel_values'].shape}")
        print(f"  input_ids: {batch['input_ids'].shape}")
        print(f"  attention_mask: {batch['attention_mask'].shape}")
        print(f"  labels: {batch['labels'].shape}")
        if i >= 2:  # 只显示前3个批次
            break


