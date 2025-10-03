import os
os.environ['http_proxy'] = 'http://10.109.70.3:7897'
os.environ['https_proxy'] = 'http://10.109.70.3:7897'

import json
import torch
from torch.utils.data import Dataset
from PIL import Image
from transformers import AutoTokenizer, AutoFeatureExtractor,CLIPTokenizer,CLIPFeatureExtractor
import pandas as pd
from sklearn.preprocessing import LabelEncoder


class VQARadDataset(Dataset):
    def __init__(self, json_path, image_dir, tokenizer, feature_extractor, max_length=128, is_train=True,answer_type="CLOSED"):
        self.json_path = json_path
        self.image_dir = image_dir
        self.tokenizer = tokenizer
        self.feature_extractor = feature_extractor
        self.max_length = max_length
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

        # 图像处理
        image_path = os.path.join(self.image_dir, item['image_name'])
        image = Image.open(image_path).convert('RGB')

        # 图像预处理
        image_inputs = self.feature_extractor(
            images=image,
            return_tensors="pt"
        )

        # 文本处理
        question = str(item['question'])
        text_inputs = self.tokenizer(
            question,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors="pt"
        )

        # 答案处理
        answer = str(item['answer']).strip().lower()
        answer_label = self.encoded_answers[idx]

        return {
            'pixel_values': image_inputs.pixel_values.squeeze(0),
            'input_ids': text_inputs.input_ids.squeeze(0),
            'attention_mask': text_inputs.attention_mask.squeeze(0),
            'labels': torch.tensor(answer_label, dtype=torch.long),
            'image_name': item['image_name'],
            'question': question,
            'answer': answer
        }


# def create_data_loaders(json_path, image_dir, batch_size=32, max_length=128,answer_type="CLOSED"):
#     """创建训练和验证数据加载器"""
#
#     # 初始化tokenizer和feature_extractor
#     model_name = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
#
#     # 尝试加载tokenizer
#     try:
#         tokenizer = AutoTokenizer.from_pretrained(model_name)
#         print("成功加载BiomedCLIP tokenizer")
#     except Exception as e:
#         print(f"加载BiomedCLIP tokenizer失败: {e}")
#         print("使用CLIP tokenizer作为替代")
#         tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch16")
#
#     # 使用CLIP的特征提取器（BiomedCLIP基于CLIP架构）
#     try:
#         # 首先尝试使用CLIP的特征提取器
#         feature_extractor = CLIPFeatureExtractor.from_pretrained("openai/clip-vit-base-patch16")
#         print("成功加载CLIP特征提取器")
#     except Exception as e:
#         print(f"加载CLIP特征提取器失败: {e}")
#         # 最后尝试使用AutoFeatureExtractor
#         feature_extractor = AutoFeatureExtractor.from_pretrained("openai/clip-vit-base-patch16")
#
#     # 加载完整数据集
#     full_dataset = VQARadDataset(
#         json_path=json_path,
#         image_dir=image_dir,
#         tokenizer=tokenizer,
#         feature_extractor=feature_extractor,
#         max_length=max_length
#     )
#
#     # 分割训练集和验证集 (80%训练, 20%验证)
#     train_size = int(0.8 * len(full_dataset))
#     val_size = len(full_dataset) - train_size
#     train_dataset, val_dataset = torch.utils.data.random_split(
#         full_dataset, [train_size, val_size]
#     )
#
#     # 创建数据加载器
#     train_loader = torch.utils.data.DataLoader(
#         train_dataset, batch_size=batch_size, shuffle=True, num_workers=4
#     )
#     val_loader = torch.utils.data.DataLoader(
#         val_dataset, batch_size=batch_size, shuffle=False, num_workers=4
#     )
#
#     return train_loader, val_loader, full_dataset.num_answers, full_dataset.label_encoder
#

def create_data_loaders(json_path, image_dir, batch_size=32, max_length=77, answer_type="CLOSED"):
    """创建训练和验证数据加载器"""

    # CLIP 模型的最大序列长度是77，所以限制为77
    max_length = min(max_length, 77)

    # 使用本地模型路径
    local_model_path = "/home/zhouyuqing/Models/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"

    # 尝试从本地加载tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(local_model_path)
        print("成功从本地加载BiomedCLIP tokenizer")
    except Exception as e:
        print(f"从本地加载BiomedCLIP tokenizer失败: {e}")
        print("使用CLIP tokenizer作为替代")
        tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch16")

    # 尝试从本地加载特征提取器
    try:
        feature_extractor = AutoFeatureExtractor.from_pretrained(local_model_path)
        print("成功从本地加载BiomedCLIP特征提取器")
    except Exception as e:
        print(f"从本地加载BiomedCLIP特征提取器失败: {e}")
        # 使用CLIP的特征提取器
        try:
            feature_extractor = CLIPFeatureExtractor.from_pretrained("openai/clip-vit-base-patch16")
            print("成功加载CLIP特征提取器")
        except Exception as e2:
            print(f"加载CLIP特征提取器失败: {e2}")
            # 创建简单的特征提取器作为最后的手段
            print("使用简单特征提取器")
            from transformers import CLIPFeatureExtractor
            feature_extractor = CLIPFeatureExtractor(
                size=224,
                do_resize=True,
                do_center_crop=True,
                crop_size=224,
                do_normalize=True,
                image_mean=[0.48145466, 0.4578275, 0.40821073],
                image_std=[0.26862954, 0.26130258, 0.27577711],
            )

    # 加载完整数据集
    full_dataset = VQARadDataset(
        json_path=json_path,
        image_dir=image_dir,
        tokenizer=tokenizer,
        feature_extractor=feature_extractor,
        max_length=max_length,  # 使用限制后的长度
        answer_type=answer_type
    )

    # 分割训练集和验证集 (80%训练, 20%验证)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )

    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=4
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=4
    )

    return train_loader, val_loader, full_dataset.num_answers, full_dataset.label_encoder


if __name__ == '__main__':
    train_loader, val_loader, num_answers, label_encoder = create_data_loaders(
        json_path=r"/home/zhouyuqing/datasets/VQA-RAD/VQA_RAD_Dataset_Public.json",
        image_dir=r"/home/zhouyuqing/datasets/VQA-RAD/Images"
    )

    # 测试数据加载器
    print("训练集批次:")
    for i, batch in enumerate(train_loader):
        print(f"批次 {i}:")
        print(f"  pixel_values: {batch['pixel_values'].shape}")
        print(f"  input_ids: {batch['input_ids'].shape}")
        print(f"  labels: {batch['labels'].shape}")
        if i >= 2:  # 只显示前3个批次
            break

    print("\n验证集批次:")
    for i, batch in enumerate(val_loader):
        print(f"批次 {i}:")
        print(f"  pixel_values: {batch['pixel_values'].shape}")
        print(f"  input_ids: {batch['input_ids'].shape}")
        print(f"  labels: {batch['labels'].shape}")
        if i >= 2:  # 只显示前3个批次
            break


