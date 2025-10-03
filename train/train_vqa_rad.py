import os
os.environ["http_proxy"]="http://10.109.70.3:7897"
os.environ["https_proxy"]="http://10.109.70.3:7897"

from datasets.datas_vqa_rad import create_data_loaders
from models.biomed_vqa import MultiGranularityBiomedVQA
from train import *

def main():
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 数据路径
    json_path = "/home/zhouyuqing/datasets/VQA-RAD/VQA_RAD_Dataset_Public.json"
    image_dir = "/home/zhouyuqing/datasets/VQA-RAD/Images"

    # 创建数据加载器 - 使用77作为最大序列长度
    print("Loading data...")
    train_loader, val_loader, num_answers, label_encoder = create_data_loaders(
        json_path=json_path,
        image_dir=image_dir,
        batch_size=16,  # 根据GPU内存调整
        max_length=77   # CLIP模型的最大序列长度
    )

    # 创建模型
    print("Creating model...")
    model = MultiGranularityBiomedVQA(
        num_answers=num_answers,
        hidden_dim=512,
        dropout=0.3
    )

    # 创建训练器
    trainer = VQATrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_answers=num_answers,
        device=device
    )

    # 开始训练
    best_accuracy = trainer.train(
        num_epochs=50,
        save_path='best_biomed_vqa_model.pth'
    )

    print(f"训练完成！最佳准确率: {best_accuracy:.2f}%")


if __name__ == "__main__":
    main()