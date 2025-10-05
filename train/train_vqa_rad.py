import os
os.environ["http_proxy"]="http://10.109.70.3:7897"
os.environ["https_proxy"]="http://10.109.70.3:7897"

from datasets.datas_vqa_rad import create_data_loaders
from models.vqa_model import MultiGranularityBiomedVQA,MOEEnhanceBiomedVQA
from train import *
from utils.load_biomedclip import load_biomedclip_model

def main_vqa_rad():
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    

    # 数据路径
    json_path = "/home/zhouyuqing/datasets/VQA-RAD/VQA_RAD_Dataset_Public.json"
    image_dir = "/home/zhouyuqing/datasets/VQA-RAD/Images"
    

    #加载预训练模型
    model_path=r"/home/zhouyuqing/Models/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    biomed_model,preprocess,tokenizer=load_biomedclip_model(model_path)
    
    
    # 创建数据加载器 -
    print("Loading data...")
    train_loader, val_loader, num_answers, label_encoder = create_data_loaders(
        preprocess=preprocess,
        tokenizer=tokenizer,
        json_path=json_path,
        image_dir=image_dir,
        batch_size=128,  # 根据GPU内存调整
    )

    # 创建模型
    print("Creating model...")
    model = MultiGranularityBiomedVQA(
        model=biomed_model,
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
        num_epochs=600,
        save_dir=r"/home/zhouyuqing/Models/MoEBiomedVQA"
    )

    print(f"训练完成！最佳准确率: {best_accuracy:.2f}%")


def main_moe_vqa_rad():
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 数据路径
    json_path = "/home/zhouyuqing/datasets/VQA-RAD/VQA_RAD_Dataset_Public.json"
    image_dir = "/home/zhouyuqing/datasets/VQA-RAD/Images"

    #加载预训练模型
    model_path=r"/home/zhouyuqing/Models/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    biomed_model,preprocess,tokenizer=load_biomedclip_model(model_path)


    # 创建数据加载器 -
    print("Loading data...")
    train_loader, val_loader, num_answers, label_encoder = create_data_loaders(
        preprocess=preprocess,
        tokenizer=tokenizer,
        json_path=json_path,
        image_dir=image_dir,
        batch_size=32,  # 根据GPU内存调整
    )

    # 创建MOE增强模型
    print("Creating MOE-enhanced model...")
    model = MOEEnhanceBiomedVQA(
        model=biomed_model,
        num_answers=num_answers,
        hidden_dim=512,
        dropout=0.3,
        num_fusion_experts=4,      # 融合专家数量
        num_classifier_experts=3   # 分类专家数量
    )

    # 创建MOE训练器
    trainer = MOEVQATrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_answers=num_answers,
        device=device
    )

    # 开始训练
    best_accuracy = trainer.train(
        num_epochs=600,
        save_path='best_moe_biomed_vqa_model.pth'
    )
    print(f"Label encoder saved. Best accuracy: {best_accuracy:.2f}%")


if __name__ == "__main__":
    # main_vqa_rad()
    main_moe_vqa_rad()