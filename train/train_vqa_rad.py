import os
os.environ["http_proxy"]="http://10.109.70.3:7897"
os.environ["https_proxy"]="http://10.109.70.3:7897"


# ===== train_vqa_rad.py =====
import os, random, numpy as np, torch
from datasets.datas_vqa_rad import create_data_loaders
from models.vqa_model import MOEEnhanceBiomedVQA
from train import UnifiedVQATrainer
from utils.load_biomedclip import load_biomedclip_model

def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main(use_moe=True):
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using device:", device)

    # 数据
    json_path  = "/home/zhouyuqing/datasets/VQA-RAD/VQA_RAD_Dataset_Public.json"
    image_dir  = "/home/zhouyuqing/datasets/VQA-RAD/Images"

    # 预训练 BiomedCLIP
    model_path = "/home/zhouyuqing/Models/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    biomed_model, preprocess, tokenizer = load_biomedclip_model(model_path)

    print("Loading data...")
    bs = 32 if use_moe else 128
    train_loader, val_loader, num_answers, _ = create_data_loaders(
        preprocess=preprocess, tokenizer=tokenizer,
        json_path=json_path, image_dir=image_dir,
        batch_size=bs,
    )

    # 模型MoE
    print("Creating MOE-enhanced model...")
    model = MOEEnhanceBiomedVQA(
        model=biomed_model,
        num_answers=num_answers,
        hidden_dim=512, dropout=0.3,
        # 建议把这些参数在 vqa_model 里透传给 MultiExpertFusion:
        expert_top_k=8,
        gate_temperature=1.5,   # 训练里退火到 1.0
        gate_gumbel=False
    )
    save_path = "/home/zhouyuqing/Models/MoEBiomedVQA/best_moe_biomed_vqa_model.pth"
    epochs = 400
    freeze = 5
    aux_w  = 0.1
    amp    = True

    trainer = UnifiedVQATrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_answers=num_answers,
        device=device,
        freeze_backbone_epochs=freeze,
        aux_weight=aux_w,
        use_amp=amp
    )

    best = trainer.train(num_epochs=epochs, save_path=save_path)
    print(f"Done. Best acc: {best:.2f}%")

if __name__ == "__main__":
    main(use_moe=True)
