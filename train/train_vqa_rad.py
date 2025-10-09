import os
os.environ["http_proxy"]="http://10.109.70.3:7897"
os.environ["https_proxy"]="http://10.109.70.3:7897"


# ===== train_vqa_rad.py =====
import random, numpy as np, torch
from datasets.datas_vqa_rad import create_data_loaders
from models.vqa_model import MOEEnhanceBiomedVQA
from train import UnifiedVQATrainer
from utils.load_biomedclip import load_biomedclip_model
# from models.bypass_gated_ensembler import BypassGatedEnsembler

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
    main_model = MOEEnhanceBiomedVQA(
        model=biomed_model,
        num_answers=num_answers,
        hidden_dim=512, dropout=0.3,
        # 建议把这些参数在 vqa_model 里透传给 MultiExpertFusion:
        expert_top_k=8,
        gate_temperature=2.5,   #起点2.5, 训练里退火到 1.0
        gate_gumbel=False
    )

    """
    
    # --- (2) 新增：构建 METER 旁路（复用主模型的 BiomedCLIP 编码器即可） ---
    bypass_model = METERBypassVQA(
        clip_backbone=biomed_model,   # 直接共用 backbone，显存更省
        feat_dim=512,                        # 如果 backbone 输出不是 512，旁路内部有惰性投影兜底
        num_classes=num_answers,
        fusion_layers=4, fusion_heads=8, fusion_mlp_ratio=4.0,
        use_cls_token=True, dropout=0.1
    )

    # --- (3) 新增：用按样本 gate 融合两路（外层封装） ---
    # 说明：
    # - feat_dim=512：如果你的主模型 forward 会在返回字典里带 'fused' 向量（推荐），就用 512；
    #   若暂时没有 'fused'，可把 feat_dim=None（或 4），封装会自动回退到 logits 置信度特征。
    model = BypassGatedEnsembler(
        main_model=main_model,
        bypass_model=bypass_model,
        num_classes=num_answers,
        feat_dim=512,  # 若主/旁路没返回 fused，可改为 None（自动推断/回退）
        gate_hidden=256,
        gate_dropout=0.1,
        gate_init_bias=0.0,  # 想一开始更信主模型可设 +1.0；更信旁路设 -1.0
        use_classwise_gate=False,  # 先用标量 α，更稳
        gate_entropy_weight=0.0,  # 先关正则；稳定后可开 0.01
        diversity_weight=0.0,  # 先关；想进一步降相关性再开 0.01
        freeze_bypass=True  # 上面已经手动冻结了；这里为显式一致
    )

    # 初期建议：冻结旁路参数，只训练外层 gate（以及主模型）
    for p in bypass_model.parameters():
        p.requires_grad = False
    bypass_model.eval()
    
    """


    save_path = "/home/zhouyuqing/Models/MoEBiomedVQA/best_moe_biomed_vqa_model.pth"
    epochs = 600
    freeze = 5
    aux_w  = 0.1
    amp    = True


    trainer = UnifiedVQATrainer(
        model=main_model,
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
