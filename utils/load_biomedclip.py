import os
os.environ["http_proxy"]="http://10.109.70.3:7897"
os.environ["https_proxy"]="http://10.109.70.3:7897"

import torch
import open_clip
import json

# 在训练代码中复制预处理代码的模型加载逻辑
def load_biomedclip_model(model_path):
    """使用与预处理相同的代码加载模型"""
    # 1. 读取本地模型配置
    config_path = os.path.join(model_path, "open_clip_config.json")
    with open(config_path, "r") as f:
        config_json = json.load(f)

    # 2. 注册本地模型
    model_name = "biomedclip_local"
    if model_name not in open_clip.factory._MODEL_CONFIGS:
        open_clip.factory._MODEL_CONFIGS[model_name] = config_json["model_cfg"]

    # 3. 定位权重文件
    primary_path = os.path.join(model_path, "open_clip_pytorch_model.bin")
    secondary_path = os.path.join(model_path, "pytorch_model.bin")

    if os.path.exists(primary_path):
        final_pretrained_path = primary_path
    else:
        final_pretrained_path = secondary_path

    # 4. 加载模型和预处理
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name=model_name,
        pretrained=final_pretrained_path,
    )

    tokenizer = open_clip.get_tokenizer(model_name)

    return model, preprocess, tokenizer

def test_feature_extractor(model_path):
    model,preprocess,tokenizer=load_biomedclip_model(model_path)
    model.eval()

    print("---------------START---------------")
    print(model)
    print("--------------- END ---------------")

    #测试图像
    test_image=torch.randn(1,3,224,224)
    text_text=["what is this image?"]

    with torch.no_grad():
        #提取图像特征
        image_features=model.encode_image(test_image)
        print(f"图像特征形状:{image_features.shape}")

        #提取文本特征
        text_tokens=tokenizer(text_text)
        text_features=model.encode_text(text_tokens)
        print(f"文本特征形状:{text_features.shape}")

    print("特征提取器测试通过!")

if __name__ == "__main__":
    test_feature_extractor(r"/home/zhouyuqing/Models/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")

