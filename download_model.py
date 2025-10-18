import os

# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

os.environ['http_proxy'] = 'http://10.109.70.128:7897'
os.environ['https_proxy'] = 'http://10.109.70.128:7897'

# -*- coding: utf-8 -*-
"""
离线优先的 BiomedCLIP 下载+加载+测试脚本（可读性版）
- 下载到指定 target_dir
- 将 HF_HUB_CACHE 指向该目录，open_clip 会本地加载
- 正确使用 context_length=256
"""

import os
import io
import hashlib
from urllib.request import urlopen, urlretrieve

# ========= 只改这里 =========
args = {
    "repo_id": "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
    "target_dir": "/home/zhouyuqing/Models/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
    "device": "cuda",        # "cuda" 或 "cpu"
    "context_length": 256,   # BiomedCLIP 使用 256
    "download_images": True, # 是否把示例图片也拉到本地
    "topk": 3,               # 每张图展示前 topk 类别
}
# ==========================

def _check_deps():
    miss = []
    try:
        import torch  # noqa
    except Exception:
        miss.append("torch")
    try:
        import open_clip  # noqa
    except Exception:
        miss.append("open_clip_torch")
    try:
        from huggingface_hub import snapshot_download  # noqa
    except Exception:
        miss.append("huggingface_hub")
    try:
        from PIL import Image  # noqa
    except Exception:
        miss.append("Pillow")
    if miss:
        raise RuntimeError(
            "缺少依赖：{}\n请安装：pip install torch open_clip_torch huggingface_hub Pillow".format(", ".join(miss))
        )

def download_model_to(target_dir: str, repo_id: str):
    """将模型完整下载到 target_dir，并返回实际落盘目录"""
    from huggingface_hub import snapshot_download

    os.makedirs(target_dir, exist_ok=True)

    # 设定缓存目录到 target_dir，让 open_clip 也能在该目录找到文件
    os.environ["HF_HUB_CACHE"] = target_dir
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")  # 大文件更稳

    local_dir = snapshot_download(
        repo_id=repo_id,
        local_dir=target_dir,
        # 新版已不需要 symlinks；直接落盘
        ignore_patterns=None,
        # local_files_only=False -> 若本地缺文件会联网拉取
        local_files_only=False,
    )
    return local_dir

def verify_files(model_dir: str):
    """检查关键文件是否齐全"""
    must_have = [
        "open_clip_config.json",
        "open_clip_pytorch_model.bin",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",  # PubMedBERT tokenizer 相关
    ]
    missing = [f for f in must_have if not os.path.exists(os.path.join(model_dir, f))]
    return missing

def local_example_images_dir():
    d = os.path.join(args["target_dir"], "example_data_local")
    os.makedirs(d, exist_ok=True)
    return d

def download_example_images():
    """将模型卡示例图片下载到本地，供离线测试"""
    base = (
        "https://huggingface.co/microsoft/"
        "BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/resolve/main/"
        "example_data/biomed_image_classification_example_data/"
    )
    names = [
        "squamous_cell_carcinoma_histopathology.jpeg",
        "H_and_E_histopathology.jpg",
        "bone_X-ray.jpg",
        "adenocarcinoma_histopathology.jpg",
        "covid_line_chart.png",
        "IHC_histopathology.jpg",
        "chest_X-ray.jpg",
        "brain_MRI.jpg",
        "pie_chart.png",
    ]
    dst_dir = local_example_images_dir()
    saved = []
    for n in names:
        url = base + n
        dst = os.path.join(dst_dir, n)
        if not os.path.exists(dst):
            urlretrieve(url, dst)
        saved.append(dst)
    return saved

def load_openclip_from_local(repo_id: str):
    """
    通过 hf-hub:<repo_id> 加载，但因为我们把 HF_HUB_CACHE 指到了 target_dir，
    所以会优先使用本地缓存文件（无需再次下载）
    """
    import torch
    import open_clip

    mid = f"hf-hub:{repo_id}"
    model, preprocess = open_clip.create_model_from_pretrained(mid)
    tokenizer = open_clip.get_tokenizer(mid)
    # 提示下图像尺寸等信息
    try:
        image_size = getattr(model.visual, "image_size", None)
    except Exception:
        image_size = None
    print("== MODEL INFO ==")
    print(f"- source: {mid} (local cache: {args['target_dir']})")
    print(f"- image_size: {image_size}")
    print(f"- tokenizer: {tokenizer}")
    print()
    return model, preprocess, tokenizer

def run_zero_shot(model, preprocess, tokenizer, image_files, labels, context_length, device, topk):
    import torch
    from PIL import Image

    use_cuda = torch.cuda.is_available() and device == "cuda"
    device = torch.device("cuda" if use_cuda else "cpu")
    model = model.to(device).eval()

    # 准备图像 batch
    imgs = []
    for f in image_files:
        img = Image.open(f).convert("RGB")
        imgs.append(preprocess(img))
    images = torch.stack(imgs).to(device)

    # 文本提示
    prompts = [f"this is a photo of {lbl}" for lbl in labels]
    text = tokenizer(prompts, context_length=context_length).to(device)

    with torch.no_grad():
        image_features, text_features, logit_scale = model(images, text)
        logits = (logit_scale * image_features @ text_features.t()).softmax(dim=-1)
        probs = logits.detach().cpu()
        topk = min(topk, len(labels))

    print("== ZERO-SHOT RESULTS ==")
    for i, f in enumerate(image_files):
        top_probs, top_idx = probs[i].topk(topk)
        print(os.path.basename(f) + ":")
        for j in range(topk):
            k = top_idx[j].item()
            p = top_probs[j].item()
            print(f"  {labels[k]}: {p:.4f}")
        print()

def main():
    _check_deps()

    repo_id = args["repo_id"]
    target = args["target_dir"]

    print("== CONFIG ==")
    for k, v in args.items():
        if k != "labels":
            print(f"- {k}: {v}")
    print()

    # 1) 下载到指定目录（并设置本地缓存到该目录）
    print("[*] Downloading model to target_dir ...")
    model_dir = download_model_to(target, repo_id=repo_id)
    print(f"[ok] Files stored under: {model_dir}")

    # 2) 校验关键文件
    missing = verify_files(model_dir)
    if missing:
        print("[!] Missing expected files:")
        for m in missing:
            print("   -", m)
        raise SystemExit(2)
    else:
        print("[ok] Required files exist.")
    print()

    # 3) （可选）下载示例图片到本地
    if args["download_images"]:
        print("[*] Downloading example images locally ...")
        image_files = download_example_images()
        print(f"[ok] {len(image_files)} images at: {local_example_images_dir()}")
    else:
        image_files = []
    print()

    # 4) 本地加载+测试
    print("[*] Loading model from local cache and running a zero-shot test ...")
    model, preprocess, tokenizer = load_openclip_from_local(repo_id)

    print(f"model:\n{model}\n")

    labels = [
        "adenocarcinoma histopathology",
        "brain MRI",
        "covid line chart",
        "squamous cell carcinoma histopathology",
        "immunohistochemistry histopathology",
        "bone X-ray",
        "chest X-ray",
        "pie chart",
        "hematoxylin and eosin histopathology",
    ]
    # 如果你想只测几张，把 image_files 列表裁剪一下
    run_zero_shot(
        model=model,
        preprocess=preprocess,
        tokenizer=tokenizer,
        image_files=image_files[:3] if image_files else image_files,  # 演示先测前3张
        labels=labels,
        context_length=args["context_length"],
        device=args["device"],
        topk=args["topk"],
    )
    print("[done] Everything OK. You can now point your training代码到该目录做微调。")

if __name__ == "__main__":
    main()
