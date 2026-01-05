#!/usr/bin/env python3
"""
CLIP模型下载脚本
支持下载多种CLIP模型变体
"""

import os
import argparse
import open_clip


# 可用的模型列表
AVAILABLE_MODELS = {
    "ViT-B-32": "laion2b_s34b_b79k",
    "ViT-B-16": "laion2b_s34b_b88k",
    "ViT-L-14": "laion2b_s32b_b82k",
    "ViT-H-14": "laion2b_s32b_b79k",
    "ViT-g-14": "laion2b_s34b_b88k",
}


def download_clip_model(model_name: str = "ViT-B-32",
                        pretrained: str = None,
                        cache_dir: str = "./models"):
    """
    下载CLIP模型

    Args:
        model_name: 模型架构名称 (如 ViT-B-32, ViT-L-14)
        pretrained: 预训练权重名称
        cache_dir: 模型缓存目录

    Returns:
        model: CLIP模型
        preprocess: 图像预处理函数
        tokenizer: 文本分词器
    """

    # 创建缓存目录
    os.makedirs(cache_dir, exist_ok=True)

    # 设置缓存路径
    os.environ["OPEN_CLIP_CACHE_DIR"] = cache_dir

    # 获取预训练权重名称
    if pretrained is None:
        pretrained = AVAILABLE_MODELS.get(model_name, "openai")

    print(f"正在下载CLIP模型: {model_name}")
    print(f"预训练权重: {pretrained}")
    print(f"缓存目录: {cache_dir}")
    print("-" * 50)

    # 下载并加载模型
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name,
        pretrained=pretrained,
        cache_dir=cache_dir
    )

    # 获取分词器
    tokenizer = open_clip.get_tokenizer(model_name)

    print("-" * 50)
    print(f"✓ 模型 {model_name} 下载完成!")
    print(f"  模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    return model, preprocess, tokenizer


def list_available_models():
    """列出所有可用的模型"""
    print("可用的CLIP模型:")
    print("-" * 50)
    for model_name, pretrained in AVAILABLE_MODELS.items():
        print(f"  {model_name}: {pretrained}")
    print("-" * 50)
    print("\n其他可用模型 (open_clip):")
    for name in open_clip.list_pretrained():
        print(f"  {name}")


def main():
    parser = argparse.ArgumentParser(description="下载CLIP模型")
    parser.add_argument(
        "--model",
        type=str,
        default="ViT-B-32",
        help="模型名称 (默认: ViT-B-32)"
    )
    parser.add_argument(
        "--pretrained",
        type=str,
        default=None,
        help="预训练权重名称"
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="./models",
        help="模型缓存目录 (默认: ./models)"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="列出所有可用模型"
    )

    args = parser.parse_args()

    if args.list:
        list_available_models()
        return

    download_clip_model(
        model_name=args.model,
        pretrained=args.pretrained,
        cache_dir=args.cache_dir
    )


if __name__ == "__main__":
    main()
