"""视觉模型结构与确定性预处理；部署推理不下载权重。"""
import torch
from torch import nn
from torchvision import models, transforms

NAMES = ["ResNet18", "MobileNetV3Small"]
CROP_BORDER = 5


def preprocess(image):
    image = image.convert("RGB")
    width, height = image.size
    if min(width, height) < 32:
        raise ValueError("图片尺寸过小，请上传至少 32×32 像素的检测图像。")
    image = image.crop((CROP_BORDER, CROP_BORDER, width - CROP_BORDER, height - CROP_BORDER))
    return transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225])
    ])(image)


class VisionModel(nn.Module):
    def __init__(self, name, pretrained=False):
        super().__init__()
        if name == "ResNet18":
            self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            self.backbone.fc = nn.Identity()
            dimensions = 512
        elif name == "MobileNetV3Small":
            self.backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
            self.backbone.classifier = nn.Identity()
            dimensions = 576
        else:
            raise ValueError("未知视觉模型。")
        self.register_buffer("feature_mean", torch.zeros(dimensions))
        self.register_buffer("feature_scale", torch.ones(dimensions))
        self.head = nn.Linear(dimensions, 6)

    def forward(self, images):
        features = self.backbone(images)
        return self.head((features - self.feature_mean) / self.feature_scale)

    @property
    def cam_layer(self):
        return self.backbone.layer4 if hasattr(self.backbone, "layer4") else self.backbone.features[-1]
