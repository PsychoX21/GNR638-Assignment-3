import torch
import torch.nn as nn
import math
import torchvision.models as models


class ResNetBackbone(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        resnet = models.resnet50(weights=weights)

        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2  # C3: stride 8,  out 512ch
        self.layer3 = resnet.layer3  # C4: stride 16, out 1024ch
        self.layer4 = resnet.layer4  # C5: stride 32, out 2048ch

        for param in self.conv1.parameters():
            param.requires_grad = False
        for param in self.bn1.parameters():
            param.requires_grad = False
        for param in self.layer1.parameters():
            param.requires_grad = False

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        c3 = self.layer2(x)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c3, c4, c5
    
    def train(self, mode=True):
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
                m.weight.requires_grad = False
                m.bias.requires_grad = False


class FeaturePyramidNetwork(nn.Module):
    def __init__(self, in_channels_list=(512, 1024, 2048), out_channels=256):
        super().__init__()

        self.lateral_c5 = nn.Conv2d(in_channels_list[2], out_channels, 1)
        self.lateral_c4 = nn.Conv2d(in_channels_list[1], out_channels, 1)
        self.lateral_c3 = nn.Conv2d(in_channels_list[0], out_channels, 1)

        self.smooth_p5 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.smooth_p4 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.smooth_p3 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

        self.p6 = nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1)
        self.p7 = nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1)

    def forward(self, c3, c4, c5):
        p5_in = self.lateral_c5(c5)
        p5 = self.smooth_p5(p5_in)

        p4_in = self.lateral_c4(c4) + nn.functional.interpolate(p5_in, size=c4.shape[-2:], mode='nearest')
        p4 = self.smooth_p4(p4_in)

        p3_in = self.lateral_c3(c3) + nn.functional.interpolate(p4_in, size=c3.shape[-2:], mode='nearest')
        p3 = self.smooth_p3(p3_in)

        p6 = self.p6(p5)
        p7 = self.p7(nn.functional.relu(p6))

        return [p3, p4, p5, p6, p7]


class ClassificationHead(nn.Module):
    def __init__(self, in_channels=256, num_anchors=9, num_classes=20, prior_prob=0.01):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors

        layers = []
        for _ in range(4):
            layers += [nn.Conv2d(in_channels, in_channels, 3, padding=1), nn.ReLU(inplace=True)]
        self.convs = nn.Sequential(*layers)
        self.cls_logits = nn.Conv2d(in_channels, num_anchors * num_classes, 3, padding=1)

        for m in self.convs.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.constant_(m.bias, 0)

        nn.init.normal_(self.cls_logits.weight, std=0.01)
        nn.init.constant_(self.cls_logits.bias, -math.log((1.0 - prior_prob) / prior_prob))

    def forward(self, x):
        logits = self.cls_logits(self.convs(x))
        N, _, H, W = logits.shape
        return logits.permute(0, 2, 3, 1).contiguous().view(N, -1, self.num_classes)


class RegressionHead(nn.Module):
    def __init__(self, in_channels=256, num_anchors=9):
        super().__init__()
        layers = []
        for _ in range(4):
            layers += [nn.Conv2d(in_channels, in_channels, 3, padding=1), nn.ReLU(inplace=True)]
        self.convs = nn.Sequential(*layers)
        self.bbox_reg = nn.Conv2d(in_channels, num_anchors * 4, 3, padding=1)

        for m in self.convs.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.constant_(m.bias, 0)

        nn.init.normal_(self.bbox_reg.weight, std=0.01)
        nn.init.constant_(self.bbox_reg.bias, 0)

    def forward(self, x):
        bbox = self.bbox_reg(self.convs(x))
        N, _, H, W = bbox.shape
        return bbox.permute(0, 2, 3, 1).contiguous().view(N, -1, 4)


class RetinaNet(nn.Module):
    def __init__(self, num_classes=20, pretrained_backbone=True):
        super().__init__()
        self.backbone = ResNetBackbone(pretrained=pretrained_backbone)
        self.fpn = FeaturePyramidNetwork()
        self.cls_head = ClassificationHead(num_classes=num_classes)
        self.reg_head = RegressionHead()

    def forward(self, images):
        device = images.device
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        images = (images - mean) / std

        c3, c4, c5 = self.backbone(images)
        features = self.fpn(c3, c4, c5)

        cls_preds = torch.cat([self.cls_head(f) for f in features], dim=1)
        reg_preds = torch.cat([self.reg_head(f) for f in features], dim=1)

        return cls_preds, reg_preds, features
