import torch
from torch.utils.data import Dataset
import torchvision
import torchvision.transforms.functional as TF
import random

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]


class VOCDataset(Dataset):
    def __init__(self, root, year='2007', image_set='train', download=False):
        self.dataset = torchvision.datasets.VOCDetection(
            root=root, year=year, image_set=image_set, download=download
        )
        self.class_to_idx = {cls: idx + 1 for idx, cls in enumerate(VOC_CLASSES)}
        self.num_classes = len(VOC_CLASSES)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, target = self.dataset[idx]

        boxes = []
        labels = []

        annotation = target['annotation']
        objects = annotation.get('object', [])
        if not isinstance(objects, list):
            objects = [objects]

        for obj in objects:
            class_name = obj['name']
            if class_name not in self.class_to_idx:
                continue

            bndbox = obj['bndbox']
            xmin = float(bndbox['xmin'])
            ymin = float(bndbox['ymin'])
            xmax = float(bndbox['xmax'])
            ymax = float(bndbox['ymax'])

            if xmax <= xmin or ymax <= ymin:
                continue

            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(self.class_to_idx[class_name])

        img_tensor = TF.to_tensor(img)
        _, h, w = img_tensor.shape
        img_tensor = TF.resize(img_tensor, [512, 512])

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
            boxes[:, [0, 2]] = boxes[:, [0, 2]] * (512.0 / w)
            boxes[:, [1, 3]] = boxes[:, [1, 3]] * (512.0 / h)

        return img_tensor, {'boxes': boxes, 'labels': labels}


def collate_fn(batch):
    images, targets = zip(*batch)
    return torch.stack(images, dim=0), list(targets)


class MockDataset(Dataset):
    def __init__(self, size=8):
        self.size = size
        self.num_classes = 20
        self.class_to_idx = {cls: idx + 1 for idx, cls in enumerate(VOC_CLASSES)}

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        img = torch.rand(3, 512, 512)
        num_boxes = random.randint(1, 5)
        boxes = []
        labels = []
        for _ in range(num_boxes):
            x1 = random.uniform(0, 400)
            y1 = random.uniform(0, 400)
            x2 = random.uniform(x1 + 20, 512)
            y2 = random.uniform(y1 + 20, 512)
            boxes.append([x1, y1, x2, y2])
            labels.append(random.randint(1, 20))

        return img, {
            'boxes': torch.tensor(boxes, dtype=torch.float32),
            'labels': torch.tensor(labels, dtype=torch.int64)
        }
