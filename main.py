import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import VOCDataset, collate_fn, MockDataset
from model import RetinaNet
from loss import AnchorGenerator, RetinaNetLoss
from tqdm import tqdm
import argparse


def build_optimizer(model, args):
    if args.optimizer == 'sgd':
        return optim.SGD(
            model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4
        )
    return optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)


def build_scheduler(optimizer, args, steps_per_epoch):
    if args.optimizer == 'sgd':
        total_steps = args.epochs * steps_per_epoch
        milestones = [int(total_steps * 0.6), int(total_steps * 0.8)]
        return optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)
    return None


def train_one_epoch(model, optimizer, scheduler, data_loader, device, epoch, num_epochs, anchor_generator, criterion):
    model.train()

    total_loss = total_cls = total_reg = 0.0
    pbar = tqdm(data_loader, desc=f"Epoch [{epoch}/{num_epochs}]", leave=True)

    for batch_idx, (images, targets) in enumerate(pbar):
        images = images.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        cls_preds, reg_preds, features = model(images)
        anchors = anchor_generator(images.shape[-2:], features)

        cls_loss, reg_loss = criterion(anchors, cls_preds, reg_preds, targets)
        loss = cls_loss + reg_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()
        total_cls += cls_loss.item()
        total_reg += reg_loss.item()

        avg_loss = total_loss / (batch_idx + 1)
        avg_cls = total_cls / (batch_idx + 1)
        avg_reg = total_reg / (batch_idx + 1)

        pbar.set_postfix({
            'loss': f'{avg_loss:.4f}',
            'cls': f'{avg_cls:.4f}',
            'reg': f'{avg_reg:.4f}',
        })

    n = len(data_loader)
    return total_loss / n, total_cls / n, total_reg / n


def main():
    parser = argparse.ArgumentParser(description='RetinaNet — Focal Loss from Scratch')
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'sgd'],
                        help='adam (default, faster convergence) | sgd (paper setting, needs more epochs)')
    parser.add_argument('--image-set', type=str, default='trainval',
                        choices=['train', 'trainval', 'val', 'test'],
                        help='VOC image split to train on')
    parser.add_argument('--data-root', type=str, default='./data')
    parser.add_argument('--mock', action='store_true', help='Use synthetic data for a quick dry-run')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    use_cuda = device.type == 'cuda'

    if use_cuda:
        torch.backends.cudnn.benchmark = True

    print(f'\nDevice : {device}')
    print(f'Optimizer : {args.optimizer.upper()}  lr={args.lr}')

    if args.mock:
        print('Dataset : Synthetic mock (8 images)\n')
        dataset = MockDataset()
    else:
        print(f'Dataset : Pascal VOC 2007  split={args.image_set}\n')
        dataset = VOCDataset(root=args.data_root, year='2007',
                             image_set=args.image_set, download=True)

    data_loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=0,
        pin_memory=use_cuda,
    )

    model = RetinaNet(num_classes=dataset.num_classes,
                      pretrained_backbone=not args.mock).to(device)
    anchor_generator = AnchorGenerator()
    criterion = RetinaNetLoss(num_classes=dataset.num_classes, alpha=0.25, gamma=2.0)

    optimizer = build_optimizer(model, args)
    scheduler = build_scheduler(optimizer, args, len(data_loader))

    print(f'Training for {args.epochs} epoch(s) — {len(dataset)} images  '
          f'batch={args.batch_size}\n')
    print('=' * 65)

    for epoch in range(1, args.epochs + 1):
        avg_loss, avg_cls, avg_reg = train_one_epoch(
            model, optimizer, scheduler, data_loader,
            device, epoch, args.epochs, anchor_generator, criterion
        )
        print(f'  Epoch {epoch:>3}/{args.epochs}  '
              f'Loss={avg_loss:.4f}  Cls={avg_cls:.4f}  Reg={avg_reg:.4f}')

    print('=' * 65)
    print('Training complete.\n')
    print('To train on real VOC data run:')
    print('  python main.py --epochs 12 --batch-size 4 --image-set trainval')
    print('  (add --optimizer sgd --lr 0.01 to match the paper exactly)\n')


if __name__ == '__main__':
    main()
