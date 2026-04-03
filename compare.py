import torch
from torch.utils.data import DataLoader
from dataset import VOCDataset, collate_fn, MockDataset
from model import RetinaNet as CustomRetinaNet
from loss import AnchorGenerator, RetinaNetLoss
from main import train_one_epoch as custom_train_one_epoch, build_optimizer, build_scheduler
from torchvision.models.detection import retinanet_resnet50_fpn
from tqdm import tqdm
import argparse
import time
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def train_one_epoch_tv(model, optimizer, data_loader, device, epoch, num_epochs):
    model.train()
    total_loss = total_cls = total_reg = 0.0
    pbar = tqdm(data_loader, desc=f"Epoch [{epoch}/{num_epochs}]", leave=True)

    for batch_idx, (images, targets) in enumerate(pbar):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        total_cls  += loss_dict.get('classification',  torch.tensor(0.0)).item()
        total_reg  += loss_dict.get('bbox_regression', torch.tensor(0.0)).item()

        n = batch_idx + 1
        pbar.set_postfix({'loss': f'{total_loss/n:.4f}',
                          'cls':  f'{total_cls/n:.4f}',
                          'reg':  f'{total_reg/n:.4f}'})

    n = len(data_loader)
    return total_loss / n, total_cls / n, total_reg / n


def save_plots(custom_hist, retina_hist, epochs, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    xs = list(range(1, epochs + 1))

    specs = [
        ('total', 'Total Loss',          'total_loss.png'),
        ('cls',   'Classification Loss', 'cls_loss.png'),
        ('reg',   'Regression Loss',     'reg_loss.png'),
    ]

    paths = []
    for key, title, filename in specs:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(xs, custom_hist[key], label='Custom RetinaNet (Ours)',
                color='#2196F3', linewidth=2, marker='o', markersize=5)
        ax.plot(xs, retina_hist[key], label='Torchvision RetinaNet',
                color='#4CAF50', linewidth=2, marker='s', markersize=5)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss',  fontsize=12)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(xs)
        plt.tight_layout()
        path = os.path.join(save_dir, filename)
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        paths.append(path)
        print(f'  Saved: {path}')

    return paths


def main():
    parser = argparse.ArgumentParser(description='RetinaNet Comparison: Custom vs Torchvision')
    parser.add_argument('--epochs',     type=int,   default=12)
    parser.add_argument('--batch-size', type=int,   default=4)
    parser.add_argument('--lr',         type=float, default=1e-4)
    parser.add_argument('--optimizer',  type=str,   default='adam', choices=['adam', 'sgd'])
    parser.add_argument('--image-set',  type=str,   default='trainval',
                        choices=['train', 'trainval', 'val', 'test'])
    parser.add_argument('--data-root',  type=str,   default='./data')
    parser.add_argument('--save-dir',   type=str,   default='results')
    parser.add_argument('--mock',       action='store_true')
    parser.add_argument('--device',     type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device   = torch.device(args.device)
    use_cuda = device.type == 'cuda'
    if use_cuda:
        torch.backends.cudnn.benchmark = True

    print(f'Device   : {device}')
    if torch.cuda.is_available():
        print(f'GPU      : {torch.cuda.get_device_name(0)}')
    else:
        print('GPU      : not available — running on CPU')
    print(f'Optimizer: {args.optimizer.upper()}  lr={args.lr}')

    if args.mock:
        dataset = MockDataset()
        print('Dataset  : Synthetic mock (8 images)\n')
    else:
        dataset = VOCDataset(root=args.data_root, year='2007',
                             image_set=args.image_set, download=True)
        print(f'Dataset  : Pascal VOC 2007  split={args.image_set}\n')

    num_classes = dataset.num_classes
    data_loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=0, pin_memory=use_cuda,
    )

    # ── MODEL A — Custom from-scratch ─────────────────────────────────
    print('=' * 65)
    print('  MODEL A — Custom from-scratch RetinaNet + Focal Loss')
    print('=' * 65)

    custom_model = CustomRetinaNet(
        num_classes=num_classes, pretrained_backbone=not args.mock
    ).to(device)
    anchor_generator = AnchorGenerator()
    criterion        = RetinaNetLoss(num_classes=num_classes, alpha=0.25, gamma=2.0)
    custom_opt       = build_optimizer(custom_model, args)
    custom_sched     = build_scheduler(custom_opt, args, len(data_loader))

    custom_hist = {'total': [], 'cls': [], 'reg': []}
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        loss, cls, reg = custom_train_one_epoch(
            custom_model, custom_opt, custom_sched, data_loader,
            device, epoch, args.epochs, anchor_generator, criterion
        )
        custom_hist['total'].append(loss)
        custom_hist['cls'].append(cls)
        custom_hist['reg'].append(reg)
        print(f'  Epoch {epoch:>3}/{args.epochs}  Loss={loss:.4f}  Cls={cls:.4f}  Reg={reg:.4f}')
    custom_time = time.time() - t0

    # ── MODEL B — Torchvision RetinaNet ───────────────────────────────
    print()
    print('=' * 65)
    print('  MODEL B — Torchvision RetinaNet (official baseline)')
    print('=' * 65)

    retina_model = retinanet_resnet50_fpn(
        weights=None,
        weights_backbone='DEFAULT' if not args.mock else None,
        num_classes=num_classes + 1,
        min_size=512,
        max_size=512,
    ).to(device)
    # Paper specifies smooth L1; torchvision defaults to plain L1 — patch to match.
    retina_model.head.regression_head._loss_type = 'smooth_l1'
    retina_model.head.regression_head._loss_cnf  = {'beta': 1.0}
    retina_opt = build_optimizer(retina_model, args)

    retina_hist = {'total': [], 'cls': [], 'reg': []}
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        loss, cls, reg = train_one_epoch_tv(
            retina_model, retina_opt, data_loader, device, epoch, args.epochs
        )
        retina_hist['total'].append(loss)
        retina_hist['cls'].append(cls)
        retina_hist['reg'].append(reg)
        print(f'  Epoch {epoch:>3}/{args.epochs}  Loss={loss:.4f}  Cls={cls:.4f}  Reg={reg:.4f}')
    retina_time = time.time() - t0

    # ── COMPARISON TABLE ──────────────────────────────────────────────
    SEP = '+' + '-' * 26 + '+' + '-' * 20 + '+' + '-' * 20 + '+'

    def row(label, a, b):
        return f'| {label:<24} | {str(a):<18} | {str(b):<18} |'

    c_loss, c_cls, c_reg = (custom_hist[k][-1] for k in ('total', 'cls', 'reg'))
    r_loss, r_cls, r_reg = (retina_hist[k][-1] for k in ('total', 'cls', 'reg'))

    print()
    print('=' * 69)
    print('  COMPARISON RESULTS')
    print('=' * 69)
    print(SEP)
    print(row('Metric', 'Custom (Scratch)', 'Torchvision'))
    print(SEP)
    print(row('Optimizer',         args.optimizer.upper(), args.optimizer.upper()))
    print(row('Epochs',            args.epochs,            args.epochs))
    print(row('Learning Rate',     args.lr,                args.lr))
    print(SEP)
    print(row('Final Total Loss',  f'{c_loss:.4f}',        f'{r_loss:.4f}'))
    print(row('  Cls Loss',        f'{c_cls:.4f}',         f'{r_cls:.4f}'))
    print(row('  Reg Loss',        f'{c_reg:.4f}',         f'{r_reg:.4f}'))
    print(row('Training Time (s)', f'{custom_time:.0f}',   f'{retina_time:.0f}'))
    print(SEP)

    # ── PLOTS ─────────────────────────────────────────────────────────
    print()
    save_plots(custom_hist, retina_hist, args.epochs, args.save_dir)
    print()


if __name__ == '__main__':
    main()
