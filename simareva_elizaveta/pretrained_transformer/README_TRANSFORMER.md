# PointRend + ResNet-101 + Transformer

В архиве сохранён исходный проект и добавлена отдельная экспериментальная версия.

## Архитектура эксперимента

`ImageNet-pretrained ResNet-101 -> Transformer Encoder на res5 -> FPN -> SemanticFPN Head -> PointRend`

### Что изменено
- Добавлен `modeling/transformer_block.py`.
- В `modeling/model.py` добавлен необязательный блок `Res5Transformer`, подключаемый после `res5` и перед FPN.
- Выход Transformer имеет прежнюю форму `[B, 2048, H, W]`, поэтому FPN и PointRend не переписывались.
- ResNet-101 загружает ImageNet-веса через существующий `backbone/pretrained.py`.
- Для предобученного ResNet в ноутбуке задан меньший learning rate (`1e-5`), для новых слоёв — `1e-4`.

### Что оставлено без изменений
- ResNet-101 как backbone и его механизм загрузки ImageNet-весов.
- FPN.
- SemanticFPN Head.
- PointRend Point Head, sampling, loss и coarse-to-fine inference.
- Oxford-IIIT Pet и бинарные маски.

## Как запускать

1. Распакуйте архив.
2. Откройте папку проекта `pretrained_transformer` как рабочую директорию Jupyter.
3. Запустите `point_rend_transformer.ipynb` сверху вниз.
4. При первом запуске `pretrained_backbone=True` может скачать ImageNet-веса ResNet-101 через torchvision.
5. Лучшая модель эксперимента сохранится отдельно: `best_point_rend_resnet101_transformer.pth`.

## Сравнение

- `point_rend.ipynb` — исходный baseline, без Transformer.
- `point_rend_transformer.ipynb` — эксперимент с Transformer.

Не загружайте baseline checkpoint в Transformer-модель через `strict=True`: у Transformer-модели есть дополнительные параметры `transformer.*`.

## Важное замечание

Transformer не предобучен: он инициализируется случайно и обучается на Oxford-IIIT Pet. Предобученным на ImageNet является именно ResNet-101. ResNet остаётся обучаемым (fine-tuning), но использует меньший learning rate.
