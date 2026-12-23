import config
from torchvision import transforms


def get_train_transforms(
    image_size: int = config.IMAGE_SIZE,
    mean: list[float] = config.NORMALIZE_MEAN,
    std: list[float] = config.NORMALIZE_STD,
):
    return transforms.Compose(
        [
            transforms.Lambda(lambda im: im.convert("RGB")),
            transforms.RandomResizedCrop(
                image_size,
                scale=config.CROP_SCALE,
                ratio=(0.9, 1.1),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=config.ROTATION_DEGREES, fill=127),
            transforms.ColorJitter(
                brightness=config.COLOR_JITTER, contrast=config.COLOR_JITTER
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def get_eval_transforms(
    image_size: int = config.IMAGE_SIZE,
    mean: list[float] = config.NORMALIZE_MEAN,
    std: list[float] = config.NORMALIZE_STD,
):
    return transforms.Compose(
        [
            transforms.Lambda(lambda im: im.convert("RGB")),
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
