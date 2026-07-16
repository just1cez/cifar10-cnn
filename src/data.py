from torch.utils.data import DataLoader
from torchvision import datasets, transforms

USE_FAKE_DATA = False


class MirroredCIFAR10(datasets.CIFAR10):
    url = (
        "https://scidata.sjtu.edu.cn/records/p4t8m-rbe26/files/"
        "cifar-10-python.tar.gz?download=1"
    )


def main():
    transform = transforms.ToTensor()

    if USE_FAKE_DATA:
        dataset = datasets.FakeData(
            size=50_000,
            image_size=(3, 32, 32),
            num_classes=10,
            transform=transform,
        )
        dataset_name = "FakeData"
    else:
        dataset = MirroredCIFAR10(
            root="data",
            train=True,
            download=True,
            transform=transform,
        )
        dataset_name = "CIFAR-10"

    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=True,
        num_workers=0,
    )

    images, labels = next(iter(loader))

    print(f"Dataset: {dataset_name}")
    print(f"Dataset size: {len(dataset)}")
    print(f"Images shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Pixel range: {images.min():.3f} - {images.max():.3f}")


if __name__ == "__main__":
    main()
