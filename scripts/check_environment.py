import sys
import platform
from importlib.metadata import version, PackageNotFoundError

import torch


def check_packages():
    packages = [
        "numpy",
        "pandas",
        "datasets",
        "transformers",
        "sentence-transformers",
        "accelerate",
        "scikit-learn",
        "evaluate",
        "rank-bm25",
        "qdrant-client",
        "matplotlib",
        "seaborn",
        "pytest"
    ]

    print("\n[PACKAGE INFORMATION]")

    for package in packages:
        try:
            print(f"{package}: {version(package)}")
        except PackageNotFoundError:
            print(f"{package}: NOT INSTALLED")


def check_gpu():
    print("\n[GPU INFORMATION]")

    print("PyTorch:", torch.__version__)
    print("CUDA version:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():

        device = torch.cuda.get_device_properties(0)

        print("GPU:", device.name)

        print(
            "VRAM:",
            round(device.total_memory / 1024**3, 2),
            "GB"
        )

        print("GPU count:", torch.cuda.device_count())

        a = torch.rand(1000, 1000, device="cuda")
        b = torch.rand(1000, 1000, device="cuda")

        c = a @ b

        torch.cuda.synchronize()

        print("GPU computation:", c.device)
        print("GPU test: PASSED")

    else:
        print("GPU test: CUDA NOT AVAILABLE")


def main():
    print("=" * 60)
    print("VIETNAMESE FACT VERIFICATION")
    print("ENVIRONMENT CHECK")
    print("=" * 60)

    print("\n[SYSTEM INFORMATION]")

    print("OS:", platform.platform())
    print("Python:", platform.python_version())
    print("Python path:", sys.executable)

    check_packages()
    check_gpu()

    print("\n" + "=" * 60)
    print("ENVIRONMENT CHECK COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()