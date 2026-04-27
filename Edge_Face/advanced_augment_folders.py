import os
import random
from PIL import Image, ImageFilter, ImageOps
import numpy as np
import torchvision.transforms as T
from torchvision.transforms import functional as F

# === Augmentation functions ===
def add_gaussian_noise(img, mean=0, std=10):
    np_img = np.array(img).astype(np.float32)
    noise = np.random.normal(mean, std, np_img.shape)
    noisy_img = np.clip(np_img + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy_img)

def add_salt_pepper_noise(img, amount=0.02):
    np_img = np.array(img)
    h, w, c = np_img.shape
    num_salt = int(amount * h * w)
    num_pepper = int(amount * h * w)

    for _ in range(num_salt):
        x, y = random.randint(0, w - 1), random.randint(0, h - 1)
        np_img[y, x] = 255
    for _ in range(num_pepper):
        x, y = random.randint(0, w - 1), random.randint(0, h - 1)
        np_img[y, x] = 0

    return Image.fromarray(np_img)

def motion_blur(img):
    return img.filter(ImageFilter.GaussianBlur(radius=3))

def gamma_correction(img, gamma=1.5):
    inv_gamma = 1.0 / gamma
    table = [((i / 255.0) ** inv_gamma) * 255 for i in range(256)]
    table = np.array(table).astype("uint8")
    return img.point(table)

def custom_augmentations(img):
    ops = [
        lambda x: T.RandomRotation(15)(x),
        lambda x: T.RandomHorizontalFlip(1.0)(x),
        lambda x: T.RandomVerticalFlip(1.0)(x),
        lambda x: T.RandomAffine(degrees=20, translate=(0.1, 0.1), shear=10)(x),
        lambda x: T.RandomResizedCrop(size=(112, 112), scale=(0.7, 1.0))(x),
        lambda x: T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05)(x),
        lambda x: gamma_correction(x, gamma=random.uniform(0.8, 1.5)),
        lambda x: add_gaussian_noise(x),
        lambda x: add_salt_pepper_noise(x),
        lambda x: x.filter(ImageFilter.GaussianBlur(radius=2)),
        lambda x: motion_blur(x),
        lambda x: F.equalize(x),
        lambda x: F.autocontrast(x),
        lambda x: F.invert(x),
        lambda x: T.RandomErasing(p=1.0, scale=(0.02, 0.1), ratio=(0.3, 3.3))(F.to_tensor(x)).permute(1, 2, 0).mul(255).byte().numpy(),
    ]

    aug_op = random.choice(ops)
    try:
        aug_img = aug_op(img)
        if isinstance(aug_img, np.ndarray):
            aug_img = Image.fromarray(aug_img)
        return aug_img
    except Exception as e:
        print(f"Augmentation error: {e}")
        return img

def process_all_folders(input_base, output_base, num_augmented_range=(15, 50)):
    if not os.path.exists(input_base):
        print(f"❌ Input path does not exist: {input_base}")
        return

    os.makedirs(output_base, exist_ok=True)
    folders = sorted([d for d in os.listdir(input_base) if os.path.isdir(os.path.join(input_base, d))])

    for folder_name in folders:
        input_folder = os.path.join(input_base, folder_name)
        output_folder = os.path.join(output_base, folder_name)
        os.makedirs(output_folder, exist_ok=True)

        images = sorted([f for f in os.listdir(input_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        if not images:
            print(f"⚠️ No images in {input_folder}")
            continue

        total_augments = random.randint(*num_augmented_range)
        count = 0
        while count < total_augments:
            img_file = random.choice(images)
            img_path = os.path.join(input_folder, img_file)

            try:
                img = Image.open(img_path).convert("RGB")
                aug_img = custom_augmentations(img)
                aug_img.save(os.path.join(output_folder, f"{count+1}.jpg"))
                count += 1
            except Exception as e:
                print(f"❌ Error processing {img_file}: {e}")

        print(f"✅ Saved {count} augmented images to: {output_folder}")

if __name__ == "__main__":
    input_root = "/home/teaching/Documents/Edge_Face_P05/bob.paper.tbiom2023_edgeface-master/data/train"
    output_root = "/home/teaching/Documents/Edge_Face_P05/bob.paper.tbiom2023_edgeface-master/data/augmented_train"

    print(f"🚀 Starting augmentation from {input_root} to {output_root}")
    process_all_folders(input_root, output_root)
    print("🎉 Augmentation complete.")
