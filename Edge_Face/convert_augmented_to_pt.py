import os
import torch
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

# Resize + Convert to Tensor
transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor()
])

def convert_folder_to_pt(input_dir, output_dir):
    if not os.path.exists(input_dir):
        print(f"❌ Input folder does not exist: {input_dir}")
        return

    os.makedirs(output_dir, exist_ok=True)

    folders = sorted([f for f in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, f))])
    if not folders:
        print("❌ No subfolders found in the input directory.")
        return

    for folder in tqdm(folders, desc="Converting each label folder"):
        folder_path = os.path.join(input_dir, folder)
        image_files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

        if not image_files:
            print(f"⚠️ No images found in: {folder_path}")
            continue

        tensors = []
        for img_file in image_files:
            img_path = os.path.join(folder_path, img_file)
            try:
                img = Image.open(img_path).convert("RGB")
                tensor = transform(img)
                tensors.append(tensor)
            except Exception as e:
                print(f"❌ Error reading {img_path}: {e}")
        
        if tensors:
            batch_tensor = torch.stack(tensors)
            data = {
                "images": batch_tensor,
                "label": int(folder)
            }
            output_path = os.path.join(output_dir, f"{folder}.pt")
            torch.save(data, output_path)
            print(f"✅ Saved: {output_path}")
        else:
            print(f"⚠️ No valid images in: {folder_path}")

    print(f"🎉 Conversion complete. Output in: {output_dir}")

    if __name__ == "__main__":
    input_dir = "/home/teaching/Documents/Edge_Face_P05/bob.paper.tbiom2023_edgeface-master/data/augmented_train"
    output_dir = "/home/teaching/Documents/Edge_Face_P05/bob.paper.tbiom2023_edgeface-master/data/Augmented_train_files"
    convert_folder_to_pt(input_dir, output_dir)

