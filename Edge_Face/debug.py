import mxnet as mx
import numpy as np
import torch
import os
from torchvision import transforms
from PIL import Image
import argparse


def extract_test_data(rec_file, idx_file, output_dir, num_samples=10):
    """
    Extract images and labels from a test.rec file, save images as PNG, and print label/image dimensions.

    Args:
        rec_file (str): Path to test.rec file.
        idx_file (str): Path to test.idx file.
        output_dir (str): Directory to save extracted images.
        num_samples (int): Number of samples to extract.
    """
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Define the same transform as in MXFaceDataset (test mode)
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((112, 112)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    # Open RecordIO file
    print(f"Opening RecordIO files: {rec_file}, {idx_file}")
    try:
        imgrec = mx.recordio.MXIndexedRecordIO(idx_file, rec_file, 'r')
    except Exception as e:
        print(f"Error opening RecordIO files: {e}")
        return

    # Read header to get index information
    try:
        s = imgrec.read_idx(0)
        header, _ = mx.recordio.unpack(s)
        if header.flag > 0:
            imgidx = np.array(range(1, int(header.label[0])))
        else:
            imgidx = np.array(list(imgrec.keys))
    except Exception as e:
        print(f"Error reading header: {e}")
        imgrec.close()
        return

    print(f"Total number of samples in test.rec: {len(imgidx)}")

    # Limit number of samples to extract
    num_samples = min(num_samples, len(imgidx))
    if num_samples == 0:
        print("No samples found in test.rec.")
        imgrec.close()
        return

    print(f"Extracting {num_samples} samples...")

    # Extract and process samples
    for i in range(num_samples):
        idx = imgidx[i]
        try:
            s = imgrec.read_idx(idx)
            header, img = mx.recordio.unpack(s)
            label = header.label

            # Handle label format (same as MXFaceDataset)
            print(f"Sample {i} (index {idx}): Raw header.label={label}")
            if not isinstance(label, (int, float)):
                print(f"Sample {i}: Label is not a single number, selecting first element: {label}")
                label = label[0]
            if not isinstance(label, (int, float)):
                print(f"Sample {i}: Invalid label after processing: {label}")
                continue

            # Convert label to PyTorch tensor
            label_tensor = torch.tensor(label, dtype=torch.long)
            print(f"Sample {i}: Label={label}, Label tensor shape={label_tensor.shape}, Label tensor={label_tensor}")

            # Decode image
            sample = mx.image.imdecode(img).asnumpy()
            print(f"Sample {i}: Raw image shape={sample.shape}")

            # Apply transform
            if transform is not None:
                sample_transformed = transform(sample)
                print(f"Sample {i}: Transformed image shape={sample_transformed.shape}")

            # Save image as PNG
            sample_pil = transforms.ToPILImage()(sample_transformed * 0.5 + 0.5)  # Denormalize
            output_path = os.path.join(output_dir, f"sample_{i}_label_{label}.png")
            sample_pil.save(output_path)
            print(f"Sample {i}: Saved image to {output_path}")

        except Exception as e:
            print(f"Error processing sample {i} (index {idx}): {e}")
            continue

    imgrec.close()
    print("Extraction complete.")


def main():
    parser = argparse.ArgumentParser(description="Extract images and labels from test.rec for debugging.")
    parser.add_argument("--rec_file", type=str, default="data/custom_test/test.rec",
                        help="Path to test.rec file")
    parser.add_argument("--idx_file", type=str, default="data/custom_test/test.idx",
                        help="Path to test.idx file")
    parser.add_argument("--output_dir", type=str, default="extracted_test_samples",
                        help="Directory to save extracted images")
    parser.add_argument("--num_samples", type=int, default=10,
                        help="Number of samples to extract")

    args = parser.parse_args()

    extract_test_data(args.rec_file, args.idx_file, args.output_dir, args.num_samples)


if __name__ == "__main__":
    main()