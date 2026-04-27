import torch
from torchvision import transforms
import matplotlib.pyplot as plt
import warnings
import os
from face_alignment import align
from PIL import Image
from backbones import get_model

# Suppress FutureWarning
warnings.filterwarnings("ignore", category=FutureWarning)

# Step 1: Set up the model
model_name = "model"
model = get_model(model_name)
checkpoint_path = f'{model_name}.pt'

# Load the pre-trained model weights
model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
model.eval()

# Step 2: Define the transformation for image processing
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

# Path to the folder containing images
folder_path = 'tempimgsa'  # Adjust to your folder path
image_files = os.listdir(folder_path)

# Filter out non-image files (optional, you can change extensions if needed)
image_files = [f for f in image_files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

# Lists to store feature1, feature2 values and corresponding image labels
feature1_values = []
feature2_values = []
image_labels = []

# Loop through each image in the folder
for i, image_file in enumerate(image_files):
    image_path = os.path.join(folder_path, image_file)

    try:
        # Step 3: Process each image
        print(f"Processing {image_file}...")

        # Attempt to detect and align the face
        aligned = align.get_aligned_face(image_path)

        if aligned is None:
            # If no face is detected, still process the original image
            # print(f"Face de{image_file}. No face found. Proceeding with raw image...")
            aligned = Image.open(image_path)  # Load the raw image if no face is detected

        transformed_input = transform(aligned).unsqueeze(0)

        # Move the model and input to the correct device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        transformed_input = transformed_input.to(device)

        # Get the embedding from the model
        embedding = model(transformed_input)

        print(embedding)

        # Convert the embedding to CPU and get the first two features
        embedding = embedding.cpu().detach().numpy()

        # Only store the first two features of each embedding
        feature1_values.append(embedding[0, 0])
        feature2_values.append(embedding[0, 1])
        image_labels.append(image_file)

        print(f"Embedding for {image_file}: Feature1={embedding[0, 0]}, Feature2={embedding[0, 1]}")

    except Exception as e:
        # print(f"Error processing {image_file}: {str(e)}")
        continue  # Continue to the next image if an error occurs

# Plot all embeddings in a single plot using only Feature1 and Feature2
if feature1_values and feature2_values:
    # Create a scatter plot of all the embeddings (Feature1 vs Feature2)
    plt.figure(figsize=(10, 8))
    plt.scatter(feature1_values, feature2_values, color='blue', label="Face Embeddings")

    # Annotate each point with the corresponding image label
    for i, label in enumerate(image_labels):
        plt.annotate(label, (feature1_values[i], feature2_values[i]), fontsize=9)

    # Add labels and title
    plt.title("2D Visualization of Face Embeddings (Feature1 vs Feature2)")
    plt.xlabel("Embedding Feature 1")
    plt.ylabel("Embedding Feature 2")
    plt.legend()

    # Save the plot as a PNG file
    plt.savefig("all_embeddings_plot.png")
    plt.show()

else:
    print("No embeddings were generated.")
