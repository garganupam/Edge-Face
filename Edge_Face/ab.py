# import os
#
# def count_total_images(folder_path):
#     valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
#     total = 0
#
#     for root, dirs, files in os.walk(folder_path):
#         for file in files:
#             if file.lower().endswith(valid_extensions):
#                 total += 1
#
#     return total
#
#
# path = "/home/teaching/Documents/Edge_Face_P05/bob.paper.tbiom2023_edgeface-master/data/DL_data/test"
# print(f"Total number of images: {count_total_images(path)}")


from torchvision.datasets import ImageFolder
dataset = ImageFolder('/home/teaching/Documents/Edge_Face_P05/bob.paper.tbiom2023_edgeface-master/data/DL_data/test')
print("Num classes:", len(dataset.classes))
print("Num images:", len(dataset.imgs))

