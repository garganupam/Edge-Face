# # import re
# # import matplotlib.pyplot as plt
# #
# # # Path to your training log file
# # log_file = '/home/teaching/Documents/Edge_Face_P05/bob.paper.tbiom2023_edgeface-master/edgeface_xs_gamma_06/training.log'  # change this if your file lives elsewhere
# #
# # # Lists to hold parsed steps and losses
# # steps = []
# # losses = []
# #
# # # Regex to match lines like: "Step [123], Loss: 0.0123"
# # pattern = r"Step \[(\d+)\], Loss: ([0-9\.]+)"
# #
# # # Read and parse the log
# # with open(log_file, 'r') as f:
# #     for line in f:
# #         m = re.search(pattern, line)
# #         if m:
# #             steps.append(int(m.group(1)))
# #             losses.append(float(m.group(2)))
# #
# # # Plot
# # plt.figure(figsize=(8, 6))
# # plt.plot(steps, losses, marker='o', linestyle='-')
# # plt.xlabel('Step')
# # plt.ylabel('Loss')
# # plt.title('Training Loss vs. Step')
# # plt.grid(True)
# # plt.tight_layout()
# # plt.show()
#
#
#
# import re
# import numpy as np
# import matplotlib.pyplot as plt
#
# # Path to your training log
# log_file = 'training.log'  # change if needed
#
# # Data structures
# epoch_losses = {}  # epoch -> list of losses
#
# # Regex to match: Epoch [5/200], Step [10], Loss: 0.1234
# pattern = r"Epoch \[(\d+)/\d+\], Step \[\d+\], Loss: ([0-9\.]+)"
#
# with open(log_file, 'r') as f:
#     for line in f:
#         m = re.search(pattern, line)
#         if not m:
#             continue
#         epoch = int(m.group(1))
#         loss  = float(m.group(2))
#         epoch_losses.setdefault(epoch, []).append(loss)
#
# # Compute average loss per epoch
# epochs = sorted(epoch_losses.keys())
# avg_losses = [ np.mean(epoch_losses[e]) for e in epochs ]
#
# # Plot
# plt.figure(figsize=(8, 5))
# plt.plot(epochs, avg_losses, marker='o', linestyle='-')
# plt.xlabel('Epoch')
# plt.ylabel('Average Loss')
# plt.title('Average Training Loss per Epoch')
# plt.grid(True)
# plt.tight_layout()
#
# # Save figure
# out_fname = 'avg_loss_per_epoch.png'
# plt.savefig(out_fname, dpi=150)
# print(f"Saved average-loss plot to {out_fname}")
#
# import re
# import numpy as np
# import matplotlib.pyplot as plt
#
# # — Adjust this if your log lives elsewhere —
# log_file = '/home/teaching/Documents/Edge_Face_P05/bob.paper.tbiom2023_edgeface-master/edgeface_xs_gamma_06/training.log'  # change this if your file lives elsewhere
#
# # Storage for parsed values
# epochs = []
# steps  = []
# losses = []
#
# # Matches lines like: Epoch [5/200], Step [10], Loss: 0.1234
# pattern = r"Epoch \[(\d+)/\d+\], Step \[(\d+)\], Loss: ([0-9\.]+)"
#
# # Read & parse
# with open(log_file, 'r') as f:
#     for line in f:
#         m = re.search(pattern, line)
#         if m:
#             epochs.append(int(m.group(1)))
#             steps.append(int(m.group(2)))
#             losses.append(float(m.group(3)))
#
# # Convert to arrays
# epochs = np.array(epochs)
# steps  = np.array(steps)
# losses = np.array(losses)
#
# # Plot
# plt.figure(figsize=(10, 6))
# scatter = plt.scatter(steps, losses, c=epochs, s=20, alpha=0.8)
# plt.colorbar(scatter, label='Epoch')
# plt.xlabel('Step')
# plt.ylabel('Loss')
# plt.title('Training Loss vs. Step (colored by Epoch)')
# plt.grid(True)
# plt.tight_layout()
#
# # Save
# out_fname = 'loss_vs_step_epoch.png'
# plt.savefig(out_fname, dpi=150)
# print(f"Saved plot to {out_fname}")
#


import re
import numpy as np
import matplotlib.pyplot as plt

# Path to your training log
log_file = '/home/teaching/Documents/Edge_Face_P05/bob.paper.tbiom2023_edgeface-master/edgeface_xs_gamma_06/training.log'  # change this if your file lives elsewhere

# Data structures
epoch_losses = {}  # epoch -> list of losses

# Regex to match: Epoch [5/200], Step [10], Loss: 0.1234
pattern = r"Epoch \[(\d+)/\d+\], Step \[\d+\], Loss: ([0-9\.]+)"

with open(log_file, 'r') as f:
    for line in f:
        m = re.search(pattern, line)
        if not m:
            continue
        epoch = int(m.group(1))
        loss  = float(m.group(2))
        epoch_losses.setdefault(epoch, []).append(loss)

# Compute average loss per epoch
epochs = sorted(epoch_losses.keys())
avg_losses = [ np.mean(epoch_losses[e]) for e in epochs ]

# Plot
plt.figure(figsize=(8, 5))
plt.plot(epochs, avg_losses, linestyle='-')
plt.xlabel('Epoch')
plt.ylabel('Average Loss')
plt.title('Average Training Loss per Epoch')
plt.grid(True)
plt.tight_layout()

# Save figure
out_fname = 'avg_loss_per_epoch.png'
plt.savefig(out_fname, dpi=150)
print(f"Saved average-loss plot to {out_fname}")
