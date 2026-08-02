"""
================================================================================
Targeted Optical ROI Extractor with Channel-Specific CLAHE Enhancement
================================================================================
Description:
An interactive Graphical User Interface (GUI) tool designed for multi-spectral
optical imaging. It enables researchers to extract fixed-size (e.g., 300x300)
Regions of Interest (ROIs). To maximize visual tissue contrast during selection,
it isolates specific color channels (B for NADH, G for FAD/DeoxyHb, R for OxyHb)
and applies Contrast Limited Adaptive Histogram Equalization (CLAHE) combined
with channel-specific false-color mapping.

Dependencies: opencv-python, numpy, matplotlib, tkinter
================================================================================
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog


# ==============================================================================
# 1. INTERACTIVE ROI SELECTOR CLASS
# ==============================================================================
class MultiROISelector:
    def __init__(self, image: np.ndarray, image_name: str, save_folder: str,
                 display_channel: str, roi_size: tuple = (300, 300), num_rois: int = 2):
        self.image = image  # Original BGR matrix
        self.img_name = image_name
        self.save_folder = save_folder
        self.roi_size = roi_size
        self.num_rois = num_rois
        self.display_channel = display_channel

        self.rois = []
        self.confirmed_patches = []
        self.current_preview_patch = None

        # --- PREPARE IMAGE (Channel Isolation & CLAHE) ---
        b, g, r = cv2.split(self.image)

        # Map display channel to corresponding data array and visual colormap
        if self.display_channel == 'B':
            channel_data = b
            cmap_choice = 'Blues_r'
        elif self.display_channel == 'G':
            channel_data = g
            cmap_choice = 'Greens_r'
        else:
            channel_data = r
            cmap_choice = 'Reds_r'

        # Apply CLAHE to enhance local tissue contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.display_img = clahe.apply(channel_data)

        # Initialize Matplotlib Figure
        self.fig, self.ax = plt.subplots(figsize=(12, 8))
        self.ax.imshow(self.display_img, cmap=cmap_choice)
        self.update_title()

        # Bind Mouse and Keyboard Events
        plt.connect('button_press_event', self.on_click)
        plt.connect('key_press_event', self.key_press)

        # Attempt to maximize window
        try:
            mng = plt.get_current_fig_manager()
            mng.window.state('zoomed')
        except Exception:
            pass

        plt.show()

    def update_title(self):
        channel_map = {'B': "BLUE (NADH)", 'G': "GREEN (FAD/DeoxyHb)", 'R': "RED (OxyHb)"}
        channel_name = channel_map.get(self.display_channel, "RGB")

        title_text = (
            f"Preview: {channel_name} | File: {self.img_name} | ROI: {len(self.rois)}/{self.num_rois}\n"
            f"[CLICK] to place box | [ENTER] to confirm | [BACKSPACE] to undo | [ESC] to skip"
        )
        self.ax.set_title(title_text, fontsize=12, color='red', fontweight='bold')

    def on_click(self, event):
        """Places a preview bounding box centered exactly at the mouse click."""
        if event.inaxes != self.ax or event.button != 1:
            return

        x_click, y_click = int(event.xdata), int(event.ydata)
        half_w, half_h = self.roi_size[0] // 2, self.roi_size[1] // 2

        x1 = x_click - half_w
        y1 = y_click - half_h

        # Prevent bounding box from exceeding image dimensions
        max_x = self.image.shape[1] - self.roi_size[0]
        max_y = self.image.shape[0] - self.roi_size[1]
        x1 = max(0, min(x1, max_x))
        y1 = max(0, min(y1, max_y))

        # Clear existing preview
        if self.current_preview_patch:
            self.current_preview_patch.remove()

        # Draw new preview box
        self.current_preview_patch = patches.Rectangle(
            (x1, y1), self.roi_size[0], self.roi_size[1],
            edgecolor='red', facecolor='none', linewidth=2, linestyle='--'
        )
        self.ax.add_patch(self.current_preview_patch)
        plt.draw()

    def key_press(self, event):
        """Handles confirmation (Enter), undo (Backspace), and skip (Escape) actions."""
        if event.key == 'enter':
            if not self.current_preview_patch:
                print("[WARN] Please click on the image to define a bounding box first.")
                return

            x1 = int(self.current_preview_patch.get_x())
            y1 = int(self.current_preview_patch.get_y())
            x_end = x1 + self.roi_size[0]
            y_end = y1 + self.roi_size[1]

            # Extract ROI from the original RGB image, NOT the CLAHE display image
            roi_data = self.image[y1:y_end, x1:x_end]
            self.rois.append(roi_data)

            # Solidify the preview box
            self.current_preview_patch.remove()
            self.current_preview_patch = None

            permanent_patch = patches.Rectangle(
                (x1, y1), self.roi_size[0], self.roi_size[1],
                edgecolor='blue', facecolor='none', linewidth=2
            )
            self.ax.add_patch(permanent_patch)
            self.confirmed_patches.append(permanent_patch)
            self.ax.text(x1 + 5, y1 + 20, str(len(self.rois)), color='blue', fontweight='bold')

            print(f"[INFO] ROI {len(self.rois)} confirmed.")
            self.update_title()
            plt.draw()

            if len(self.rois) >= self.num_rois:
                self.save_rois()
                plt.close()

        elif event.key == 'backspace':
            # Remove a confirmed ROI
            if len(self.rois) > 0:
                self.rois.pop()
                last_patch = self.confirmed_patches.pop()
                last_patch.remove()
                self.update_title()
                plt.draw()
            # Remove an unconfirmed preview box
            elif self.current_preview_patch:
                self.current_preview_patch.remove()
                self.current_preview_patch = None
                plt.draw()

        elif event.key == 'escape':
            plt.close()

    def save_rois(self):
        """Exports the confirmed ROIs to the target directory."""
        os.makedirs(self.save_folder, exist_ok=True)
        for idx, roi in enumerate(self.rois, start=1):
            save_path = os.path.join(self.save_folder, f"{self.img_name}_ROI{idx}.png")
            cv2.imwrite(save_path, roi)
        print(f"[SUCCESS] ROIs saved for: {self.img_name}")


# ==============================================================================
# 2. GUI WORKFLOW FUNCTIONS
# ==============================================================================
def choose_analyte() -> str:
    """Prompts the user to select the target biomarker channel."""
    root = tk.Tk()
    root.withdraw()

    choice = simpledialog.askstring(
        "Target Analyte Selection",
        "Select the primary biomarker for contrast enhancement:\n\n"
        "1: NADH (Blue Channel Only)\n"
        "2: FAD / DeoxyHb (Green Channel Only)\n"
        "3: OxyHb (Red Channel Only)\n\n"
        "Enter 1, 2, or 3:"
    )

    if choice == '1':
        return 'B'
    elif choice == '2':
        return 'G'
    elif choice == '3':
        return 'R'
    else:
        messagebox.showwarning("Warning", "Invalid selection. Defaulting to Blue Channel (NADH).")
        return 'B'


def process_folder():
    """Main loop controlling directory selection and batch processing."""
    display_channel = choose_analyte()
    if not display_channel:
        return

    root = tk.Tk()
    root.withdraw()

    save_folder = filedialog.askdirectory(title="Select Output Directory for Saved ROIs")
    if not save_folder:
        return

    while True:
        folder_path = filedialog.askdirectory(title="Select Folder containing Raw Images (Cancel to Exit)")
        if not folder_path:
            break

        image_files = [f for f in os.listdir(folder_path) if f.lower().endswith((".bmp", ".png", ".jpg", ".tif"))]

        for filename in image_files:
            img_path = os.path.join(folder_path, filename)
            image = cv2.imread(img_path)
            if image is None:
                continue

            base_name = os.path.splitext(filename)[0]
            # Initialize interactive tool with fixed 300x300 size
            MultiROISelector(image, base_name, save_folder, display_channel, roi_size=(300, 300), num_rois=2)

    root.destroy()


# ==============================================================================
# 3. EXECUTION
# ==============================================================================
if __name__ == "__main__":
    process_folder()