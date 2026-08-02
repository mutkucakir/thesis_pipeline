"""
================================================================================
Interactive Fixed-Size (50x50) ROI Extractor Tool
================================================================================
Description:
A Graphical User Interface (GUI) tool built with Tkinter and Matplotlib.
It allows researchers to interactively click and define a fixed-size
(e.g., 50x50 pixels) Region of Interest (ROI) from thermal or optical
images. It features dynamic boundary checking and immediate visual feedback.

Author: [Senin Adın/Soyadın veya Anonim Bırakabilirsin]
Date: June 2026
Dependencies: tkinter, opencv-python, numpy, matplotlib
================================================================================
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Rectangle
import tkinter as tk
from tkinter import filedialog, messagebox


# ==============================================================================
# 1. MAIN APPLICATION CLASS (GUI MANAGER)
# ==============================================================================
class FixedROIExtractorApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Interactive Fixed-Size ROI Extractor")

        self.file_paths = []
        self.current_image_index = 0
        self.roi_size = 50  # Define the fixed ROI size (e.g., 50x50)

        self.save_dir = f"../output_rois_{self.roi_size}x{self.roi_size}"
        os.makedirs(self.save_dir, exist_ok=True)

        # UI Elements
        tk.Label(root, text=f"Fixed-Size ROI Extractor ({self.roi_size}x{self.roi_size})",
                 font=("Helvetica", 12, "bold")).pack(pady=5)
        tk.Button(root, text="Select Images", width=20, command=self.load_images).pack(pady=5)
        tk.Button(root, text="Start ROI Selection", width=20, command=self.process_images).pack(pady=5)

    def load_images(self):
        """Opens a file dialog to select input images."""
        self.file_paths = filedialog.askopenfilenames(
            title="Select Images for ROI Extraction",
            filetypes=[("Image files", "*.bmp;*.jpg;*.png;*.tif")]
        )
        if self.file_paths:
            messagebox.showinfo("Images Loaded", f"{len(self.file_paths)} images selected successfully.")
            self.current_image_index = 0

    def process_images(self):
        """Initiates the interactive selection process."""
        if not self.file_paths:
            messagebox.showwarning("No Selection", "Please select at least one image to proceed.")
            return
        self.start_selection_process()

    def start_selection_process(self):
        """Loads the current image and opens the interactive plotting window."""
        if self.current_image_index < len(self.file_paths):
            img_path = self.file_paths[self.current_image_index]
            img = cv2.imread(img_path)

            if img is None:
                messagebox.showerror("Loading Error", f"Could not load image:\n{img_path}")
                self.current_image_index += 1
                self.start_selection_process()
                return

            filename = os.path.basename(img_path)
            parent_folder = os.path.basename(os.path.dirname(img_path))
            sanitized_folder_name = parent_folder.replace(" ", "_").replace("-", "_")

            roi_window = tk.Toplevel(self.root)
            roi_window.title(f"Processing: {filename} | Click Center -> Press ENTER")

            InteractiveSelector(
                root=roi_window,
                image=img,
                filename=filename,
                save_dir=self.save_dir,
                on_complete_callback=self.on_roi_complete,
                folder_suffix=sanitized_folder_name,
                roi_size=self.roi_size
            )
        else:
            messagebox.showinfo("Process Complete", f"All images processed.\nROIs saved to:\n'{self.save_dir}'")
            self.root.quit()

    def on_roi_complete(self):
        """Callback to advance to the next image after a successful save."""
        self.current_image_index += 1
        self.start_selection_process()


# ==============================================================================
# 2. INTERACTIVE PLOTTER CLASS
# ==============================================================================
class InteractiveSelector:
    def __init__(self, root: tk.Toplevel, image: np.ndarray, filename: str, save_dir: str,
                 on_complete_callback: callable, folder_suffix: str, roi_size: int):

        self.root = root
        self.image = image
        self.h, self.w = image.shape[:2]
        self.filename = filename
        self.save_dir = save_dir
        self.on_complete_callback = on_complete_callback
        self.folder_suffix = folder_suffix
        self.roi_size = roi_size

        self.rect_patch = None
        self.last_roi_coords = None

        # Setup Matplotlib Figure
        self.fig, self.ax = plt.subplots(figsize=(8, 6))
        self.ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        self.ax.set_title(f"1) Click image to place {self.roi_size}x{self.roi_size} ROI\n2) Press ENTER to save",
                          fontsize=11)
        self.ax.axis('off')

        # Embed into Tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Event Listeners
        self.click_cid = self.fig.canvas.mpl_connect('button_press_event', self.onclick)
        self.key_cid = self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def onclick(self, event):
        """Calculates boundary-safe coordinates upon mouse click and draws the bounding box."""
        if event.inaxes != self.ax:
            return

        center_x, center_y = int(event.xdata), int(event.ydata)
        half_size = self.roi_size // 2

        y_min, y_max = center_y - half_size, center_y + half_size
        x_min, x_max = center_x - half_size, center_x + half_size

        # Boundary clipping
        y_min_clip, y_max_clip = max(0, y_min), min(self.h, y_max)
        x_min_clip, x_max_clip = max(0, x_min), min(self.w, x_max)

        # Boundary Validation
        if y_max_clip <= y_min_clip or x_max_clip <= x_min_clip:
            messagebox.showwarning("Out of Bounds",
                                   "Selected region is out of image bounds. Please click closer to the center.")
            if self.rect_patch:
                self.rect_patch.remove()
                self.rect_patch = None
                self.last_roi_coords = None
                self.canvas.draw_idle()
            return

        self.last_roi_coords = (y_min_clip, y_max_clip, x_min_clip, x_max_clip)

        # Redraw Bounding Box
        if self.rect_patch:
            self.rect_patch.remove()

        rect_w = x_max_clip - x_min_clip
        rect_h = y_max_clip - y_min_clip

        self.rect_patch = Rectangle((x_min_clip, y_min_clip), rect_w, rect_h,
                                    linewidth=1.5, edgecolor='red', facecolor='none')
        self.ax.add_patch(self.rect_patch)
        self.canvas.draw_idle()

    def on_key(self, event):
        """Listens for the 'Enter' key to finalize and save the ROI."""
        if event.key == 'enter':
            if self.last_roi_coords:
                print(f"[INFO] Saving selected ROI for {self.filename}...")
                self.save_and_close()
            else:
                messagebox.showwarning("No Selection",
                                       "Please click on the image to define the ROI before pressing Enter.")

    def save_and_close(self):
        """Crops the image matrix using stored coordinates and exports it."""
        if not self.last_roi_coords:
            self.cleanup()
            return

        y_min, y_max, x_min, x_max = self.last_roi_coords
        final_roi = self.image[y_min:y_max, x_min:x_max]
        extracted_h, extracted_w = final_roi.shape[:2]

        base_name, ext = os.path.splitext(self.filename)
        new_filename = f"{base_name}_{self.folder_suffix}_ROI_{self.roi_size}x{self.roi_size}{ext}"
        save_path = os.path.join(self.save_dir, new_filename)

        try:
            cv2.imwrite(save_path, final_roi)
            print(f"[SUCCESS] Exported {extracted_w}x{extracted_h} ROI -> {save_path}")
        except Exception as e:
            messagebox.showerror("Export Error", f"Failed to save ROI:\n{e}")

        self.cleanup()

    def cleanup(self):
        """Disconnects matplotlib events and destroys the Tkinter window."""
        if hasattr(self, 'click_cid') and self.click_cid is not None:
            self.fig.canvas.mpl_disconnect(self.click_cid)
            self.click_cid = None
        if hasattr(self, 'key_cid') and self.key_cid is not None:
            self.fig.canvas.mpl_disconnect(self.key_cid)
            self.key_cid = None

        if self.rect_patch:
            self.rect_patch.remove()
            self.rect_patch = None

        plt.close(self.fig)
        self.root.destroy()
        self.on_complete_callback()

    def on_close(self):
        self.cleanup()


# ==============================================================================
# 3. EXECUTION
# ==============================================================================
if __name__ == "__main__":
    root = tk.Tk()
    app = FixedROIExtractorApp(root)
    root.mainloop()