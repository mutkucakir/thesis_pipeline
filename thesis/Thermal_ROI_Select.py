# -*- coding: utf-8 -*-
"""
===============================================================================
 TERMAL GÖRÜNTÜLERDEN 30×30 PİKSEL ROI SEÇİMİ
===============================================================================

 AMAÇ
   Termal kameranın renkli (sözde renk) görüntülerinden karaciğer yüzeyinde
   sabit boyutlu 30×30 piksellik bir ROI seçilir ve kaydedilir. Kaydedilen
   ROI'ler Thermal_RGB_to_Temperature.py ile sıcaklık matrisine çevrilir.

 KULLANIM
   1. "Select Images" ile termal görüntüler seçilir (birden fazla seçilebilir).
   2. "Run ROI Selection" ile görüntüler sırayla açılır.
   3. Her görüntüde:
        Tıklama → 30×30 kutu tıklanan noktaya ortalanır (kırmızı çerçeve);
                  yeniden tıklanırsa kutu yer değiştirir
        Enter   → ROI kaydedilir ve sonraki görüntüye geçilir
        Pencereyi kapatmak → görüntü kaydedilmeden atlanır
   Her görüntüden tek ROI alınır.

 ÖNEMLİ
   - ROI görüntü kenarına taşarsa kenara yaslanmaz, kırpılır; bu durumda
     kaydedilen ROI 30×30'tan küçük olur. Kutu kenardan en az 20 piksel
     içeride seçilmelidir.
   - ROI, orijinal renkli görüntüden işlem uygulanmadan kesilir.

 ÇIKTI
   Betiğin çalıştığı klasörün bir üstündeki 'output_rois_30×30' klasörüne:
     <görüntü_adı>_<üst_klasör_adı>_roi_30×30.<uzantı>
   Üst klasör adındaki boşluk ve tireler '_' ile değiştirilir.

 GEREKSİNİMLER
   opencv-python, numpy, matplotlib, tkinter
===============================================================================
"""

import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Rectangle
import os


class LiverGrabCutApp:
    """Ana pencere: görüntü seçimi ve görüntülerin sırayla ROI seçimine
    gönderilmesi."""

    def __init__(self, root):
        self.root = root
        self.root.title("Liver ROI Extractor (30×30 Fixed)")

        # Ana pencere tam ekran açılır
        self.root.state("zoomed")

        self.file_paths = []
        tk.Button(root, text="Select Images", command=self.load_images).pack(pady=10)
        tk.Button(root, text="Run ROI Selection", command=self.process_images).pack(pady=10)
        self.save_dir = "../output_rois_30×30"  # çıktı klasörü (betiğe göre göreli)
        os.makedirs(self.save_dir, exist_ok=True)
        self.current_image_index = 0

    def load_images(self):
        """İşlenecek termal görüntüleri seçtirir."""
        self.file_paths = filedialog.askopenfilenames(
            title="Select thermal images",
            filetypes=[("Image files", "*.bmp;*.jpg;*.png;*.tif")]
        )
        if self.file_paths:
            messagebox.showinfo("Images Loaded", f"{len(self.file_paths)} images selected.")
            self.current_image_index = 0

    def process_images(self):
        """Görüntü seçilmişse ROI seçimini başlatır."""
        if not self.file_paths:
            messagebox.showwarning("No Images", "Please select images first!")
            return
        self.start_selection_process()

    def start_selection_process(self):
        """Sıradaki görüntüyü yeni bir pencerede açar; görüntüler bitince
        programı kapatır. Okunamayan görüntü atlanır."""
        if self.current_image_index < len(self.file_paths):
            img_path = self.file_paths[self.current_image_index]
            img = cv2.imread(img_path)
            if img is None:
                messagebox.showerror("Error", f"Could not load {img_path}")
                self.current_image_index += 1
                self.start_selection_process()
                return

            filename = os.path.basename(img_path)
            # Görüntünün bulunduğu klasörün adı çıktı dosya adına eklenir
            parent_folder = os.path.basename(os.path.dirname(img_path))
            sanitized_folder_name = parent_folder.replace(" ", "_").replace("-", "_")

            roi_window = tk.Toplevel(self.root)
            # ROI penceresi de tam ekran açılır
            roi_window.state("zoomed")
            roi_window.title(f"Click center, press ENTER to save 30×30 ROI: {filename}")

            FixedROISelector(roi_window, img, filename, self.save_dir, self.on_roi_complete, sanitized_folder_name)
        else:
            messagebox.showinfo("Done", f"Processed all images. 30×30 ROIs saved in '{self.save_dir}'.")
            self.root.quit()

    def on_roi_complete(self):
        """Bir görüntü bitince sıradakine geçer."""
        self.current_image_index += 1
        self.start_selection_process()


class FixedROISelector:
    """Tek görüntü için 30×30 ROI seçim penceresi."""

    def __init__(self, root, image, filename, save_dir, on_complete_callback, folder_suffix):
        self.root = root
        self.image = image
        self.h, self.w = image.shape[:2]
        self.filename = filename
        self.save_dir = save_dir
        self.on_complete_callback = on_complete_callback
        self.folder_suffix = folder_suffix
        self.roi_size = 30          # ROI kenar uzunluğu (piksel)
        self.rect_patch = None
        self.last_roi_coords = None

        # Görüntü RGB'ye çevrilerek gösterilir (OpenCV BGR okur)
        self.fig, self.ax = plt.subplots(figsize=(8, 6))
        self.ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        self.ax.set_title(
            f"Click CENTER for {self.roi_size}x{self.roi_size} ROI. Press ENTER to Save.\nImage: {self.filename}")

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.click_cid = self.fig.canvas.mpl_connect('button_press_event', self.onclick)
        self.key_cid = self.fig.canvas.mpl_connect('key_press_event', self.on_key)

        # Pencere kapatılırsa görüntü kaydedilmeden atlanır
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def onclick(self, event):
        """Tıklanan noktayı merkez alan kutuyu çizer. Görüntü sınırında
        kutu kırpılır (ROI küçülür)."""
        if event.inaxes != self.ax: return
        center_x, center_y = int(event.xdata), int(event.ydata)
        half_size = self.roi_size // 2
        y_min, y_max = max(0, center_y - half_size), min(self.h, center_y + half_size)
        x_min, x_max = max(0, center_x - half_size), min(self.w, center_x + half_size)

        self.last_roi_coords = (y_min, y_max, x_min, x_max)
        if self.rect_patch: self.rect_patch.remove()
        self.rect_patch = Rectangle((x_min, y_min), x_max - x_min, y_max - y_min, linewidth=1, edgecolor='r',
                                    facecolor='none')
        self.ax.add_patch(self.rect_patch)
        self.canvas.draw_idle()

    def on_key(self, event):
        """Enter: seçili ROI'yi kaydeder."""
        if event.key == 'enter':
            if self.last_roi_coords:
                self.save_and_close()
            else:
                messagebox.showwarning("No Selection", "Please click first.")

    def save_and_close(self):
        """ROI'yi orijinal görüntüden keser, kaydeder ve pencereyi kapatır."""
        y_min, y_max, x_min, x_max = self.last_roi_coords
        final_roi = self.image[y_min:y_max, x_min:x_max]
        base_name, ext = os.path.splitext(self.filename)
        save_path = os.path.join(self.save_dir,
                                 f"{base_name}_{self.folder_suffix}_roi_{self.roi_size}x{self.roi_size}{ext}")
        cv2.imwrite(save_path, final_roi)
        self.cleanup()

    def cleanup(self):
        """Olay bağlantılarını kaldırır, pencereyi kapatır ve sıradaki
        görüntüye geçer."""
        if hasattr(self, 'click_cid'): self.fig.canvas.mpl_disconnect(self.click_cid)
        if hasattr(self, 'key_cid'): self.fig.canvas.mpl_disconnect(self.key_cid)
        plt.close(self.fig)
        self.root.destroy()
        self.on_complete_callback()

    def on_close(self):
        self.cleanup()


if __name__ == "__main__":
    root = tk.Tk()
    app = LiverGrabCutApp(root)
    root.mainloop()
