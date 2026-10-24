# -*- coding: utf-8 -*-
"""
===============================================================================
 GOGS GÖRÜNTÜLERİNDEN ETKİLEŞİMLİ ROI SEÇİMİ
===============================================================================

 AMAÇ
   Ham GOGS görüntülerinden sabit boyutlu (300×300 piksel) ROI'ler seçilir
   ve ayrı dosyalar olarak kaydedilir. Her görüntüden 3 ROI alınır. Bu
   ROI'ler Fluoro_Intensity_Calibration.py, ORR_StO2_Matrix_Maker.py ve
   fluoro_metrics_wholemain.py tarafından kullanılır.

 KULLANIM
   1. Analit seçilir (yalnız görüntüleme kanalını belirler):
        1 → mavi kanal (NADH)
        2 → yeşil kanal (FAD / dHb)
        3 → kırmızı kanal (HbO₂)
   2. ROI'lerin kaydedileceği klasör seçilir.
   3. Ham görüntülerin bulunduğu klasör seçilir (birden fazla klasör sırayla
      işlenebilir; klasör seçiminde İptal → çıkış).
   4. Her görüntü için:
        Sol tık   → 300×300 kutu tıklanan noktaya ortalanır (görüntü dışına
                    taşarsa kenara yaslanır)
        Enter     → kutu onaylanır
        Backspace → son onaylanan ROI geri alınır (ya da onaylanmamış kutu silinir)
        Esc       → görüntü kaydedilmeden atlanır
      3 ROI onaylandığında ROI'ler kaydedilir ve sonraki görüntüye geçilir.

 ÖNEMLİ
   - Seçilen kanal ve CLAHE kontrast artırma YALNIZ ekrandaki gösterim
     içindir. Kaydedilen ROI, orijinal görüntünün işlenmemiş 3 kanallı
     (BGR) kesitidir; analiz betikleri kanalı kendileri seçer.
   - 3 ROI tamamlanmadan Esc ile çıkılırsa o görüntü için hiçbir ROI
     kaydedilmez.

 ÇIKTI
   <görüntü_adı>_ROI1.png, <görüntü_adı>_ROI2.png, <görüntü_adı>_ROI3.png
   (görüntü adı, analiz betiklerinin okuyacağı biçimde olmalıdır,
   ör. irp3_t1_nadh → irp3_t1_nadh_ROI1.png)

 GEREKSİNİMLER
   opencv-python, matplotlib, tkinter
===============================================================================
"""

import os
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog

class MultiROISelector:
    """Tek bir görüntü için ROI seçim penceresi. num_rois kadar ROI
    onaylanınca ROI'leri kaydedip pencereyi kapatır."""

    def __init__(self, image, image_name, save_folder, display_channel, roi_size=(300, 300), num_rois=3):
        self.image = image  # orijinal BGR görüntü (ROI buradan kesilir)
        self.img_name = image_name
        self.save_folder = save_folder
        self.roi_size = roi_size
        self.num_rois = num_rois
        self.display_channel = display_channel

        self.rois = []                     # onaylanan ROI görüntüleri
        self.confirmed_patches = []        # onaylanan kutuların çizimleri
        self.current_preview_patch = None  # henüz onaylanmamış kutu

        # --- GÖSTERİM GÖRÜNTÜSÜNÜN HAZIRLANMASI (yalnız ekran için) ---
        b, g, r = cv2.split(self.image)

        # Seçilen kanal ve ona uygun renk haritası
        if self.display_channel == 'B':
            channel_data = b
            cmap_choice = 'Blues_r'
        elif self.display_channel == 'G':
            channel_data = g
            cmap_choice = 'Greens_r'
        else:
            channel_data = r
            cmap_choice = 'Reds_r'

        # CLAHE (kontrast sınırlı uyarlanabilir histogram eşitleme):
        # doku ayrıntısını ekranda belirginleştirir; kaydedilen ROI'yi etkilemez.
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.display_img = clahe.apply(channel_data)

        fig, self.ax = plt.subplots(figsize=(12, 8))

        self.ax.imshow(self.display_img, cmap=cmap_choice)

        self.update_title()

        # Fare ve klavye olayları
        plt.connect('button_press_event', self.on_click)
        plt.connect('key_press_event', self.key_press)

        # Pencereyi tam ekran açmayı dener (desteklenmiyorsa geçer)
        try:
            mng = plt.get_current_fig_manager()
            mng.window.state('zoomed')
        except:
            pass

        plt.show()

    def update_title(self):
        """Başlıkta kanal, dosya adı ve onaylanan ROI sayısını gösterir."""
        channel_map = {'B': "MAVİ KANAL (NADH)", 'G': "YEŞİL KANAL (FAD/Hb)", 'R': "KIRMIZI KANAL (Oksi)"}
        channel_name = channel_map.get(self.display_channel, "RGB")

        self.ax.set_title(
            f"Önizleme: {channel_name} | Dosya: {self.img_name} | ROI: {len(self.rois)}/{self.num_rois}\n"
            f"Merkezlemek için TIKLA | Onaylamak için 'Enter' | Geri Al: 'Backspace' | Atla: 'Esc'",
            fontsize=12, color='red', fontweight='bold'
        )

    def on_click(self, event):
        """Sol tıkta, kutuyu tıklanan noktaya ortalanmış önizleme olarak çizer."""
        # Yalnız görüntü alanı içindeki sol tık
        if event.inaxes != self.ax or event.button != 1:
            return

        x_click, y_click = int(event.xdata), int(event.ydata)

        # Kutunun sol üst köşesi: tıklanan nokta merkez olacak şekilde
        half_w, half_h = self.roi_size[0] // 2, self.roi_size[1] // 2
        x1 = x_click - half_w
        y1 = y_click - half_h

        # Kutu görüntü dışına taşıyorsa kenara yaslanır
        max_x = self.image.shape[1] - self.roi_size[0]
        max_y = self.image.shape[0] - self.roi_size[1]
        x1 = max(0, min(x1, max_x))
        y1 = max(0, min(y1, max_y))

        # Önceki önizleme kutusu silinir, yenisi (kırmızı kesikli) çizilir
        if self.current_preview_patch:
            self.current_preview_patch.remove()

        self.current_preview_patch = patches.Rectangle(
            (x1, y1), self.roi_size[0], self.roi_size[1],
            edgecolor='red', facecolor='none', linewidth=2, linestyle='--'
        )
        self.ax.add_patch(self.current_preview_patch)
        plt.draw()

    def key_press(self, event):
        """Enter: onayla | Backspace: geri al | Esc: görüntüyü atla."""
        if event.key == 'enter':
            if not self.current_preview_patch:
                print("Lütfen önce resim üzerinde bir yere tıklayın.")
                return

            x1 = int(self.current_preview_patch.get_x())
            y1 = int(self.current_preview_patch.get_y())
            x_end = x1 + self.roi_size[0]
            y_end = y1 + self.roi_size[1]

            # ROI orijinal BGR görüntüden kesilir (CLAHE uygulanmış gösterimden değil)
            roi_data = self.image[y1:y_end, x1:x_end]
            self.rois.append(roi_data)

            self.current_preview_patch.remove()
            self.current_preview_patch = None

            # Onaylanan kutu mavi ve numaralı olarak kalıcı çizilir
            permanent_patch = patches.Rectangle(
                (x1, y1), self.roi_size[0], self.roi_size[1],
                edgecolor='blue', facecolor='none', linewidth=2
            )
            self.ax.add_patch(permanent_patch)
            self.confirmed_patches.append(permanent_patch)
            self.ax.text(x1 + 5, y1 + 20, str(len(self.rois)), color='blue', fontweight='bold')

            print(f"ROI {len(self.rois)} eklendi.")
            self.update_title()
            plt.draw()

            # İstenen sayıda ROI tamamlanınca kaydet ve pencereyi kapat
            if len(self.rois) >= self.num_rois:
                self.save_rois()
                plt.close()

        elif event.key == 'backspace':
            # Önce son onaylanan ROI geri alınır
            if len(self.rois) > 0:
                self.rois.pop()
                last_patch = self.confirmed_patches.pop()
                last_patch.remove()
                self.update_title()
                plt.draw()
            # Onaylanan ROI yoksa onaylanmamış önizleme kutusu silinir
            elif self.current_preview_patch:
                self.current_preview_patch.remove()
                self.current_preview_patch = None
                plt.draw()

        elif event.key == 'escape':
            # Görüntü atlanır; bu görüntüden ROI kaydedilmez
            plt.close()

    def save_rois(self):
        """Onaylanan ROI'leri <görüntü_adı>_ROI<n>.png olarak kaydeder."""
        os.makedirs(self.save_folder, exist_ok=True)
        for idx, roi in enumerate(self.rois, start=1):
            save_path = os.path.join(self.save_folder, f"{self.img_name}_ROI{idx}.png")
            cv2.imwrite(save_path, roi)
        print(f"✅ ROI kaydedildi: {self.img_name}")

def choose_analyte():
    """Gösterim kanalını sorar: 1 → 'B', 2 → 'G', 3 → 'R'.
    Geçersiz girişte mavi kanal kullanılır."""
    root = tk.Tk()
    root.withdraw()

    choice = simpledialog.askstring(
        "Analit Seçimi",
        "Hangi parametre için ROI alıyorsunuz?\n\n"
        "1: NADH (Sadece Mavi Kanal)\n"
        "2: FAD / DeoxyHb (Sadece Yeşil Kanal)\n"
        "3: OxyHb (Sadece Kırmızı Kanal)\n\n"
        "Seçiminiz (1, 2 veya 3):"
    )

    if choice == '1':
        return 'B'
    elif choice == '2':
        return 'G'
    elif choice == '3':
        return 'R'
    else:
        messagebox.showwarning("Uyarı", "Geçersiz seçim. Varsayılan (Mavi) uygulanacak.")
        return 'B'

def process_folder():
    """Kanal ve klasör seçimini yapar; seçilen klasördeki her .bmp/.png/.jpg
    görüntü için ROI seçim penceresini açar. Klasör seçiminde İptal'e
    basılana kadar yeni klasörler işlenebilir."""
    display_channel = choose_analyte()
    if not display_channel:
        return

    root = tk.Tk()
    root.withdraw()
    save_folder = filedialog.askdirectory(title="Çıktıların Kaydedileceği Klasörü Seçin")
    if not save_folder:
        return

    while True:
        folder_path = filedialog.askdirectory(title="İşlenecek Resimlerin Olduğu Klasör (İptal=Çıkış)")
        if not folder_path:
            break

        image_files = [f for f in os.listdir(folder_path) if f.lower().endswith((".bmp", ".png", ".jpg"))]

        for filename in image_files:
            img_path = os.path.join(folder_path, filename)
            image = cv2.imread(img_path)
            if image is None:
                continue

            base_name = os.path.splitext(filename)[0]
            # Her görüntüden 300×300 piksellik 3 ROI
            MultiROISelector(image, base_name, save_folder, display_channel, roi_size=(300, 300), num_rois=3)

    root.destroy()


if __name__ == "__main__":
    process_folder()
