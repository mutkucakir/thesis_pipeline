import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from skimage import io, filters
from skimage.transform import resize
import os

base_image_folder = r"C:\Users\user\Desktop\volunteerx\roi"

time_points = [
    {
        'title': 'T$_0$ (Baseline)', 'orr': 0.89, 'stO2': 23.43,
        'images': {
            'NADH': {'file': 'volunteerx_t0_nadh-crop3.bmp', 'int_val': 10.89, 'conc_val': 5.01},
            'FAD': {'file': 'volunteerxt0_fad-crop2.bmp', 'int_val': 60.33, 'conc_val': 44.04},
            'HbO2': {'file': 'volunteerx_t0_oksi-crop2.bmp', 'int_val': 180.62, 'conc_val': 3.33},
            'dHb': {'file': 'volunteerx_t0_deoksi-crop2.bmp', 'int_val': 169.27, 'conc_val': 10.90}
        }
    },
    {
        'title': 'T$_1$ (30 s of ischemia)', 'orr': 0.57, 'stO2': 21.95,
        'images': {
            'NADH': {'file': 'volunteerx_t1_nadh-crop2.bmp', 'int_val': 19.13, 'conc_val': 11.71},
            'FAD': {'file': 'volunteerx_t1_fad-crop.bmp', 'int_val': 28.18, 'conc_val': 15.91},
            'HbO2': {'file': 'volunteerx_t1_oksi-crop2.bmp', 'int_val': 179.89, 'conc_val': 3.24},
            'dHb': {'file': 'volunteerx_t1_deoksi-crop2.bmp', 'int_val': 169.31, 'conc_val': 11.54}
        }
    },
    {
        'title': 'T$_2$ (60 s of reperfusion)', 'orr': 0.45, 'stO2': 27.68,
        'images': {
            'NADH': {'file': 'volunteerx_t2_nadh-crop2.bmp', 'int_val': 27.37, 'conc_val': 17.99},
            'FAD': {'file': 'volunteerx_t2_fad-crop2.bmp', 'int_val': 27.16, 'conc_val': 15.02},
            'HbO2': {'file': 'volunteerx_t2_oksi-crop2.bmp', 'int_val': 156.21, 'conc_val': 7.63},
            'dHb': {'file': 'volunteerx_t2_deoksi-crop2.bmp', 'int_val': 144.55, 'conc_val': 19.93}
        }
    }
]

# Satır anahtarları ve görünür etiketler
row_keys = ['NADH', 'FAD', 'HbO2', 'dHb']
row_display_labels = {
    'NADH': 'NADH',
    'FAD': 'FAD',
    'HbO2': 'HbO$_2$',
    'dHb': 'dHb'
}

# Absorbans A = log10(255/I) yazılacak satırlar
absorbance_rows = {'HbO2', 'dHb'}

gaussian_blur_sigma = 3.0
target_shape = (600, 1800)
num_cols = 3

height_ratios = []
for _ in row_keys:
    height_ratios.append(5)   # Görsel satırı
    height_ratios.append(3)   # Metin satırı

height_ratios.append(3)  # ORR / StO2 kutusu (2 satır)

num_rows = len(height_ratios)

fig = plt.figure(figsize=(10, 11), dpi=300)
fig.patch.set_facecolor('white')

gs = gridspec.GridSpec(num_rows, num_cols, figure=fig, height_ratios=height_ratios,
                       hspace=0.0, wspace=0.1)

for col_idx, tp_data in enumerate(time_points):
    for row_idx, row_key in enumerate(row_keys):
        img_row = row_idx * 2
        txt_row = row_idx * 2 + 1

        ax_img = fig.add_subplot(gs[img_row, col_idx])
        ax_txt = fig.add_subplot(gs[txt_row, col_idx])

        if row_idx == 0:
            ax_img.set_title(tp_data['title'], fontsize=13, fontweight='bold', pad=8)

        img_data = tp_data['images'][row_key]
        img_path = os.path.join(base_image_folder, img_data['file']) if img_data['file'] else None

        try:
            if not img_path:
                raise FileNotFoundError
            img = io.imread(img_path)
            if img.ndim == 3 and img.shape[2] == 4:
                img = img[:, :, :3]
            img_resized = resize(img, target_shape, anti_aliasing=True)
            blurred = filters.gaussian(img_resized, sigma=gaussian_blur_sigma,
                                       channel_axis=-1 if img_resized.ndim == 3 else None)
            ax_img.imshow(blurred if blurred.ndim == 3 else blurred, cmap=None if blurred.ndim == 3 else 'gray')
        except FileNotFoundError:
            placeholder = img_data['file'] if img_data['file'] else "(görsel bekleniyor)"
            ax_img.text(0.5, 0.5, f"Bulunamadı:\n{placeholder}",
                        ha='center', va='center', color='red', fontsize=9)

        ax_img.axis('off')

        # Sol etiket
        if col_idx == 0:
            ax_img.text(-0.08, 0.5, row_display_labels[row_key], transform=ax_img.transAxes,
                        fontsize=13, fontweight='bold', ha='right', va='center', rotation=90)

        # Metin kutucuğu
        ax_txt.axis('off')

        int_display = f"{img_data['int_val']:.1f}" if img_data['int_val'] is not None else "..."

        if row_key in absorbance_rows:
            if img_data['int_val'] is not None and img_data['int_val'] > 0:
                absorbance_display = f"{np.log10(255 / img_data['int_val']):.3f}"
            else:
                absorbance_display = "..."
            val_text = (f"Pixel intensity: {int_display}\n"
                        f"A = log$_{{10}}$(255/I): {absorbance_display}")
        else:
            val_text = f"Pixel intensity: {int_display}"

        # Konsantrasyon gösterimi
        conc_val = img_data.get('conc_val', img_data.get('conc_val_SDT'))
        conc_display = f"{conc_val} µM" if conc_val is not None else "..."
        val_text += f"\nRelative conc.: {conc_display}"

        ax_txt.text(0.5, 1.0, val_text, transform=ax_txt.transAxes,
                    fontsize=9, ha='center', va='top',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='#f1f3f5',
                              edgecolor='#ced4da', linewidth=1))

    # ORR / StO2 kutucuğu — son satır
    ax_orr = fig.add_subplot(gs[-1, col_idx])
    ax_orr.axis('off')
    st_o2_val = tp_data.get('stO2', tp_data.get('stO2_SDT'))
    stats_text = (f"ORR: {tp_data['orr']:.2f}\n"
                  f"$_{{VIS}}$StO$_2$: {st_o2_val:.2f} %")
    ax_orr.text(0.5, 0.5, stats_text, ha='center', va='center', fontsize=11, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='#f8f9fa', edgecolor='#ced4da', linewidth=2))

plt.savefig('Figure_4.tiff', format='tiff', dpi=300, bbox_inches='tight')