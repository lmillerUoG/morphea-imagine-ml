import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from skimage import measure
import textwrap
import math
import shutil
import stat
from datetime import date

# --- CONFIGURATION ---
csv_path = "../source_data/IMAGINE_specim_segmentation_table (2).csv"
output_folder = "../results"
os.makedirs(output_folder, exist_ok=True)

# Spectral image size and format info (from HDR)
LINES = 512
SAMPLES = 512
BANDS = 204
DTYPE = np.float32  # ENVI type 4

# Target wavelengths for RGB
target_wavelengths = {'R': 650, 'G': 550, 'B': 450}

# These are from your HDR
wavelengths = [
    397.32, 400.20, 403.09, 405.97, 408.85, 411.74, 414.63, 417.52, 420.40,
    423.29, 426.19, 429.08, 431.97, 434.87, 437.76, 440.66, 443.56, 446.45,
    449.35, 452.25, 455.16, 458.06, 460.96, 463.87, 466.77, 469.68, 472.59,
    475.50, 478.41, 481.32, 484.23, 487.14, 490.06, 492.97, 495.89, 498.80,
    501.72, 504.64, 507.56, 510.48, 513.40, 516.33, 519.25, 522.18, 525.10,
    528.03, 530.96, 533.89, 536.82, 539.75, 542.68, 545.62, 548.55, 551.49,
    554.43, 557.36, 560.30, 563.24, 566.18, 569.12, 572.07, 575.01, 577.96,
    580.90, 583.85, 586.80, 589.75, 592.70, 595.65, 598.60, 601.55, 604.51,
    607.46, 610.42, 613.38, 616.34, 619.30, 622.26, 625.22, 628.18, 631.15,
    634.11, 637.08, 640.04, 643.01, 645.98, 648.95, 651.92, 654.89, 657.87,
    660.84, 663.81, 666.79, 669.77, 672.75, 675.73, 678.71, 681.69, 684.67,
    687.65, 690.64, 693.62, 696.61, 699.60, 702.58, 705.57, 708.57, 711.56,
    714.55, 717.54, 720.54, 723.53, 726.53, 729.53, 732.53, 735.53, 738.53,
    741.53, 744.53, 747.54, 750.54, 753.55, 756.56, 759.56, 762.57, 765.58,
    768.60, 771.61, 774.62, 777.64, 780.65, 783.67, 786.68, 789.70, 792.72,
    795.74, 798.77, 801.79, 804.81, 807.84, 810.86, 813.89, 816.92, 819.95,
    822.98, 826.01, 829.04, 832.07, 835.11, 838.14, 841.18, 844.22, 847.25,
    850.29, 853.33, 856.37, 859.42, 862.46, 865.50, 868.55, 871.60, 874.64,
    877.69, 880.74, 883.79, 886.84, 889.90, 892.95, 896.01, 899.06, 902.12,
    905.18, 908.24, 911.30, 914.36, 917.42, 920.48, 923.55, 926.61, 929.68,
    932.74, 935.81, 938.88, 941.95, 945.02, 948.10, 951.17, 954.24, 957.32,
    960.40, 963.47, 966.55, 969.63, 972.71, 975.79, 978.88, 981.96, 985.05,
    988.13, 991.22, 994.31, 997.40, 1000.49, 1003.58
]

def find_file_in_path(dat_path, base_dir="../source_data"):
    #print("DAT PATH")
    #print(dat_path)
    found_path = None

    target = dat_path.lower()

    for root, dirs, files in os.walk(base_dir):
        for f in files:
            if f.lower() == target:   # case-insensitive match
                found_path = os.path.join(root, f)  # use the real filename
                break
        if found_path:
            break

    if found_path is None:
        print(f"Filepath not found for {dat_path}")        

    return found_path

def find_nearest_band(target_nm):
    return np.argmin(np.abs(np.array(wavelengths) - target_nm))

# Indices for RGB bands
r_band = find_nearest_band(target_wavelengths['R'])
g_band = find_nearest_band(target_wavelengths['G'])
b_band = find_nearest_band(target_wavelengths['B'])

def get_global_percentiles(cube, lower=2, upper=98):
    """Compute global min/max for each RGB band."""
    return {
        "r": np.percentile(cube[:, :, r_band], [lower, upper]),
        "g": np.percentile(cube[:, :, g_band], [lower, upper]),
        "b": np.percentile(cube[:, :, b_band], [lower, upper]),
    }

def normalize_band_fixed(band, limits):
    low, high = limits
    return np.clip((band - low) / (high - low), 0, 1)


def normalize_band(band, lower=2, upper=98):
    low = np.percentile(band, lower)
    high = np.percentile(band, upper)
    return np.clip((band - low) / (high - low), 0, 1)

def load_and_process_dat(dat_path):
    with open(dat_path, "rb") as f:
        raw = np.fromfile(f, dtype=DTYPE)

    if raw.size != LINES * SAMPLES * BANDS:
        raise ValueError(f"Unexpected size in {dat_path}")

    # BIL reshape and reorient
    bil = raw.reshape((LINES, BANDS, SAMPLES))
    cube = np.transpose(bil, (0, 2, 1))  # -> (lines, samples, bands)
    return cube


def load_mask(mask_path, shape):
    """
    Loads a binary mask from a .bip.hdr file pair and reshapes it.
    Assumes 1-band uint8 image in BIP format.
    """
    bip_path = mask_path.replace(".hdr", "")
    try:
        with open(bip_path, "rb") as f:
            mask_raw = np.fromfile(f, dtype=np.uint16)
        mask = mask_raw.reshape(shape[:2])  # (lines, samples)
        return mask
    except Exception as e:
        raise RuntimeError(f"Failed to load mask: {mask_path}, error: {e}")
        
def save_rgb(cube, name, output_folder, optional_mask=None, optional_dimfactor=0.25,use_global_bands=False,global_limits=None):
    """
    Saves an RGB image from a spectral cube. Optionally applies a binary mask
    to dim non-masked regions.

    Parameters:
    - cube: numpy array of shape (lines, samples, bands)
    - name: output file name (without extension)
    - output_folder: directory to save the PNG
    - optional_mask: (lines, samples) binary mask (1 = foreground, 0 = background)
    - optional_dimfactor: brightness reduction factor for background (default: 0.25)
    """
    # Normalize and stack RGB channels
    r = normalize_band(cube[:, :, r_band])
    g = normalize_band(cube[:, :, g_band])
    b = normalize_band(cube[:, :, b_band])
    if (use_global_bands):
        r = normalize_band_fixed(cube[:, :, r_band], global_limits["r"])
        g = normalize_band_fixed(cube[:, :, g_band], global_limits["g"])
        b = normalize_band_fixed(cube[:, :, b_band], global_limits["b"])
    rgb = np.stack([r, g, b], axis=-1)

    # Apply mask overlay if provided
    if optional_mask is not None:
        rgb = rgb.copy()
        inv_mask = (optional_mask == 0)
        rgb[inv_mask] = (rgb[inv_mask] * optional_dimfactor).astype(rgb.dtype)

    # Save RGB image
    out_path = os.path.join(output_folder, f"{name}.png")
    plt.imsave(out_path, rgb)
    
def draw_rgb_with_outlines(ax, cube, optional_masks=None, optional_dimfactor=0.25):
    def normalize_band(band):
        band_min, band_max = np.min(band), np.max(band)
        return (band - band_min) / (band_max - band_min + 1e-10)

    r = normalize_band(cube[:, :, r_band])
    g = normalize_band(cube[:, :, g_band])
    b = normalize_band(cube[:, :, b_band])
    rgb = np.stack([r, g, b], axis=-1)

    rgb_display = rgb.copy()
    legend_handles = []

    if optional_masks:
        rgb_display = (rgb_display * optional_dimfactor).astype(np.float32)
        num_labels = len(optional_masks)
        colors = plt.cm.get_cmap("tab10", num_labels)

        for i, (mask, label) in enumerate(optional_masks):
            color = colors(i)[:3]
            outline_color = color

            # Restore original RGB in mask region
            for c in range(3):
                rgb_display[:, :, c][mask > 0] = rgb[:, :, c][mask > 0]

            # Find contours and draw outlines
            contours = measure.find_contours(mask.astype(float), 0.5)
            for contour in contours:
                ax.plot(contour[:, 1], contour[:, 0], linewidth=1.5, color=outline_color)

            wrapped_label = "\n".join(textwrap.wrap(label, width=80))
            patch = mpatches.Patch(color=color, label=wrapped_label)
            legend_handles.append(patch)

    ax.imshow(rgb_display)
    ax.axis('off')

    return legend_handles
    

def save_rgb_outlined(cube, name, output_folder, optional_masks=None, optional_dimfactor=0.25):
    num_labels = len(optional_masks) if optional_masks else 0
    legend_space = 0.1 * num_labels if optional_masks else 0

    fig, ax = plt.subplots(figsize=(8, 8))
    legend_handles = draw_rgb_with_outlines(ax, cube, optional_masks, optional_dimfactor)

    if legend_handles:
        fig.legend(handles=legend_handles,
                   loc='lower center',
                   ncol=1,
                   bbox_to_anchor=(0.5, -0.05),
                   frameon=False)
        plt.subplots_adjust(bottom=0.03 * num_labels)

    out_path = os.path.join(output_folder, f"{name}.png")
    plt.savefig(out_path, bbox_inches='tight', dpi=200)
    plt.close()

    
def generate_label_from_row(row):
    if str(row.get("Morphea", "")).strip().lower() == "control":
        return "Control"

    # Start with morphea + activity
    activity = row.get("Active", "").strip().capitalize()
    base_label = "Morphea"
    if activity and activity.lower() not in ["na", ""]:
        base_label += f" ({activity})"

    # Feature columns
    features = [
        "Erythema",
        "Induration",
        "Dermal Atrophy",
        "Deep Atrophy",
        "Dyspigmentation",
        "Sclerosis"
    ]

    present_features = []
    for feat in features:
        val = row.get(feat)
        try:
            if int(val) >= 1:
                present_features.append(feat + " " + str(int(val)))
        except (ValueError, TypeError):
            continue

    if present_features:
        base_label += " [" + ", ".join(present_features) + "]"

    return base_label


import numpy as np
import matplotlib.pyplot as plt

# Helper to find nearest band index
def find_band(wavelengths, target_nm):
    return np.argmin(np.abs(np.array(wavelengths) - target_nm))
    
def lrr_at_wavelength(cube, wavelengths, target_nm):
    band_idx = find_band(wavelengths, target_nm)
    return -np.log10(cube[:, :, band_idx])

# Index calculation functions
def dawsons_erythema_index(cube, wavelengths):
    p = lrr_at_wavelength(cube, wavelengths, 510)
    q = lrr_at_wavelength(cube, wavelengths, 540)
    r = lrr_at_wavelength(cube, wavelengths, 560)
    s = lrr_at_wavelength(cube, wavelengths, 580)
    t = lrr_at_wavelength(cube, wavelengths, 610)

    # Calculate DEI according to the formula
    dei = 100 * (r + (3/2)*(q + s) - 2*(p + t))
    return dei
    
#dawsons_melanin_index
def dawsons_melanin_index(cube, wavelengths):
    # Helper to average reflectance at multiple wavelengths
    def avg_reflectance(target_wavelengths):
        bands = [find_band(wavelengths, wl) for wl in target_wavelengths]
        return np.mean([cube[:, :, b] for b in bands], axis=0)
    
    R1 = avg_reflectance([645, 650, 655])  # avg reflectance around 650 nm
    R2 = avg_reflectance([695, 700, 705])  # avg reflectance around 700 nm
    
    # Avoid division by zero by adding a small epsilon
    epsilon = 1e-6
    term1 = np.log10(1 / (R1 + epsilon))
    term2 = np.log10(1 / (R2 + epsilon) + 0.015)
    
    dmi = 100 * (term1 - term2)
    return dmi
    
#DEIc
def corrected_erythema_index(cube, wavelengths, gamma=0.04):
    dei = dawsons_erythema_index(cube, wavelengths)
    dmi = dawsons_melanin_index(cube, wavelengths)
    deic = dei * (1 + gamma * dmi)
    return deic
    
def erythema_index(cube, wavelengths):
    red_band = find_band(wavelengths, 570)
    green_band = find_band(wavelengths, 520)
    return np.log(cube[:, :, red_band] + 1e-6) - np.log(cube[:, :, green_band] + 1e-6)

def melanin_index(cube, wavelengths):
    blue_band = find_band(wavelengths, 450)
    return -np.log(cube[:, :, blue_band] + 1e-6)

def tissue_water_index(cube, wavelengths):
    band_970 = find_band(wavelengths, 970)
    band_880 = find_band(wavelengths, 880)
    return cube[:, :, band_970] / (cube[:, :, band_880] + 1e-6)

def tissue_hemoglobin_index(cube, wavelengths):
    band_560 = find_band(wavelengths, 560)
    band_540 = find_band(wavelengths, 540)
    return cube[:, :, band_560] - cube[:, :, band_540]

def nir_perfusion_index(cube, wavelengths):
    band_850 = find_band(wavelengths, 850)
    band_750 = find_band(wavelengths, 750)
    return cube[:, :, band_850] / (cube[:, :, band_750] + 1e-6)

def tissue_oxygenation_sto2(cube, wavelengths):
    band_560 = find_band(wavelengths, 560)
    band_540 = find_band(wavelengths, 540)
    return cube[:, :, band_560] / (cube[:, :, band_560] + cube[:, :, band_540] + 1e-6)
    
    
def draw_index_with_outlines(ax, image, optional_masks=None, cmap='gray'):
    ax.imshow(image, cmap=cmap)
    if optional_masks:
        num_labels = len(optional_masks)
        colors = plt.cm.get_cmap("tab10", num_labels)
        for i, (mask, _) in enumerate(optional_masks):
            color = colors(i)[:3]
            contours = measure.find_contours(mask.astype(float), 0.5)
            for contour in contours:
                ax.plot(contour[:, 1], contour[:, 0], linewidth=1.2, color=color)
    ax.axis('off')
    
    
INDEX_FUNCTIONS = [
    ("Tissue Water Index", tissue_water_index),
    ("Tissue Hemoglobin Index", tissue_hemoglobin_index),
    ("NIR Perfusion Index", nir_perfusion_index),
    ("Tissue Oxygenation StO2", tissue_oxygenation_sto2),
    ("Dawson Erythema Index", dawsons_erythema_index),
    ("Dawson Melanin Index", dawsons_melanin_index),
    ("Corrected Erythema Index", corrected_erythema_index),
]

def compute_indices_dict(cube, wavelengths):
    """Return a dict of name -> 2D array for each index."""
    return {name: func(cube, wavelengths) for name, func in INDEX_FUNCTIONS}


# Visualization
def plot_indices_grid(cube, wavelengths, output_path=None, title=None,
                      optional_masks=None, optional_dimfactor=0.25):
    num_plots = len(INDEX_FUNCTIONS) + 1  # +1 for RGB image
    nrows, ncols = 3, 3
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 15))
    axes = axes.flatten()

    # First plot: RGB image
    ax_rgb = axes[0]
    legend_handles = draw_rgb_with_outlines(
        ax_rgb, cube,
        optional_masks=optional_masks,
        optional_dimfactor=optional_dimfactor
    )
    ax_rgb.set_title("RGB with Masks")

    # Plot all index images
    for ax, (label, func) in zip(axes[1:], INDEX_FUNCTIONS):
        index_img = func(cube, wavelengths)
        draw_index_with_outlines(ax, index_img, optional_masks, cmap='gray')
        ax.set_title(label)
        fig.colorbar(ax.images[0], ax=ax, fraction=0.046, pad=0.04)

    if title:
        fig.suptitle(title, fontsize=18)

    if legend_handles:
        fig.legend(handles=legend_handles,
                   loc='lower center',
                   ncol=1,
                   bbox_to_anchor=(0.5, -0.05),
                   frameon=False)
        plt.subplots_adjust(bottom=0.1)

    plt.tight_layout(rect=[0, 0.05, 1, 0.95])

    if output_path:
        plt.savefig(output_path, dpi=200, bbox_inches='tight')
        plt.close()
    else:
        plt.show()



def safe_update_hdr_acquisition_date(
    dat_path,
    new_date="01-01-2024",
    out_dir=None,
    out_name=None,
    suffix="_updated",
    overwrite=False,
    backup_ext=".bak",
    base_dir="../source_data"
):
    """
    Safely locate, copy, and update the .hdr file corresponding to a .dat file.

    Parameters
    ----------
    dat_path : str
        The .dat filename or path (will be searched for in base_dir if not absolute).
    new_date : str or datetime.date
        The date string or datetime.date object (formatted DD-MM-YYYY).
    out_dir : str or None
        Output directory for the updated header. Defaults to same folder as found file.
    out_name : str or None
        Optional explicit new header filename (must end with .hdr).
    suffix : str
        Suffix added to basename if out_name not provided and overwrite=False.
    overwrite : bool
        If True, replaces original .hdr (creates backup if backup_ext not None).
    backup_ext : str
        Backup extension when overwriting. None disables backup.
    base_dir : str
        Base directory for recursive file search (used by find_file_in_path()).

    Returns
    -------
    out_hdr_path : str
        Path to the new header file.
    """

    # Locate the .dat file
    dat_full_path = find_file_in_path(os.path.basename(dat_path), base_dir)
    if dat_full_path is None:
        raise FileNotFoundError(f"Could not find .dat file: {dat_path}")

    # Derive expected .hdr filename and locate it too
    hdr_filename = os.path.splitext(os.path.basename(dat_full_path))[0] + ".hdr"
    hdr_path = find_file_in_path(hdr_filename, base_dir)
    if hdr_path is None:
        raise FileNotFoundError(f"Could not find corresponding .hdr file for {hdr_filename}")

    # Format date
    if isinstance(new_date, date):
        new_date = new_date.strftime("%d-%m-%Y")
    else:
        new_date = str(new_date)

    # Resolve output destination
    hdr_dir = os.path.dirname(hdr_path)
    base = os.path.splitext(os.path.basename(hdr_path))[0]

    if out_name:
        if not out_name.lower().endswith(".hdr"):
            raise ValueError("out_name must end with '.hdr'")
        if out_dir is None:
            out_dir = hdr_dir
        os.makedirs(out_dir, exist_ok=True)
        out_hdr_path = os.path.join(out_dir, out_name)
    elif overwrite:
        out_hdr_path = hdr_path
    else:
        if out_dir is None:
            out_dir = hdr_dir
        os.makedirs(out_dir, exist_ok=True)
        candidate = os.path.join(out_dir, base + suffix + ".hdr")
        count = 1
        while os.path.exists(candidate):
            candidate = os.path.join(out_dir, f"{base}{suffix}_{count}.hdr")
            count += 1
        out_hdr_path = candidate

    # Read the header file
    with open(hdr_path, "rb") as f:
        raw = f.read()
    newline = b"\r\n" if b"\r\n" in raw else b"\n"
    lines = raw.decode(errors="replace").splitlines()

    # Update or add acquisition date (case-insensitive)
    found = False
    for i, line in enumerate(lines):
        if "=" in line:
            left, _ = line.split("=", 1)
            if left.strip().lower() == "acquisition date":
                lines[i] = f"acquisition date = {new_date}"
                found = True
        elif line.strip().lower().startswith("acquisition date"):
            lines[i] = f"acquisition date = {new_date}"
            found = True

    if not found:
        lines.append(f"acquisition date = {new_date}")

    # Make a backup if overwriting
    if overwrite and backup_ext:
        shutil.copy2(hdr_path, hdr_path + backup_ext)

    # Write updated header
    with open(out_hdr_path, "wb") as f:
        for idx, line in enumerate(lines):
            f.write(line.encode())
            if idx < len(lines) - 1 or raw.endswith(newline):
                f.write(newline)

    # Preserve file permissions
    try:
        st = os.stat(hdr_path)
        os.chmod(out_hdr_path, stat.S_IMODE(st.st_mode))
    except Exception:
        pass

    print(f"✅ Updated header saved to: {out_hdr_path}")
    return out_hdr_path
