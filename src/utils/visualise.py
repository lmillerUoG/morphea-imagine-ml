
import matplotlib.pyplot as plt

def plot_img_and_mask(img, mask, figsize=(8, 4)):
    """Display an input image and its predicted/ground truth mask side by side."""
    fig, ax = plt.subplots(1, 2, figsize=figsize)
    ax[0].set_title('Input image')
    ax[0].imshow(img)
    ax[0].axis('off')

    ax[1].set_title('Mask')
    ax[1].imshow(mask, cmap='gray')
    ax[1].axis('off')

    plt.tight_layout()
    plt.show()
