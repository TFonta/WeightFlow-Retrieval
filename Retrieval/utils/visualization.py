import io
import textwrap
import zipfile
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def save(fig, path):
    fig.tight_layout()
    for ext in (".png", ".pdf"):
        fig.savefig(path.with_suffix(ext), dpi=135, bbox_inches="tight")
    plt.close(fig)


class ImageReader:
    def __init__(self, root):
        self.root = root
        self.archive = {}

    def read(self, folder, name):
        path = self.root / folder / name
        if not path.exists():
            if folder not in self.archive:
                self.archive[folder] = zipfile.ZipFile(self.root / f"{folder}.zip")
            path = io.BytesIO(self.archive[folder].read(f"{folder}/{name}"))
        with Image.open(path) as im:
            im.thumbnail((300, 210))
            return im.convert("RGB").copy()

    def close(self):
        for archive in self.archive.values():
            archive.close()


def qualitative_page(reader, data, qi, rankings, path):
    truth = int(data["positives"][qi])
    n = 5
    fig = plt.figure(figsize=(11, 2.1 * (len(rankings) + 1)))
    grid = fig.add_gridspec(len(rankings) + 1, n)
    gt = fig.add_subplot(grid[0, 0])
    caption = fig.add_subplot(grid[0, 1:])
    axes = [
        [fig.add_subplot(grid[row, col]) for col in range(n)] for row in range(1, len(rankings) + 1)
    ]
    for ax in [gt, caption, *(a for row in axes for a in row)]:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    gt.imshow(reader.read(*data["paths"][truth]))
    gt.set_title(f"Annotated image {int(data['image_ids'][truth])}", fontsize=9)
    caption.text(
        0.02, 0.5, textwrap.fill(data["captions"][qi].strip(), 58), va="center", fontsize=13
    )
    for row, (label, scores) in enumerate(rankings):
        order = np.argsort(-scores, kind="stable")
        rank = int(np.flatnonzero(order == truth)[0]) + 1
        axes[row][0].set_ylabel(f"{label}\nGT rank {rank}", fontsize=9)
        for col, i in enumerate(order[:n]):
            ax = axes[row][col]
            ax.imshow(reader.read(*data["paths"][i]))
            ax.set_title(
                f"#{col + 1}   {scores[i]:.4f}" + ("   GT" if i == truth else ""),
                fontsize=9,
                color="darkgreen" if i == truth else "black",
            )
    save(fig, path)
