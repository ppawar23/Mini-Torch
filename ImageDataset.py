import os
import numpy as np
import matplotlib.pyplot as plt

from Dataset import Dataset


def _center_crop(image, crop):
    """Center-crop an (H, W, ...) image to a square of side `crop`."""
    h, w = image.shape[0], image.shape[1]
    top = (h - crop) // 2
    left = (w - crop) // 2
    return image[top:top + crop, left:left + crop]
# end function


def _bilinear_resize(image, size):
    """
    Resize an (H, W, C) image to (size, size, C) with bilinear interpolation.
    Implemented in pure NumPy so the framework stays dependency-free.
    """
    h, w = image.shape[0], image.shape[1]
    # Sample coordinates at pixel centers and clamp to the source grid.
    ys = (np.arange(size) + 0.5) * (h / size) - 0.5
    xs = (np.arange(size) + 0.5) * (w / size) - 0.5
    ys = np.clip(ys, 0, h - 1)
    xs = np.clip(xs, 0, w - 1)

    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]

    Ia = image[y0][:, x0]
    Ib = image[y0][:, x1]
    Ic = image[y1][:, x0]
    Id = image[y1][:, x1]
    top = Ia * (1 - wx) + Ib * wx
    bottom = Ic * (1 - wx) + Id * wx
    return top * (1 - wy) + bottom * wy
# end function


class ImageDataset(Dataset):
    """
    Dataset class for loading individual image files from a directory.

    Each raw CelebA image (218x178) is center-cropped to a square and
    bilinearly resized to `image_size` x `image_size`, then normalized to the
    range [-1, 1] so it matches the Generator's Tanh output.
    """
    def __init__(self, directory_path, file_range, image_size=64, cache=True):
        """
        Args:
            directory_path (str): Folder containing images named '######.jpg'.
            file_range (range or iterable): Numeric file names to load,
                                            e.g. range(1, 20001).
            image_size (int): Side length of the square output image.
            cache (bool): Keep each decoded/resized image in RAM so later epochs
                          skip the JPEG decode + resize (≈1 GB for 20k images).
        """
        super().__init__(features=np.empty((0,), dtype=np.float32),
                         labels=np.empty((0,), dtype=np.int32))
        self.directory_path = directory_path
        self.file_numbers = list(file_range)
        self.image_size = image_size
        self.cache = {} if cache else None
    # end method

    def __len__(self):
        return len(self.file_numbers)
    # end method

    def __getitem__(self, index):
        """
        Returns:
            tuple: (image_tensor (C, H, W) in [-1, 1], dummy_label)
        """
        dummy_label = np.array([], dtype=np.float32)

        # Return the preprocessed image straight from the cache if we have it.
        if self.cache is not None and index in self.cache:
            return self.cache[index], dummy_label

        file_num = self.file_numbers[index]
        file_name = f"{file_num:06d}.jpg"
        file_path = os.path.join(self.directory_path, file_name)

        image = plt.imread(file_path)
        image = np.array(image, dtype=np.float32)

        # Crop to a centered square, then resize to the target resolution.
        side = min(image.shape[0], image.shape[1])
        image = _center_crop(image, side)
        if image.ndim == 2:
            image = image[:, :, None]
        image = _bilinear_resize(image, self.image_size)

        # Normalize [0, 255] -> [-1, 1]: maps 0 -> -1.0 and 255 -> +1.0.
        image = (image / 127.5) - 1.0

        # Enforce channel-first layout (C, H, W).
        image = np.transpose(image, (2, 0, 1)).astype(np.float32)

        if self.cache is not None:
            self.cache[index] = image
        return image, dummy_label
    # end method
# end class
