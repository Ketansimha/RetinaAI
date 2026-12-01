
import base64
import io

import numpy as np

from PIL import Image


def image_to_base64(image_array):

    array = np.asarray(image_array)

    if array.dtype != np.uint8:

        raise ValueError(
            "Expected an unsigned 8-bit image."
        )

    image = Image.fromarray(array)

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="PNG"
    )

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")

    return f"data:image/png;base64,{encoded}"
