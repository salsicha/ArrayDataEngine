import numpy as np

x_size = 32
y_size = 40
rate = 10
duration = 2.0

# ITU-R BT.601 luma weights for R, G, B (what OpenCV's RGB2GRAY uses).
_LUMA_RGB = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def to_gray(image, color_order="rgb"):
    """Grayscale float32 copy of an ``(H, W)``, ``(H, W, 1)``, ``(H, W, 3)``
    or ``(H, W, 4)`` image.

    Colour images are RGB(A), as every ArrayDataEngine source yields them;
    pass ``color_order="bgr"`` for arrays in OpenCV's BGR(A) order.
    """

    if color_order not in ("rgb", "bgr"):
        raise ValueError(f"color_order must be 'rgb' or 'bgr', got {color_order!r}")
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] == 1:
        return arr[..., 0]
    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        channels = arr[..., :3]
        if color_order == "bgr":
            channels = channels[..., ::-1]
        return channels @ _LUMA_RGB
    raise ValueError(f"expected a grayscale or colour image, got shape {arr.shape}")


def align_images(images, color_order="rgb", crop=False):
    """Align consecutive frames by their mean optical flow.

    Colour frames are RGB(A) unless ``color_order="bgr"``.
    When ``crop=True``, trims all aligned frames to their common valid overlap
    instead of padding exposed borders.
    """
    import cv2

    alignments = []

    for i in range(images.shape[0] - 1):
        x_vel, y_vel = dense_optical_flow(images[i], images[i + 1], color_order=color_order)
        alignments.append([np.rint(x_vel), np.rint(y_vel)])

    x_shift = 0
    y_shift = 0
    x_shifts = [0]
    y_shifts = [0]

    new_images = [images[0]]

    height, width = images[0].shape[0], images[0].shape[1]
    out_shape = (width, height)

    for i in range(images.shape[0] - 1):
        align = alignments[i]

        x_shift = int(x_shift + align[0])
        y_shift = int(y_shift + align[1])
        x_shifts.append(x_shift)
        y_shifts.append(y_shift)

        translation_matrix = np.float32([[1, 0, -x_shift], [0, 1, -y_shift]])

        new_img = cv2.warpAffine(images[i + 1], translation_matrix, out_shape)

        if not crop and (x_shift != 0 or y_shift != 0):
            synth_background = make_background()
            img = cv2.resize(synth_background, out_shape)
            if new_img.ndim == 3:
                # The synthetic background is grayscale; fill every channel.
                img = np.repeat(img[..., None], new_img.shape[2], axis=2)
            if x_shift > 0:
                start = max(0, width - x_shift)
                new_img[:, start:] = img[:, start:]
            elif x_shift < 0:
                stop = min(width, -x_shift)
                new_img[:, :stop] = img[:, :stop]
            if y_shift > 0:
                start = max(0, height - y_shift)
                new_img[start:, :] = img[start:, :]
            elif y_shift < 0:
                stop = min(height, -y_shift)
                new_img[:stop, :] = img[:stop, :]

        new_images.append(new_img)

    aligned = np.array(new_images)
    if crop:
        x_min = max(0, max(-s for s in x_shifts))
        x_max = width - max(0, max(s for s in x_shifts))
        y_min = max(0, max(-s for s in y_shifts))
        y_max = height - max(0, max(s for s in y_shifts))
        if y_max > y_min and x_max > x_min:
            aligned = aligned[:, y_min:y_max, x_min:x_max]
    return aligned


def dense_optical_flow(img0, img1, color_order="rgb"):
    """Mean (x, y) optical flow from `img0` to `img1`.

    Colour images are converted to grayscale first; they are RGB(A), as the
    sources yield them, unless ``color_order="bgr"``.
    """
    prev = to_gray(img0, color_order)
    nxt = to_gray(img1, color_order)
    try:
        from skimage.registration import optical_flow_ilk
    except ModuleNotFoundError:
        import cv2

        flow = cv2.calcOpticalFlowFarneback(prev, nxt, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        return np.mean(flow[..., 0]), np.mean(flow[..., 1])

    radius = 50
    v, u = optical_flow_ilk(prev, nxt, radius=radius)

    return np.mean(u), np.mean(v)


def fft_filter(data):
    import scipy.fftpack

    x_size = data.shape[1]
    y_size = data.shape[2]

    sig = data[-10:, :, :]

    rfft = scipy.fftpack.rfft(sig, axis=0)
    amps = 2.0 / sig.shape[0] * rfft

    rfft[0, :, :] = 0
    res = scipy.fftpack.irfft(rfft, axis=0)
    
    k = 0.5
    sig_mean = sig.mean(axis=0)
    res_mean = res.mean(axis=0)
    shift = sig_mean - res_mean
    
    amp = amps[1:, :, :].max(axis=0)
    thresh = np.abs((shift - amp) * k)
    
    res[res <= thresh[np.newaxis, :, :]] = 0
    res[res <= 0] = 0
    
    output_img = res.max(axis=0).astype(int)
    return output_img


def fft_filter_id(data, stage):
    import scipy.fftpack

    x_size = data.shape[1]
    y_size = data.shape[2]

    sig = data[-10:, :, :]
    
    freqs = scipy.fftpack.rfftfreq(sig.shape[0], d=0.1)

    rfft = scipy.fftpack.rfft(sig, axis=0)
    amps = 2.0 / sig.shape[0] * rfft

    rfft[0, :, :] = 0
    res = scipy.fftpack.irfft(rfft, axis=0)
    
    k = 0.5
    sig_mean = sig.mean(axis=0)
    res_mean = res.mean(axis=0)
    shift = sig_mean - res_mean
    
    amp = amps[1:, :, :].max(axis=0)
    thresh = np.abs((shift - amp) * k)
    
    res[res <= thresh[np.newaxis, :, :]] = 0
    res[res <= 0] = 0
    
    max_freq = np.argmax(np.abs(rfft), axis=0)
    max_f = freqs[max_freq]
    
    output_img = res.max(axis=0).astype(int)
    freq_img = max_f.astype(int)
    
    return output_img, freq_img


def _paste_patch(canvas, patch, x_0, y_0):
    """Write patch onto canvas at (x_0, y_0), clipping at the canvas borders."""
    x_start = max(x_0, 0)
    y_start = max(y_0, 0)
    x_stop = min(x_0 + patch.shape[0], canvas.shape[0])
    y_stop = min(y_0 + patch.shape[1], canvas.shape[1])
    if x_stop > x_start and y_stop > y_start:
        canvas[x_start:x_stop, y_start:y_stop] = patch[
            x_start - x_0:x_stop - x_0, y_start - y_0:y_stop - y_0
        ]


def create_synth_image_moving():
    import cv2

    images = []
    times = np.arange(0, 5, 0.1)
    length = times.shape[0]
        
    poses = []
    for t in times:
        pose = {"x": t, "y": 0.0, "z": 0.0}
        poses.append(pose)

    # [x, y, z, period*10]
    beacon_arr = [[1.0, 1.0, 0.0, 0.2, 1.0], [1.0, -1.0, 0.0, 0.4, 1.0], [-1.0, -1.0, 0.0, 1.0, 1.0], [-1.0, 1.0, 0.0, 0.2, 1.0],
                  [1.0, 0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0, 0.0]]

    x_size = 32
    y_size = 40
    
    scale = 100
    x_off = 256
    y_off = 120
    side = 30

    for i, pose in enumerate(poses):
        synth_img = make_background()
        for x in beacon_arr:

            period = x[3]
            if i % ((period / 2.0) * rate) == 0:
                x[4] = x[4] * -1.0

            if x[4] >= 0:
                x_ind = int(x[0] * scale + x_off)
                y_ind = int(x[1] * scale + y_off + i * 16)
                x_0 = int(x_ind-side/2)
                y_0 = int(y_ind-side/2)

                # The drift walks beacons off the canvas; clip instead of
                # letting the broadcast assignment crash.
                _paste_patch(synth_img, make_beacon(), x_0, y_0)

        images.append(synth_img)
        img = cv2.resize(synth_img, (y_size, x_size))

        yield {"data": img,
               "timestamp": i * 0.1,
               "topic": "images",
               "name": "synth_ir"}




def binarization(img, min=0, max=255):
    import cv2
    
    ret, im = cv2.threshold(img.astype(np.uint8), min, max, cv2.THRESH_BINARY)
    
    contours = cv2.findContours(im, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    
    centroids = []
    
    for contour in contours[0]:
        x_list = []
        y_list = []
        for point in contour:
            y = point[0][0]
            x = point[0][1]
            x_list.append(x)
            y_list.append(y)

        a_max = np.argmax(img[x_list, y_list])

        x_mean = x_list[a_max]
        y_mean = y_list[a_max]
    
        centroids.append([x_mean, y_mean])

    return centroids, im



def create_synth_image(t, pose):
    import cv2

    # [x, y, z, period*10]
    beacon_arr = [[1.0, 1.0, 0.0, 5.0], [1.0, -1.0, 0.0, 4.0], [-1.0, -1.0, 0.0, 5.0], [-1.0, 1.0, 0.0, 4.0], 
                  [1.0, 0.0, 0.0, 1.0], [0.0, -1.0, 0.0, 1.0], [-1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]]

    scale = 100
    x_off = 256
    y_off = 320
    side = 30
    
    # every 0.1 second shifts the beacons one pixel
    shift = int(pose["x"] * 10)

    synth_img = make_background()
    for x in beacon_arr:
        period = x[3]
        ts = t * 10
        remainder = np.rint(ts % period)
        if remainder == 0:
            x_ind = int(x[0] * scale + x_off + shift)
            y_ind = int(x[1] * scale + y_off)
            x_0 = int(x_ind-side/2)
            y_0 = int(y_ind-side/2)

            _paste_patch(synth_img, make_beacon(), x_0, y_0)

    # cv2 dsize is (width, height); match create_synth_image_moving's (32, 40)
    img = cv2.resize(synth_img, (y_size, x_size))

    return img


def make_background():
    mean_dark = 15.5375
    std_dark = 2.143087613521848
    window_shape = (512, 640)
    synth_img = np.random.normal(mean_dark, std_dark, window_shape)
    return synth_img


def make_beacon():
    from scipy.stats import multivariate_normal

    mean_dark = 15.5375
    beacon_max = 200
    bound_x = 15
    bound_y = 15
    step = 1
    x, y = np.mgrid[-bound_x:bound_x:step, -bound_y:bound_y:step]
    pos = np.dstack((x, y))
    mean_x = 0
    mean_y = 0
    std_beacon = 41.72827445376682
    std_x = std_beacon
    std_y = std_beacon
    rv = multivariate_normal([mean_x, mean_y], [[std_x, 0], [0, std_y]])
    z = rv.pdf(pos)
    diff_beacon_background = beacon_max - mean_dark
    fake_beacon = ((z - z.min()) / z.max()) * diff_beacon_background + mean_dark
    return fake_beacon
