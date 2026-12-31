import bisect
import hashlib
import json
import math
import os
import subprocess
import tempfile
import urllib.request

import spaces  # must be imported before torch on ZeroGPU
import cv2
import gradio as gr
import imageio_ffmpeg
import numpy as np
import torch
from ccvfi import AutoModel, ConfigType
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from spandrel import ModelLoader

BASE = "https://github.com/xinntao/Real-ESRGAN/releases/download/"
WEIGHTS = {
    "anime-video": BASE + "v0.2.5.0/realesr-animevideov3.pth",
    "anime-hq": BASE + "v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
    "real-hq": BASE + "v0.1.0/RealESRGAN_x4plus.pth",
    "general-denoise": BASE + "v0.2.5.0/realesr-general-x4v3.pth",
    "general-detail": BASE + "v0.2.5.0/realesr-general-wdn-x4v3.pth",
}
MAX_SECONDS = 10
MAX_LONG_SIDE = 3840


def load(url):
    path = os.path.basename(url)
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path + ".tmp")
        os.replace(path + ".tmp", path)
    return ModelLoader().load_from_file(path).model.eval().to("cuda")


MODELS = {name: load(url) for name, url in WEIGHTS.items()}
RIFE = AutoModel.from_pretrained(ConfigType.RIFE_IFNet_v426_heavy, device=torch.device("cuda"), fp16=False)


APISR = "https://github.com/Kiteretsu77/APISR/releases/download/"  # GPL-3.0, made for anime
APISR_WEIGHTS = {
    "apisr-fast": APISR + "v0.2.0/4x_APISR_RRDB_GAN_generator.pth",
    "apisr-hq": APISR + "v0.3.0/4x_APISR_DAT_GAN_generator.pth",
}
APISR_LONG_SIDE = 1280
LOAD_ERRORS = {}


def load_apisr(file):
    """APISR checkpoints wrap the weights and prefix the names with "_orig_mod."."""
    state = torch.load(file, map_location="cpu", weights_only=True)
    for key in ("model_state_dict", "params_ema", "params", "state_dict"):
        if key in state:
            state = state[key]
            break
    state = {key.replace("_orig_mod.", "").replace("module.", ""): value for key, value in state.items()}
    return ModelLoader().load_from_state_dict(state)


for name, url in APISR_WEIGHTS.items():
    try:
        file = os.path.basename(url)
        if not os.path.exists(file):
            urllib.request.urlretrieve(url, file + ".tmp")
            os.replace(file + ".tmp", file)
        # The whole descriptor is kept: it pads tiles to the size DAT needs.
        MODELS[name] = load_apisr(file).eval().to("cuda")
    except Exception as error:  # the other tools keep working
        LOAD_ERRORS[name] = f"{type(error).__name__}: {error}"[:200]
        print(f"Could not load {name}: {error}")


# Real-CUGAN (MIT, bilibili), a 2x anime model. The checksum makes sure the file is the original one.
CUGAN_URL = "https://huggingface.co/spaces/AyakuraMei/Real-CUGAN/resolve/main/weights_v3/up2x-latest-conservative.pth"
CUGAN_SHA256 = "6cfe3b23687915d08ba96010f25198d9cfe8a683aa4131f1acf7eaa58ee1de93"
try:
    if not os.path.exists("cugan.pth"):
        urllib.request.urlretrieve(CUGAN_URL, "cugan.tmp")
        with open("cugan.tmp", "rb") as handle:
            if hashlib.sha256(handle.read()).hexdigest() != CUGAN_SHA256:
                raise ValueError("checksum does not match")
        os.replace("cugan.tmp", "cugan.pth")
    MODELS["cugan"] = ModelLoader().load_from_file("cugan.pth").eval().to("cuda")
except Exception as error:
    LOAD_ERRORS["cugan"] = f"{type(error).__name__}: {error}"[:200]
    print(f"Could not load cugan: {error}")
# Ani4K v2 by Sirosky (CC BY-NC 4.0, non-commercial use only), a 2x model for modern anime.
ANI4K_URL = "https://github.com/Sirosky/Upscale-Hub/releases/download/Ani4K-v2/2x_Ani4Kv2_G6i2_Compact_107500.pth"
try:
    MODELS["ani4k"] = load(ANI4K_URL)
except Exception as error:
    LOAD_ERRORS["ani4k"] = f"{type(error).__name__}: {error}"[:200]
    print(f"Could not load ani4k: {error}")
SCALES = {"cugan": 2, "ani4k": 2}  # every other model is 4x
COMPARE_MODELS = ["ani4k", "apisr-fast", "apisr-hq", "cugan", "anime-hq", "anime-video"]


def enlarge(model, frame, scale=4, tile=384, pad=10):
    """frame: HxWx3 RGB uint8. Returns the enlarged frame, processed in tiles to save GPU memory."""
    h, w, _ = frame.shape
    src = torch.from_numpy(frame).to("cuda").permute(2, 0, 1).float().div_(255)[None]
    out = torch.zeros((1, 3, h * scale, w * scale), device="cpu", dtype=torch.uint8)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0, x0 = max(y - pad, 0), max(x - pad, 0)
            y1, x1 = min(y + tile + pad, h), min(x + tile + pad, w)
            big = model(src[:, :, y0:y1, x0:x1]).clamp_(0, 1).mul_(255).round_().byte()
            th, tw = min(tile, h - y) * scale, min(tile, w - x) * scale
            cy, cx = (y - y0) * scale, (x - x0) * scale
            out[:, :, y * scale:y * scale + th, x * scale:x * scale + tw] = big[:, :, cy:cy + th, cx:cx + tw].cpu()
    return out[0].permute(1, 2, 0).numpy()


def read_info(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, frames


def to_tensor(frame):
    return torch.from_numpy(np.ascontiguousarray(frame)).to("cuda").permute(2, 0, 1).float().div_(255)


def between(first, second, t):
    """RIFE frame between two RGB frames. Hard cuts are not blended."""
    if np.abs(first[::8, ::8].astype(np.int16) - second[::8, ::8]).mean() > 45:
        return first if t < 0.5 else second
    pair = torch.stack([to_tensor(first), to_tensor(second)])[None]
    mid = RIFE.inference(pair, timestep=t, scale=1.0)
    return mid[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()


DEFAULTS = {
    "model": "anime-video", "quality": False, "passes": 1, "scale": 2, "fps": 1, "slow_motion": False,
    "strength": 1.0, "fix_compression": 0.0, "reduce_noise": 0.0, "improve_detail": 0.0,
    "sharpen": 0.0, "dehalo": 0.0, "deblur": 0.0, "codec": "h264", "cq": 18,
    "depth": None, "depth_color": "gray", "compare": False,
    "curve": None, "stretch": 1, "out_fps": 60, "interpolate": True, "dedupe": True,
}
MAX_OUTPUT_SECONDS = 30
MAX_PHOTO_SIDE = 2048
PHOTO_TYPES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic")


def process_photo(path, s):
    with Image.open(path) as picture:
        frame = np.array(ImageOps.exif_transpose(picture).convert("RGB"))
    h, w = frame.shape[:2]
    if max(h, w) > MAX_PHOTO_SIDE:
        raise gr.Error(f"Photo is larger than {MAX_PHOTO_SIDE} px")
    zoom = min(float(s["scale"]), 2 * MAX_PHOTO_SIDE / max(h, w))
    big = restore(frame, (int(w * zoom), int(h * zoom)), s)
    output = os.path.join(tempfile.mkdtemp(), "trf_result.png")
    Image.fromarray(np.ascontiguousarray(big)).save(output)
    return output


def read_settings(text):
    s = {**DEFAULTS, **json.loads(text or "{}")}
    if s["model"] != "none" and s["model"] not in MODELS:
        reason = LOAD_ERRORS.get(s["model"], "this server does not have it")
        raise gr.Error(f'Model {s["model"]} is not available: {reason}')
    s["passes"] = min(max(int(s["passes"]), 1), 3)
    s["scale"] = min(max(int(s["scale"]), 1), 4)
    s["fps"] = min(max(int(s["fps"]), 1), 4)
    s["cq"] = min(max(int(s["cq"]), 10), 40)
    for key in ("strength", "fix_compression", "reduce_noise", "improve_detail", "sharpen", "dehalo", "deblur"):
        s[key] = min(max(float(s[key]), 0.0), 1.0)
    return s


def unsharp(image, amount, sigma):
    if amount <= 0:
        return image
    soft = cv2.GaussianBlur(image, (0, 0), sigma)
    return cv2.addWeighted(image, 1 + amount, soft, -amount, 0)


def clean(frame, s):
    """Filters applied to the source before the model."""
    if s["fix_compression"] > 0:
        frame = cv2.bilateralFilter(frame, 5, 40 * s["fix_compression"], 3)
    if s["reduce_noise"] > 0:
        h = 10 * s["reduce_noise"]
        frame = cv2.fastNlMeansDenoisingColored(np.ascontiguousarray(frame), None, h, h, 5, 15)
    return frame


def model_pass(model, frame, quality, scale=4):
    big = enlarge(model, frame, scale)
    if quality:  # average with a mirrored run: steadier result, twice the time
        mirrored = enlarge(model, np.ascontiguousarray(frame[:, ::-1]), scale)[:, ::-1]
        big = cv2.addWeighted(big, 0.5, np.ascontiguousarray(mirrored), 0.5, 0)
    return big


def resize_to(image, size):
    if (image.shape[1], image.shape[0]) == size:
        return image
    mode = cv2.INTER_AREA if image.shape[1] > size[0] else cv2.INTER_LANCZOS4
    return cv2.resize(image, size, interpolation=mode)


def restore(frame, size, s):
    frame = clean(frame, s)
    h, w = frame.shape[:2]
    base = cv2.resize(frame, size, interpolation=cv2.INTER_CUBIC)
    big = base
    if s["model"] != "none":
        source = frame
        for index in range(s["passes"]):
            if index:
                source = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
            if s["model"] in APISR_WEIGHTS and max(source.shape[:2]) > APISR_LONG_SIDE:
                k = APISR_LONG_SIDE / max(source.shape[:2])
                source = cv2.resize(source, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            big = resize_to(model_pass(MODELS[s["model"]], source, s["quality"], SCALES.get(s["model"], 4)), size)
        big = cv2.addWeighted(big, s["strength"], base, 1 - s["strength"], 0)
    big = unsharp(big, s["improve_detail"], 3.0)
    big = unsharp(big, 1.5 * s["deblur"], 0.7)
    big = unsharp(big, 1.5 * s["sharpen"], 1.2)
    if s["dehalo"] > 0:  # keep values inside the range of the neighbouring source pixels
        k = 2 * math.ceil(size[0] / w) + 1
        kernel = np.ones((k, k), np.uint8)
        clamped = cv2.min(cv2.max(big, cv2.erode(base, kernel)), cv2.dilate(base, kernel))
        big = cv2.addWeighted(clamped, s["dehalo"], big, 1 - s["dehalo"], 0)
    return big


def source_frames(path, factor):
    """Yields RGB frames, with factor - 1 new frames between every pair."""
    previous = None
    for frame in read_frames(path):
        if previous is not None:
            yield previous
            for step in range(1, factor):
                yield between(previous, frame, step / factor)
        previous = frame
    if previous is not None:
        for _ in range(factor):
            yield previous


def read_frames(path):
    cap = cv2.VideoCapture(path)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def bezier(a, b, c, d, t):
    u = 1 - t
    return u * u * u * a + 3 * u * u * t * b + 3 * u * t * t * c + t * t * t * d


def curve_at(curve, x):
    """Same curve as the app draws. Each piece is [ax, ay, bx, by, cx, cy, dx, dy]."""
    piece = next((p for p in curve if x <= p[6]), curve[-1])
    ax, ay, bx, by, cx, cy, dx, dy = piece
    low, high = 0.0, 1.0
    for _ in range(30):
        mid = (low + high) / 2
        if bezier(ax, bx, cx, dx, mid) < x:
            low = mid
        else:
            high = mid
    return min(max(bezier(ay, by, cy, dy, low), 0.0), 1.0)


def changed(first, second):
    """True when any small area differs, so a blink or a moving mouth is not lost."""
    difference = cv2.absdiff(first, second).max(axis=2)
    return cv2.resize(difference, (64, 36), interpolation=cv2.INTER_AREA).max() >= 6


def load_keys(path, fps, dedupe):
    """Returns (positions, frames, count). Repeated drawings are stored once."""
    positions, frames, count, size = [], [], 0, 0
    longest_hold = max(2, round(fps / 6))
    for index, frame in enumerate(read_frames(path)):
        count = index + 1
        if frames and dedupe and not changed(frames[-1], frame):
            continue
        if frames and dedupe and index - positions[-1] > longest_hold:
            # A real pause stays still and only moves just before the next drawing.
            positions.append(index - 2)
            frames.append(frames[-1])
        positions.append(index)
        frames.append(frame)
        size += frame.nbytes
        if size > 4_000_000_000:
            raise gr.Error("This video is too large for time remap. Use a shorter or smaller clip.")
    if frames and positions[-1] != count - 1:
        positions.append(count - 1)
        frames.append(frames[-1])
    return positions, frames, count


def remap_frames(path, fps, s):
    """Yields the result frames of the time curve."""
    positions, frames, count = load_keys(path, fps, s["dedupe"])
    if not frames:
        raise gr.Error("Could not read the video")
    stretch = min(max(int(s["stretch"]), 1), 4)
    total = round(count / fps * stretch * s["out_fps"])
    if total > MAX_OUTPUT_SECONDS * s["out_fps"]:
        raise gr.Error(f"Result would be longer than {MAX_OUTPUT_SECONDS} seconds")
    for n in range(total):
        position = curve_at(s["curve"], n / max(total - 1, 1)) * (count - 1)
        i = max(bisect.bisect_right(positions, position) - 1, 0)
        if i >= len(frames) - 1:
            yield frames[-1]
            continue
        t = min(max((position - positions[i]) / (positions[i + 1] - positions[i]), 0.0), 1.0)
        if t < 0.02 or frames[i] is frames[i + 1]:
            yield frames[i]
        elif t > 0.98:
            yield frames[i + 1]
        elif s["interpolate"]:
            yield between(frames[i], frames[i + 1], t)
        else:
            yield frames[i] if t < 0.5 else frames[i + 1]


DEPTH_REPOS = {
    "depth-anything": "depth-anything/Depth-Anything-V2-Small-hf",  # Apache-2.0
    "zoedepth": "Intel/zoedepth-nyu-kitti",  # ZoeD M12 NK, MIT
}
DEPTH_MODELS = {
    name: (AutoImageProcessor.from_pretrained(repo), AutoModelForDepthEstimation.from_pretrained(repo).to("cuda").eval())
    for name, repo in DEPTH_REPOS.items()
}


def predict_depth(name, frame):
    """Depth of one RGB frame where larger means nearer."""
    processor, model = DEPTH_MODELS[name]
    h, w = frame.shape[:2]
    inputs = processor(images=Image.fromarray(frame), return_tensors="pt").to("cuda")
    outputs = model(**inputs)
    if name == "zoedepth":  # metres: larger means farther
        result = processor.post_process_depth_estimation(outputs, source_sizes=[(h, w)])
        return -result[0]["predicted_depth"].float().cpu().numpy()
    result = processor.post_process_depth_estimation(outputs, target_sizes=[(h, w)])
    return result[0]["predicted_depth"].float().cpu().numpy()


def depth_picture(depth, low, high, color):
    gray = (np.clip((depth - low) / max(high - low, 1e-6), 0, 1) * 255).astype(np.uint8)
    if color == "color":
        return cv2.cvtColor(cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def depth_frames(name, frames, color):
    """The black and white points move slowly, which keeps a video from flickering."""
    low = high = None
    for frame in frames:
        depth = predict_depth(name, frame)
        a, b = np.percentile(depth, (1, 99))
        low = a if low is None else 0.9 * low + 0.1 * a
        high = b if high is None else 0.9 * high + 0.1 * b
        picture = depth_picture(depth, low, high, color)
        h, w = picture.shape[:2]
        yield picture[: h // 2 * 2, : w // 2 * 2]


def process_depth(path, s):
    if s["depth"] not in DEPTH_REPOS:
        raise gr.Error("Unknown depth model")
    output_dir = tempfile.mkdtemp()
    if path.lower().endswith(PHOTO_TYPES):
        with Image.open(path) as picture:
            picture = ImageOps.exif_transpose(picture).convert("RGB")
            picture.thumbnail((2 * MAX_PHOTO_SIDE, 2 * MAX_PHOTO_SIDE))
            frame = np.array(picture)
        output = os.path.join(output_dir, "trf_depth.png")
        Image.fromarray(next(depth_frames(s["depth"], [frame], s["depth_color"]))).save(output)
        return output
    fps, count = read_info(path)
    if count / fps > MAX_SECONDS + 0.5:
        raise gr.Error(f"Video is longer than {MAX_SECONDS} seconds")
    output = os.path.join(output_dir, "trf_depth.mp4")
    writer = None
    try:
        for picture in depth_frames(s["depth"], read_frames(path), s["depth_color"]):
            h, w = picture.shape[:2]
            if writer is None:
                writer = subprocess.Popen(
                    [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                     "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                     "-c:v", "libx264", "-crf", str(s["cq"]), "-preset", "veryfast", "-g", "12", "-pix_fmt", "yuv420p", output],
                    stdin=subprocess.PIPE,
                )
            writer.stdin.write(np.ascontiguousarray(picture).tobytes())
    finally:
        if writer:
            writer.stdin.close()
            writer.wait()
    if writer is None or writer.returncode != 0:
        raise gr.Error("Could not encode the video")
    return output


SECONDS_PER_FRAME = {"ani4k": 0.3, "none": 0.2, "anime-video": 0.5, "apisr-fast": 1.0, "cugan": 1.0, "apisr-hq": 4.0}


def process_compare(path, s):
    """One picture with the same crop from every model, stacked top to bottom."""
    with Image.open(path) as picture:
        frame = np.array(ImageOps.exif_transpose(picture).convert("RGB"))
    h, w = frame.shape[:2]
    # A crop from the middle, so every model is judged on real source pixels.
    k = min(1.0, max(960 / max(w, h), 0.5))
    cw, ch = int(w * k) // 2 * 2, int(h * k) // 2 * 2
    crop = np.ascontiguousarray(frame[(h - ch) // 2:(h - ch) // 2 + ch, (w - cw) // 2:(w - cw) // 2 + cw])
    z = min(2.0, 1920 / max(cw, ch))
    size = (int(cw * z) // 2 * 2, int(ch * z) // 2 * 2)
    names, pictures = ["original"], [cv2.resize(crop, size, interpolation=cv2.INTER_CUBIC)]
    for name in COMPARE_MODELS:
        if name not in MODELS:
            continue
        source = crop
        # The same reduction the video run applies to large sources.
        if name in APISR_WEIGHTS and max(w, h) > APISR_LONG_SIDE:
            f = APISR_LONG_SIDE / max(w, h)
            source = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        pictures.append(np.ascontiguousarray(resize_to(model_pass(MODELS[name], source, False, SCALES.get(name, 4)), size)))
        names.append(name)
    output = os.path.join(tempfile.mkdtemp(), "trf_compare." + ".".join(names) + ".png")
    Image.fromarray(np.concatenate(pictures, axis=0)).save(output)
    return output


def gpu_seconds(video, settings):
    """Asks for about what the job needs, so a short clip fits in a small remaining quota."""
    s = read_settings(settings)
    if s["compare"]:
        return 60
    if video.lower().endswith(PHOTO_TYPES):
        frames = 1
    else:
        fps, count = read_info(video)
        if s["curve"]:
            frames = count / fps * float(s["stretch"]) * float(s["out_fps"])
        else:
            frames = count * s["fps"]
    if s["depth"]:
        each = 0.4
    elif s["curve"] and s["model"] == "none":
        each = 0.2
    else:
        each = SECONDS_PER_FRAME.get(s["model"], 1.0) * s["passes"] * (2 if s["quality"] else 1)
    return int(min(max(20 + frames * each, 30), 120))


@spaces.GPU(duration=gpu_seconds)
@torch.inference_mode()
def process(video, settings):
    if not video:
        raise gr.Error("No file")
    s = read_settings(settings)
    if s["compare"]:
        return process_compare(video, s)
    if s["depth"]:
        return process_depth(video, s)
    if video.lower().endswith(PHOTO_TYPES):
        return process_photo(video, s)
    fps, frames = read_info(video)
    if frames / fps > MAX_SECONDS + 0.5:
        raise gr.Error(f"Video is longer than {MAX_SECONDS} seconds")
    if s["curve"]:
        s["out_fps"] = 30 if int(s["out_fps"]) == 30 else 60
        stream, out_fps, silent = remap_frames(video, fps, s), s["out_fps"], True
    else:
        silent = bool(s["slow_motion"])
        stream, out_fps = source_frames(video, s["fps"]), fps if silent else fps * s["fps"]
    audio = [] if silent else ["-i", video, "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-shortest"]
    codec = ["-c:v", "libx265", "-tag:v", "hvc1"] if s["codec"] == "hevc" else ["-c:v", "libx264"]

    output = os.path.join(tempfile.mkdtemp(), "trf_result.mp4")
    writer = None
    last_in, last_out = None, None
    try:
        for frame in stream:
            h, w = frame.shape[:2]
            zoom = min(float(s["scale"]), MAX_LONG_SIDE / max(h, w))
            size = (int(w * zoom) // 2 * 2, int(h * zoom) // 2 * 2)
            # Anime often repeats frames; reuse the result instead of running the model again.
            if last_in is not None and np.array_equal(frame, last_in):
                big = last_out
            else:
                big = restore(frame, size, s)
                last_in, last_out = frame, big
            if writer is None:
                writer = subprocess.Popen(
                    [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                     "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
                     "-r", str(out_fps), "-i", "-", *audio,
                     *codec, "-crf", str(s["cq"]), "-preset", "veryfast", "-g", "12", "-pix_fmt", "yuv420p", output],
                    stdin=subprocess.PIPE,
                )
            writer.stdin.write(np.ascontiguousarray(big).tobytes())
    finally:
        if writer:
            writer.stdin.close()
            writer.wait()
    if writer is None or writer.returncode != 0:
        raise gr.Error("Could not encode the video")
    return output


demo = gr.Interface(
    fn=process,
    inputs=[
        gr.File(label="Video or photo", file_types=["video", "image"], type="filepath"),
        gr.Textbox(value="{}", label="Settings (JSON)"),
    ],
    outputs=gr.File(label="Result"),
    api_name="process",
    title="TRF AI Server v15",
)

demo.queue(max_size=5).launch(show_error=True)
