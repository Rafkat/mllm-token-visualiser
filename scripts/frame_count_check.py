"""Check that models still read a video when the frame count is set by hand.

Usage, on a GPU machine with the package installed (downloads model WEIGHTS):

    python scripts/frame_count_check.py OUTDIR MODEL [MODEL ...]

For each model it makes synthetic videos that show a sequence of large digits,
one per second, then asks the model to list them. Each video is answered with
the model's default sampling and with ``num_frames`` of 8 to 256. A row records
the frames and tokens the package counts, whether the model's real input has
the same length (``count_matches``), the answer, and two scores against the
full digit sequence:
accuracy, 1 - edit distance / length (at least 0), and recall, the share of
digits found in order (longest common subsequence / length), which ignores
extra digits such as a repetition loop. A model may guess unseen digits,
so recall can exceed the fraction of digits visible in the sampled frames.

Results are appended to OUTDIR/results.jsonl, the videos are kept in OUTDIR.
Greedy decoding, bfloat16, batch of one.

Remote modelling code can need its own Transformers version (WeMM-Video-2B's
was written for 5.2.0), and models that use Triton kernels need the Python
development headers to compile them.
"""

import gc
import json
import random
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image as PILImage
from PIL import ImageDraw, ImageFont
from transformers import AutoModelForImageTextToText

from mllm_tokens import Analyzer, Message, Text, Video
from mllm_tokens._video import SingleThreadVideoDecode

FRAME_COUNTS = (None, 8, 16, 32, 64, 128, 256)
LENGTHS = (16, 64)  # seconds, one digit per second
SIZE = 448
SOURCE_FPS = 8
PROMPT = (
    "This video shows a sequence of single digits, one at a time, each on screen "
    "for one second. Write every digit in the order shown, separated by spaces. "
    "Answer with the digits only."
)


def digits(length: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    sequence = [rng.randrange(10)]
    while len(sequence) < length:
        digit = rng.randrange(10)
        if digit != sequence[-1]:  # a repeat would be invisible
            sequence.append(digit)
    return sequence


def font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def write_video(path: Path, sequence: list[int]) -> None:
    big = font(SIZE * 3 // 4)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=SOURCE_FPS)
        codec = stream.codec_context
        codec.width = codec.height = SIZE
        codec.pix_fmt = "yuv420p"
        for digit in sequence:
            image = PILImage.new("RGB", (SIZE, SIZE), "black")
            ImageDraw.Draw(image).text(
                (SIZE / 2, SIZE / 2), str(digit), fill="white", font=big, anchor="mm"
            )
            frame = av.VideoFrame.from_ndarray(np.asarray(image), format="rgb24")
            for _ in range(SOURCE_FPS):
                container.mux(stream.encode(frame))
        container.mux(stream.encode())


def edit_distance(a: list[int], b: list[int]) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = (
                row[j],
                min(row[j] + 1, row[j - 1] + 1, previous + (x != y)),
            )
    return row[-1]


def common_subsequence(a: list[int], b: list[int]) -> int:
    row = [0] * (len(b) + 1)
    for x in a:
        previous = 0
        for j, y in enumerate(b, 1):
            previous, row[j] = (
                row[j],
                previous + 1 if x == y else max(row[j], row[j - 1]),
            )
    return row[-1]


def parse(answer: str) -> list[int]:
    return [int(c) for c in answer if c.isdecimal()]


def run_model(model_id: str, videos: list[tuple[Path, list[int]]], out: Path) -> None:
    started = time.time()
    model = (
        AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, trust_remote_code=True
        )
        .to("cuda")
        .eval()
    )
    print(f"loaded {model_id} in {time.time() - started:.0f}s", flush=True)

    for path, sequence in videos:
        messages = [Message.user(Video(str(path)), Text(PROMPT))]
        for num_frames in FRAME_COUNTS:
            options = {} if num_frames is None else {"num_frames": num_frames}
            row = {
                "model": model_id,
                "seconds": len(sequence),
                "num_frames": num_frames,
            }
            try:
                analyzer = Analyzer.from_pretrained(
                    model_id, trust_remote_code=True, options=options
                )
                report = analyzer.analyze(messages)
                adapter = analyzer._adapter
                normalized = adapter._normalize_messages(messages)
                with SingleThreadVideoDecode():
                    inputs = adapter.processor.apply_chat_template(
                        normalized,
                        tokenize=True,
                        add_generation_prompt=True,
                        return_dict=True,
                        return_tensors="pt",
                        **adapter._video_template_kwargs(normalized),
                    ).to("cuda")
                frames = sum(
                    d.properties.get("frames_sampled") or 0
                    for d in report.media
                    if d.modality == "video"
                )
                row.update(
                    frames=frames,
                    counted_tokens=report.total_tokens,
                    input_tokens=int(inputs["input_ids"].shape[1]),
                    count_matches=report.total_tokens == inputs["input_ids"].shape[1],
                    video_tokens=report.video_tokens,
                )
                torch.cuda.reset_peak_memory_stats()
                tick = time.time()
                with torch.inference_mode():
                    output = model.generate(
                        **inputs, max_new_tokens=400, do_sample=False
                    )
                # Omni models return a ModelOutput with the token sequences.
                output = getattr(output, "sequences", output)
                answer = adapter.processor.batch_decode(
                    output[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
                )[0].strip()
                predicted = parse(answer)
                row.update(
                    answer=answer,
                    accuracy=round(
                        max(0, 1 - edit_distance(predicted, sequence) / len(sequence)),
                        3,
                    ),
                    recall=round(
                        common_subsequence(predicted, sequence) / len(sequence), 3
                    ),
                    digits_answered=len(predicted),
                    peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    seconds_taken=round(time.time() - tick, 1),
                )
            except torch.OutOfMemoryError:
                row["error"] = "CUDA out of memory"
            except Exception as error:  # noqa: BLE001 - recorded per row
                row["error"] = f"{type(error).__name__}: {str(error)[:300]}"
            finally:
                # Release this row's tensors before loading the next input.
                inputs = output = None
                torch.cuda.empty_cache()
            print(json.dumps(row), flush=True)
            with (out / "results.jsonl").open("a") as file:
                file.write(json.dumps(row) + "\n")

    del model
    gc.collect()
    torch.cuda.empty_cache()


def main(out: Path, model_ids: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    videos = []
    for length in LENGTHS:
        sequence = digits(length, seed=length)
        path = out / f"digits-{length}s.mp4"
        if not path.exists():
            write_video(path, sequence)
        videos.append((path, sequence))
    for model_id in model_ids:
        run_model(model_id, videos, out)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), sys.argv[2:])
