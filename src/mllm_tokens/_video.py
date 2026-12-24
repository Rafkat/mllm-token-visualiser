"""Limit only the CPU decoder used inside a video analysis."""

from torch.overrides import TorchFunctionMode


class SingleThreadVideoDecode(TorchFunctionMode):
    """Keep FFmpeg frame threading off during indexed CPU reads.

    We observed inconsistent frames and native crashes with multi-threaded
    H.264 reads. Transformers requests automatic threads and WeMM requests
    two, with no shared processor setting. TorchCodec 0.16 and 1.0 pass the
    count as a keyword to this PyTorch op. A mode is scoped to the current
    thread and call, leaving processor sampling and other decoders alone.
    """

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (
            getattr(func, "__name__", "")
            in {"add_video_stream.default", "_add_video_stream.default"}
            and getattr(func, "namespace", None) == "torchcodec_ns"
            and kwargs.get("device", "cpu") == "cpu"
        ):
            kwargs = {**kwargs, "num_threads": 1}
        return func(*args, **kwargs)
