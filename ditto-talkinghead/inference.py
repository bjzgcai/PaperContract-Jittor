import subprocess
import librosa
import math
import os
import numpy as np
import random

# C* workers in Jittor parallel_compiler.cc crashed during offline inference.
os.environ["use_parallel_op_compiler"] = "0"
import jittor as jt

jt.flags.use_parallel_op_compiler = 0
jt.flags.no_grad = 1
print("Ditto parallel compiler:", jt.flags.use_parallel_op_compiler, flush=True)
jt.flags.use_cuda = int(os.environ.get("JITTOR_DEVICE", "cpu") == "cuda")
if jt.flags.use_cuda:
    jt.cudnn.set_max_workspace_ratio(0.005)
if jt.flags.use_cuda:
    jt.cudnn.set_algorithm_cache_size(1024)
import pickle

from stream_pipeline_offline import StreamSDK


def seed_everything(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["PL_GLOBAL_SEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    jt.set_global_seed(seed)


def load_pkl(pkl):
    with open(pkl, "rb") as f:
        return pickle.load(f)


def run(
    SDK: StreamSDK,
    audio_path: str,
    source_path: str,
    output_path: str,
    more_kwargs: str | dict = {},
):

    if isinstance(more_kwargs, str):
        more_kwargs = load_pkl(more_kwargs)
    setup_kwargs = more_kwargs.get("setup_kwargs", {})
    run_kwargs = more_kwargs.get("run_kwargs", {})

    SDK.setup(source_path, output_path, **setup_kwargs)

    audio, sr = librosa.core.load(audio_path, sr=16000)
    num_f = math.ceil(len(audio) / 16000 * 25)

    fade_in = run_kwargs.get("fade_in", -1)
    fade_out = run_kwargs.get("fade_out", -1)
    ctrl_info = run_kwargs.get("ctrl_info", {})
    SDK.setup_Nd(N_d=num_f, fade_in=fade_in, fade_out=fade_out, ctrl_info=ctrl_info)

    online_mode = SDK.online_mode
    if online_mode:
        chunksize = run_kwargs.get("chunksize", (3, 5, 2))
        audio = np.concatenate([np.zeros((chunksize[0] * 640,), dtype=np.float32), audio], 0)
        split_len = int(sum(chunksize) * 0.04 * 16000) + 80  # 6480
        for i in range(0, len(audio), chunksize[1] * 640):
            audio_chunk = audio[i : i + split_len]
            if len(audio_chunk) < split_len:
                audio_chunk = np.pad(
                    audio_chunk, (0, split_len - len(audio_chunk)), mode="constant"
                )
            SDK.run_chunk(audio_chunk, chunksize)
        SDK.close()
    else:
        try:
            SDK.render_offline(SDK.wav2feat.wav2feat(audio))
        finally:
            SDK.close()
    import sys

    for name in ("torch", "onnxruntime", "mediapipe"):
        if name in sys.modules:
            raise RuntimeError("Unexpected runtime: " + name)
    print("Jittor inference complete", flush=True)

    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            SDK.tmp_output_path,
            "-i",
            audio_path,
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            output_path,
        ],
        check=True,
    )
    print(output_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_root",
        type=str,
        default="./checkpoints/ditto_pytorch",
        help="path to Jittor data_root",
    )
    parser.add_argument(
        "--cfg_pkl",
        type=str,
        default="./checkpoints/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl",
        help="path to cfg_pkl",
    )

    parser.add_argument("--audio_path", type=str, help="path to input wav")
    parser.add_argument("--source_path", type=str, help="path to input image")
    parser.add_argument("--output_path", type=str, help="path to output mp4")
    args = parser.parse_args()

    print("Jittor CUDA:", jt.flags.use_cuda, "PID:", os.getpid(), flush=True)
    data_root = args.data_root  # model dir
    cfg_pkl = args.cfg_pkl  # cfg pkl
    SDK = StreamSDK(cfg_pkl, data_root)

    audio_path = args.audio_path  # .wav
    source_path = args.source_path  # video|image
    output_path = args.output_path  # .mp4

    run(SDK, audio_path, source_path, output_path)
