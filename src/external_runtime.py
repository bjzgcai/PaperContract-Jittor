import os


def speech_device():
    return os.getenv("JITTOR_DEVICE", "cpu")
