# Ditto for Jittor

This directory adapts [Ditto](https://github.com/antgroup/ditto-talkinghead) for offline portrait animation. See the [project setup](../README.md) for the shared environment. Run these commands from the repository root after installation.

```bash
bash download_models.sh
CUDA_VISIBLE_DEVICES=0 bash scripts/verify-jittor.sh
```

The first check exercises the SDK. The next checks compare six networks with fixed, synthetic-input reference tensors in `checks/`. Those arrays are numerical test fixtures. The model files come from [digital-avatar/ditto-talkinghead](https://huggingface.co/digital-avatar/ditto-talkinghead).

The adapter reads the original checkpoint layout. It folds spectral normalization in memory, executes auxiliary ONNX graphs with Jittor, and handles offline inference on the main thread. Parallel operator compilation is disabled for stability. The optional `check_aux.py` comparison uses ONNX Runtime as a separate reference implementation. Its dependency is listed in `requirements-reference.txt` and is excluded from normal inference.

The upstream project credits [S2G-MDDiffusion](https://github.com/thuhcsi/S2G-MDDiffusion) and [LivePortrait](https://github.com/KwaiVGI/LivePortrait). See the [Apache 2.0 license](LICENSE).

```bibtex
@article{li2024ditto,
    title={Ditto: Motion-Space Diffusion for Controllable Realtime Talking Head Synthesis},
    author={Li, Tianqi and Zheng, Ruobing and Yang, Minghui and Chen, Jingdong and Yang, Ming},
    journal={arXiv preprint arXiv:2411.19509},
    year={2024}
}
```
