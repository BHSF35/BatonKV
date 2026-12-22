"""Stream 1,024 visual frames (~169K tokens) on a single 16 GB GPU using BatonKV.

Demonstrates temporal KV reinvestment with the public BatonKV SDK:
  1. Baseline (Full KV BF16, 100% heads): streams chunks until CUDA OOM (~256 frames on 16 GB).
  2. BatonKV (default 4B preset budget=35, storage="int8"): streams all 1,024 frames in ~4.3 GiB
     physical KV (5.44x smaller than dense BF16) and answers 3 blind fine-detail follow-up
     questions probing Beginning (15%), Middle (50%), and End (85%) frames.

Usage (on a 16 GB CUDA GPU with local Qwen3-VL-4B-Instruct checkpoint):
    python examples/stream_1024f_demo.py \\
        --model /path/to/Qwen3-VL-4B-Instruct \\
        --frames-dir /path/to/frames_dir \\
        --out-dir demo_1024f_out
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from batonkv import Policy
from batonkv.adapters.transformers import TransformersSession

STRIDE = 32


def resize_bg(im: Image.Image) -> Image.Image:
    """Standardize stream frames to 512x320 (160 visual tokens per frame)."""
    return im.convert("RGB").resize((512, 320), Image.BICUBIC)


def resize_needle(im: Image.Image, target_tokens: int = 640) -> Image.Image:
    """Resize document slide while preserving aspect ratio (~640 visual tokens)."""
    im = im.convert("RGB")
    w, h = im.size
    scale = min(1.0, math.sqrt((target_tokens * STRIDE * STRIDE) / max(1.0, float(w * h))))
    nw = max(STRIDE, int(round((w * scale) / STRIDE)) * STRIDE)
    nh = max(STRIDE, int(round((h * scale) / STRIDE)) * STRIDE)
    return im.resize((nw, nh), Image.BICUBIC)


def build_chunk_inputs(
    processor,
    images: list[Image.Image],
    chunk_idx: int,
    is_first: bool,
    need_close: bool,
    device: str,
) -> dict:
    """Format one multi-frame chunk for TransformersSession.generate()."""
    if is_first:
        content = [{"type": "image"} for _ in images] + [
            {
                "type": "text",
                "text": (
                    "You are watching a continuous visual stream. Remember fine details from "
                    "every frame; I will ask specific questions afterward. Reply only 'OK'."
                ),
            }
        ]
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=False,
        )
    else:
        close = "<|im_end|>" if need_close else ""
        ph = processor.vision_start_token + processor.image_token + processor.vision_end_token
        imgs_str = "".join(ph for _ in images)
        prompt = (
            f"{close}\n<|im_start|>user\n[Stream chunk {chunk_idx + 1}] {imgs_str}"
            f"Reply only 'OK'.<|im_end|>\n<|im_start|>assistant\n"
        )
    return processor(text=[prompt], images=images, return_tensors="pt").to(device)


def run_policy_stream(
    model,
    processor,
    policy: Policy,
    storage: str,
    bg_frames: list[Image.Image],
    needles: list[dict],
    total_frames: int,
    chunk_size: int,
    label: str,
) -> dict:
    """Stream `total_frames` frames via public TransformersSession and log per-chunk telemetry."""
    device = str(model.device)
    needle_by_idx = {n["frame_idx"]: n["image"] for n in needles}
    n_chunks = (total_frames + chunk_size - 1) // chunk_size

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    base_alloc_gb = torch.cuda.memory_allocated(device) / (1024.0**3)

    steps = []
    oom = False
    oom_frame = None
    oom_error = None
    qa_results = []
    t0 = time.perf_counter()

    im_end_id = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    need_close = False

    with TransformersSession(model, policy, storage=storage, reserve=0) as session:
        try:
            for ci in range(n_chunks):
                f_start = ci * chunk_size
                f_end = min(total_frames, f_start + chunk_size)
                imgs = [
                    needle_by_idx[fi] if fi in needle_by_idx else bg_frames[fi % len(bg_frames)]
                    for fi in range(f_start, f_end)
                ]
                batch = build_chunk_inputs(
                    processor,
                    imgs,
                    ci,
                    is_first=(ci == 0),
                    need_close=need_close,
                    device=device,
                )
                gen_ids = session.generate(**batch, max_new_tokens=2, do_sample=False)
                need_close = bool(gen_ids.numel() == 0 or gen_ids[0, -1].item() != im_end_id)
                del batch, gen_ids
                st = session.cache.stats()
                elapsed = time.perf_counter() - t0
                alloc_gb = torch.cuda.memory_allocated(device) / (1024.0**3)
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0**3)
                kv_gb = st["payload_bytes"] / (1024.0**3)
                dense_gb = st["dense_bytes"] / (1024.0**3)
                rec = {
                    "chunk": ci + 1,
                    "frames": f_end,
                    "seq_len": int(st["seq_len"]),
                    "kv_gb": round(kv_gb, 3),
                    "dense_kv_gb": round(dense_gb, 3),
                    "alloc_vram_gb": round(alloc_gb, 3),
                    "peak_vram_gb": round(peak_gb, 3),
                    "elapsed_s": round(elapsed, 2),
                    "fps": round(f_end / max(elapsed, 1e-6), 2),
                }
                steps.append(rec)
                if (ci + 1) % 4 == 0 or ci == 0 or f_end == total_frames:
                    print(
                        f"[{label}] frame {f_end:4d}/{total_frames} | seq={rec['seq_len']:6d} | "
                        f"kv={rec['kv_gb']:.2f} GB | peak={rec['peak_vram_gb']:.2f} GB | "
                        f"{rec['fps']:.1f} fps",
                        flush=True,
                    )

            # Blind follow-up Q&A over all 3 embedded needles (Beginning, Middle, End)
            for n in needles:
                t_q = time.perf_counter()
                ans = session.ask(
                    processor,
                    f"{n['question']} Answer with only the exact short value from the document.",
                    max_new_tokens=24,
                    do_sample=False,
                )
                q_ms = (time.perf_counter() - t_q) * 1000.0
                qa_results.append(
                    {
                        "slot": n["slot"],
                        "frame_idx": n["frame_idx"],
                        "question": n["question"],
                        "ground_truth": n["ground_truth"],
                        "prediction": ans,
                        "latency_ms": round(q_ms, 1),
                    }
                )
                print(
                    f"  [QA|{label}|{n['slot']} @f{n['frame_idx']}] Q: {n['question']} -> "
                    f"Pred={ans!r} | GT={n['ground_truth']!r} ({q_ms:.0f} ms)",
                    flush=True,
                )

        except torch.cuda.OutOfMemoryError as exc:
            oom = True
            oom_frame = f_end
            oom_error = str(exc).splitlines()[0][:180]
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0**3)
            print(
                f"[{label}] *** CUDA OOM at frame {oom_frame} (peak={peak_gb:.2f} GB) ***",
                flush=True,
            )

    gc.collect()
    torch.cuda.empty_cache()
    return {
        "label": label,
        "storage": storage,
        "base_weights_gb": round(base_alloc_gb, 3),
        "oom": oom,
        "oom_frame": oom_frame,
        "oom_error": oom_error,
        "steps": steps,
        "qa": qa_results,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="Local Qwen3-VL-4B-Instruct checkpoint path")
    ap.add_argument("--frames", type=int, default=1024, help="Total frames to stream")
    ap.add_argument("--chunk-size", type=int, default=16, help="Frames per streaming chunk")
    ap.add_argument("--budget", type=int, default=35, help="BatonKV preset budget (default 4B=35)")
    ap.add_argument("--out-dir", type=Path, default=Path("demo_1024f_out"))
    ap.add_argument("--frames-dir", type=Path, default=None, help="Directory of JPEG/PNG frames")
    ap.add_argument("--data-root", type=Path, default=None, help="Optional ScreenSpot/DocVQA root")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir = args.out_dir / "thumbs"
    thumbs_dir.mkdir(exist_ok=True)

    policy_baton = Policy.preset("4b", budget=args.budget)
    policy_full = Policy.from_mask(
        [[1] * policy_baton.shape[1] for _ in range(policy_baton.shape[0])],
        anchors=policy_baton.anchors,
    )

    print(f"Loading {args.model} ...", flush=True)
    processor = AutoProcessor.from_pretrained(args.model)
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "size"):
        processor.image_processor.size = {
            "shortest_edge": 64 * STRIDE * STRIDE,
            "longest_edge": 4096 * STRIDE * STRIDE,
        }
    model = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to("cuda")
        .eval()
    )

    # Load stream frames (either from a generic --frames-dir or ScreenSpot+DocVQA --data-root)
    if args.frames_dir is not None:
        exts = {".jpg", ".jpeg", ".png", ".webp"}
        img_paths = sorted(p for p in args.frames_dir.iterdir() if p.suffix.lower() in exts)
        if not img_paths:
            raise SystemExit(f"No images found in {args.frames_dir}")
        bg_frames = [resize_bg(Image.open(p)) for p in img_paths[:48]]
        needles = []
        for bi in range(min(24, len(bg_frames))):
            bg_frames[bi].resize((256, 160), Image.BICUBIC).save(
                thumbs_dir / f"bg_{bi:02d}.jpg", quality=85
            )
    elif args.data_root is not None:
        import os
        import sys

        sys.path.insert(0, str(args.data_root / "src"))
        os.environ["VLM_WORK_ROOT"] = str(args.data_root)
        import exp_p16_p1_32b_baton_head_eval as p16

        _, ss_369, _ = p16.load_screenspot_official(max_side=784)
        _, doc_200 = p16.load_docvqa_dev_and_fresh200(max_turns=3)
        bg_frames = [resize_bg(ep["image"]) for ep in ss_369[:48]]
        # 3 distinct DocVQA documents (Fax, Invoice, License Agreement) at 15%, 50%, 85%
        chosen = [
            ("Beginning (15%)", int(round(0.15 * args.frames)), doc_200[3], 2),
            ("Middle (50%)", int(round(0.50 * args.frames)), doc_200[13], 2),
            ("End (85%)", int(round(0.85 * args.frames)), doc_200[5], 1),
        ]
        needles = []
        for slot, fidx, ep, tidx in chosen:
            t = ep["turns"][tidx]
            im_n = resize_needle(ep["image"])
            fname = f"needle_f{fidx}.jpg"
            im_n.save(thumbs_dir / fname, quality=92)
            needles.append(
                {
                    "slot": slot,
                    "frame_idx": fidx,
                    "question": t["question"].strip(),
                    "ground_truth": t["answers"],
                    "image": im_n,
                    "thumb": fname,
                }
            )
        for bi in range(24):
            bg_frames[bi].resize((256, 160), Image.BICUBIC).save(
                thumbs_dir / f"bg_{bi:02d}.jpg", quality=85
            )
    else:
        raise SystemExit("Pass either --frames-dir or --data-root")

    gpu_name = torch.cuda.get_device_name(0)
    gpu_total_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0**3)

    full_res = run_policy_stream(
        model,
        processor,
        policy_full,
        "native",
        bg_frames,
        needles,
        args.frames,
        args.chunk_size,
        "Full KV (BF16)",
    )
    baton_res = run_policy_stream(
        model,
        processor,
        policy_baton,
        "int8",
        bg_frames,
        needles,
        args.frames,
        args.chunk_size,
        f"BatonKV-{args.budget}% + INT8",
    )

    out = {
        "gpu": gpu_name,
        "gpu_vram_gb": round(gpu_total_gb, 2),
        "model": Path(args.model).name,
        "budget": args.budget,
        "total_frames": args.frames,
        "chunk_size": args.chunk_size,
        "needles": [{k: v for k, v in n.items() if k != "image"} for n in needles],
        "full_kv": full_res,
        "batonkv_int8": baton_res,
    }
    trace_path = args.out_dir / "demo_trace.json"
    trace_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nDONE! Saved live SDK trace -> {trace_path}", flush=True)


if __name__ == "__main__":
    main()
