"""Quantize google/gemma-4-31B-it to GPTQ W4A16 with LLM Compressor."""

from __future__ import annotations

import argparse
import importlib
import shutil
from contextlib import contextmanager
from pathlib import Path

import psutil
import torch
from compressed_tensors.distributed import get_source_rank, is_distributed
from compressed_tensors.offload import load_offloaded_model, set_onload_device
from datasets import load_dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

DEFAULT_MODEL_ID = "google/gemma-4-31B-it"
DEFAULT_OUTPUT_DIR = Path("gemma-4-31B-it-W4A16")
DEFAULT_OFFLOAD_DIR = Path("offload/gemma-4-31B-it")
DEFAULT_DATASET = "HuggingFaceH4/ultrachat_200k"
DEFAULT_DATASET_SPLIT = "train_sft"


@contextmanager
def load_gemma4_offloaded_model(
    disk_offload: bool = False,
    extra_cpu_mem: int = 5_000_000_000,
):
    """Bridge Gemma 4 to the offload stack pinned by llmcompressor."""
    load_module = importlib.import_module("compressed_tensors.offload.load")
    convert_module = importlib.import_module(
        "compressed_tensors.offload.convert.from_accelerate"
    )
    dispatch_module = importlib.import_module(
        "compressed_tensors.offload.dispatch"
    )
    modeling_utils = importlib.import_module("transformers.modeling_utils")
    original_from_accelerate = load_module.from_accelerate
    original_get_device_map = modeling_utils._get_device_map

    def get_device_map_with_vision_buffers(
        model,
        device_map,
        max_memory,
        hf_quantizer,
    ):
        resolved_map = original_get_device_map(
            model,
            device_map,
            max_memory,
            hf_quantizer,
        )
        if not disk_offload:
            return resolved_map

        vision_tower = "model.vision_tower"
        standardization_buffers = (
            f"{vision_tower}.std_bias",
            f"{vision_tower}.std_scale",
        )

        def is_covered(tensor_name):
            return any(
                module_name == ""
                or tensor_name == module_name
                or tensor_name.startswith(f"{module_name}.")
                for module_name in resolved_map
            )

        if all(is_covered(name) for name in standardization_buffers):
            return resolved_map

        # The text-only recipe never executes the vision tower. Keeping the
        # whole tower on disk avoids an Accelerate split that omits its direct
        # standardization buffers at memory-dependent split boundaries.
        resolved_map = {
            name: placement
            for name, placement in resolved_map.items()
            if name != vision_tower and not name.startswith(f"{vision_tower}.")
        }
        resolved_map[vision_tower] = "disk"
        return resolved_map

    def from_accelerate_with_gemma4_fixes(model):
        for module in model.modules():
            for name, buffer in module.named_buffers(recurse=False):
                if buffer.device.type == "meta" and not isinstance(
                    buffer, torch.nn.Buffer
                ):
                    persistent = name not in module._non_persistent_buffers_set
                    module._buffers[name] = torch.nn.Buffer(
                        buffer,
                        persistent=persistent,
                    )

        device_map, offload_dir = convert_module.remove_accelerate(model)

        # Accelerate leaves the tied lm_head on meta without a disk mapping.
        # Re-tie it and give it the input embedding's offload placement.
        model.tie_weights()
        input_embeddings = model.get_input_embeddings()
        output_embeddings = model.get_output_embeddings()
        module_names = {
            id(module): name
            for name, module in model.named_modules(remove_duplicate=False)
        }
        device_map[module_names[id(output_embeddings)]] = device_map[
            module_names[id(input_embeddings)]
        ]

        broadcast_obj = [device_map, offload_dir]
        if is_distributed():
            torch.distributed.broadcast_object_list(
                broadcast_obj,
                src=get_source_rank(),
            )
        dispatch_module.dispatch_with_map(model, *broadcast_obj)
        return tuple(broadcast_obj)

    modeling_utils._get_device_map = get_device_map_with_vision_buffers
    load_module.from_accelerate = from_accelerate_with_gemma4_fixes
    try:
        with load_offloaded_model(
            model_class=Gemma4ForConditionalGeneration,
            extra_cpu_mem=extra_cpu_mem,
        ):
            yield
    finally:
        load_module.from_accelerate = original_from_accelerate
        modeling_utils._get_device_map = original_get_device_map


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gemma 4 31B IT 모델을 GPTQ W4A16으로 양자화합니다."
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--model-revision", default="main")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--device-map",
        choices=("auto", "auto_offload", "cpu"),
        default="auto_offload",
        help=(
            "모델 로딩 위치입니다. 기본값 auto_offload는 가중치를 CPU/디스크에 "
            "보관하고 양자화할 레이어만 GPU에 올립니다. auto는 초기 로딩부터 "
            "GPU도 사용하지만 양자화 작업 공간 부족으로 OOM이 발생할 수 있습니다."
        ),
    )
    parser.add_argument(
        "--offload-dir",
        type=Path,
        default=DEFAULT_OFFLOAD_DIR,
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--dataset-split", default=DEFAULT_DATASET_SPLIT)
    parser.add_argument("--num-calibration-samples", type=int, default=128)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--dampening-frac",
        type=float,
        default=0.2,
        help="Hessian 안정화를 위한 GPTQ diagonal dampening 비율입니다.",
    )
    parser.add_argument(
        "--cpu-memory-reserve-gb",
        type=int,
        default=8,
        help=(
            "가중치 적재에 사용하지 않고 activation/GPTQ 작업용으로 남겨둘 "
            "CPU RAM 크기(GiB)입니다."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="기존 output-dir을 삭제하고 다시 양자화합니다.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    for name in (
        "num_calibration_samples",
        "max_seq_length",
        "batch_size",
        "cpu_memory_reserve_gb",
    ):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be at least 1")

    if not 0.0 < args.dampening_frac <= 1.0:
        raise ValueError("--dampening-frac must be greater than 0 and at most 1")

    total_ram = psutil.virtual_memory().total
    reserve = args.cpu_memory_reserve_gb * 2**30
    if reserve > total_ram - 2 * 2**30:
        raise ValueError(
            "--cpu-memory-reserve-gb must leave at least 2 GiB "
            "for model weight offloading"
        )

    if args.output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output directory already exists: {args.output_dir}. "
                "Use --overwrite to replace it."
            )
        shutil.rmtree(args.output_dir)

    args.offload_dir.mkdir(parents=True, exist_ok=True)

def disable_unused_shared_kv_states(model) -> None:
    """Avoid caching dead KV activations that sequential offload turns into meta tensors."""
    text_config = model.config.text_config
    if getattr(text_config, "num_kv_shared_layers", 0) != 0:
        return

    layers = model.model.language_model.layers
    if any(layer.self_attn.is_kv_shared_layer for layer in layers):
        raise RuntimeError(
            "Gemma 4 reports no shared-KV layers, but the model contains one"
        )

    disabled = 0
    for layer in layers:
        if layer.self_attn.store_full_length_kv:
            layer.self_attn.store_full_length_kv = False
            disabled += 1

    print(
        "Disabled unused shared-KV state capture in "
        f"{disabled} layers for sequential offload"
    )

@contextmanager
def allow_meta_buffers_during_save(model):
    """Let Transformers identify offloaded meta buffers without treating them as parameters."""
    original_get_parameter = model.get_parameter

    def get_parameter_or_buffer(name):
        try:
            return original_get_parameter(name)
        except AttributeError as parameter_error:
            try:
                return model.get_buffer(name)
            except AttributeError:
                raise parameter_error

    object.__setattr__(model, "get_parameter", get_parameter_or_buffer)
    try:
        yield
    finally:
        object.__setattr__(model, "get_parameter", original_get_parameter)




def prepare_calibration_dataset(args: argparse.Namespace, processor):
    print(
        f"Loading calibration dataset: {args.dataset} "
        f"({args.dataset_split})"
    )
    dataset = load_dataset(args.dataset, split=args.dataset_split)
    sample_count = min(args.num_calibration_samples, len(dataset))
    if sample_count < args.num_calibration_samples:
        print(
            f"Dataset has only {sample_count} rows; "
            "using all rows for calibration."
        )

    dataset = dataset.shuffle(seed=args.seed).select(range(sample_count))

    def render_chat(example):
        return {
            "text": processor.apply_chat_template(
                example["messages"],
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
        }

    mapped_dataset = dataset.map(
        render_chat,
        remove_columns=dataset.column_names,
    )
    return mapped_dataset, sample_count


def main() -> None:
    args = parse_args()
    validate_args(args)
    total_ram_gib = psutil.virtual_memory().total / 2**30
    print(f"Detected Linux/WSL RAM: {total_ram_gib:.1f} GiB")

    print(f"Loading processor: {args.model_id}")
    processor = AutoProcessor.from_pretrained(
        args.model_id,
        revision=args.model_revision,
    )
    dataset, sample_count = prepare_calibration_dataset(args, processor)

    if args.device_map == "auto_offload":
        load_mode = f"CPU/disk offload ({args.offload_dir})"
    else:
        load_mode = args.device_map
    print(f"Loading model with device map {load_mode}: {args.model_id}")
    using_disk_offload = args.device_map in {"auto", "auto_offload"}

    print(
        f"Reserving {args.cpu_memory_reserve_gb} GiB CPU RAM "
        "for calibration activations and GPTQ workspace"
    )
    with load_gemma4_offloaded_model(
        disk_offload=using_disk_offload,
        extra_cpu_mem=args.cpu_memory_reserve_gb * 2**30,
    ):
        model = Gemma4ForConditionalGeneration.from_pretrained(
            args.model_id,
            revision=args.model_revision,
            dtype=torch.bfloat16,
            device_map=args.device_map,
            offload_folder=str(args.offload_dir),
            offload_buffers=using_disk_offload,
        )
    disable_unused_shared_kv_states(model)
    text_config = model.config.text_config
    activation_cache_gib = (
        sample_count
        * args.max_seq_length
        * text_config.hidden_size
        * torch.tensor([], dtype=torch.bfloat16).element_size()
        / 2**30
    )
    print(
        "Estimated minimum sequential activation cache: "
        f"{activation_cache_gib:.2f} GiB"
    )

    if torch.cuda.is_available():
        quantization_device = torch.device("cuda", torch.cuda.current_device())
    else:
        quantization_device = torch.device("cpu")
        print("CUDA is unavailable; quantization will run on CPU.")
    set_onload_device(model, quantization_device)
    print(f"Quantization execution device: {quantization_device}")

    # Text-only calibration cannot observe the multimodal towers. Keep those
    # modules in BF16 and quantize only the decoder's Linear layers.
    recipe = GPTQModifier(
        targets="Linear",
        scheme="W4A16",
        actorder="weight",
        dampening_frac=args.dampening_frac,
        ignore=[
            "lm_head",
            r"re:.*vision_tower.*",
            r"re:.*embed_vision.*",
            r"re:.*audio_tower.*",
            r"re:.*embed_audio.*",
        ],
    )

    print(
        "Starting GPTQ W4A16 quantization "
        f"({sample_count} samples, max length {args.max_seq_length}, "
        f"dampening {args.dampening_frac})"
    )
    oneshot(
        model=model,
        dataset=dataset,
        recipe=recipe,
        processor=processor,
        max_seq_length=args.max_seq_length,
        num_calibration_samples=sample_count,
        batch_size=args.batch_size,
        pipeline="sequential",
        sequential_offload_device="cpu",
        sequential_prefetch=True,
        save_compressed=True,
    )

    # LLM Compressor does not expose save kwargs through oneshot. Save explicitly
    # with small shards so offloaded tensors never require the default 50 GB of RAM.
    with allow_meta_buffers_during_save(model):
        model.save_pretrained(
            args.output_dir,
            save_compressed=True,
            max_shard_size="2GB",
        )

    # Preserve Gemma 4 multimodal preprocessing metadata in the output model.
    processor.save_pretrained(args.output_dir)
    print(f"W4A16 quantization complete: {args.output_dir}")


if __name__ == "__main__":
    main()
