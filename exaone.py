import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import shutil

import torch
from compressed_tensors.offload import load_offloaded_model
from datasets import load_dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    Exaone4ForCausalLM,
    Gemma3ForConditionalGeneration,
)

# ──────────────────────────────────────────────
# 설정 (H200 및 범용 최적화)
# ──────────────────────────────────────────────
MODEL_ID = "LGAI/EXAONE-4.0.1-32B"
OUTPUT_DIR = "./exaone-4.0.1-32B-W4A16"
NUM_CALIBRATION_SAMPLES = 512
MAX_SEQUENCE_LENGTH = 2048

# 1. 출력 디렉토리 초기화
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)

# 2. 모델 및 프로세서 로드
print(f"Loading model: {MODEL_ID}...")
with load_offloaded_model():
    model = Exaone4ForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto_offload",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        # max_memory={"cpu": 14 * 1024**3},
        offload_folder="./offload",
    )
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

# 3. 데이터셋 전처리 (Gemma 3 멀티모달 템플릿 적용)
print("Preprocessing dataset...")
ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
ds = ds.shuffle(seed=42).select(range(NUM_CALIBRATION_SAMPLES))


def preprocess_fn(example):
    return {
        "text": tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )
    }


ds = ds.map(preprocess_fn, remove_columns=ds.column_names)

# 4. W4A16 레시피 설정 (비전 타워 보호 필히 포함)
# H200에서 안정적인 GPTQ 스타일의 W4A16을 적용합니다.
# recipe = QuantizationModifier(
#     targets="Linear",
#     scheme="W4A16",
#     ignore=[
#         "lm_head",
#         r"re:.*vision_model.*",       # 비전 타워 레이어 제외 (KeyError 방지)
#         r"re:.*multi_modal_projector.*", # 멀티모달 커넥터 제외
#         r"re:.*connector.*"
#     ],
# )

recipe = GPTQModifier(
    targets="Linear",
    scheme="W4A16",
    actorder="weight",  # activation ordering으로 품질 향상
    dampening_frac=0.1,  # Hessian 안정화
    ignore=[
        "lm_head",
        # r"re:.*vision_model.*",  # 비전 타워 레이어 제외 (KeyError 방지)
        # r"re:.*multi_modal_projector.*",  # 멀티모달 커넥터 제외
        # r"re:.*connector.*",
    ],
)


# 5. 양자화 실행
print("Starting W4A16 quantization...")
oneshot(
    model=model,
    dataset=ds,
    recipe=recipe,
    tokenizer=tokenizer,
    max_seq_length=MAX_SEQUENCE_LENGTH,
    num_calibration_samples=NUM_CALIBRATION_SAMPLES,
    pipeline="sequential",
    output_dir=OUTPUT_DIR,
)

# 6. 압축 저장
print("Saving compressed model...")
# model.save_pretrained(OUTPUT_DIR, save_compressed=True)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"✅ W4A16 양자화 완료: {OUTPUT_DIR}")
