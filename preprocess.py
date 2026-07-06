from pathlib import Path

from datasets import load_dataset

# Matches configs/models.yaml -> paths
DATA_DIR = Path("data/processed")


def format_viquad_to_chat(example):
    context = example['context']
    question = example['question']

    # Kiểm tra xem câu hỏi có câu trả lời không (ViQuAD 2.0 có câu hỏi bẫy không đáp án)
    if len(example['answers']['text']) > 0:
        answer = example['answers']['text'][0]
    else:
        answer = "Không có câu trả lời trong đoạn văn trên."

    # Định dạng theo chuẩn ChatML của Qwen
    messages = [
        {"role": "system", "content": "Bạn là một trợ lý AI thông minh. Hãy trả lời câu hỏi dựa vào ngữ cảnh được cung cấp."},
        {"role": "user", "content": f"Ngữ cảnh: {context}\n\nCâu hỏi: {question}"},
        {"role": "assistant", "content": answer}
    ]
    return {"messages": messages}


if __name__ == "__main__":
    print("--- Đang tải dataset UIT-ViQuAD2.0 ---")
    ds = load_dataset("taidng/UIT-ViQuAD2.0")

    # Format toàn bộ dataset
    print("--- Đang format dữ liệu sang dạng ChatML ---")
    formatted_train = ds['train'].map(format_viquad_to_chat, remove_columns=ds['train'].column_names)
    formatted_val = ds['validation'].map(format_viquad_to_chat, remove_columns=ds['validation'].column_names)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Lưu subset nhỏ (ví dụ 20 dòng) để test code trên Local CPU
    formatted_train.select(range(20)).to_json(
        str(DATA_DIR / "train_local_test.jsonl"), force_ascii=False
    )

    # Lưu bộ dữ liệu đầy đủ để đem lên GPU train thật
    formatted_train.to_json(str(DATA_DIR / "train_full.jsonl"), force_ascii=False)
    formatted_val.to_json(str(DATA_DIR / "val_full.jsonl"), force_ascii=False)
    print(f"--- Hoàn thành! Đã xuất các file .jsonl vào {DATA_DIR}/ ---")
