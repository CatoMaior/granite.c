import sys
from pathlib import Path
from transformers import AutoTokenizer


def main(model_path: str, out_path: Path) -> None:
    tok = AutoTokenizer.from_pretrained(model_path)
    vocab = tok.get_vocab()  # dict: token -> id

    # Invert mapping: id -> token
    id_to_token = {idx: tok for tok, idx in vocab.items()}
    max_id = max(id_to_token.keys())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for i in range(max_id + 1):
            piece = id_to_token.get(i, "<unk>")
            # One token per line, ordered so line index == token ID
            f.write(piece + "\n")

    print(f"Vocabulary written to {out_path} ({max_id + 1} tokens)")


if __name__ == "__main__":
    base_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("granite-4.0-350m-BF16")
    model_path = "ibm-granite/granite-4.0-350m"
    out_path = base_dir / "vocab.txt"
    main(model_path, out_path)
