"""Local Streamlit app for inspecting checkpoints and generating text."""

import json
from dataclasses import asdict
from pathlib import Path

import streamlit as st

from mini_llm.config import GenerateConfig
from mini_llm.demo import DEMO_PROMPT, load_demo
from mini_llm.generate import generate_text, load_inference
from mini_llm.model import MiniLLM
from mini_llm.trainer import resolve_device


def parameter_breakdown(model: MiniLLM) -> dict[str, int]:
    groups = {
        "Token embeddings": sum(p.numel() for p in model.embedding.parameters()),
        "Attention": sum(p.numel() for block in model.blocks for p in block.attention.parameters()),
        "Feed-forward": sum(p.numel() for block in model.blocks for p in block.ffn.parameters()),
        "Normalization": model.norm.weight.numel() + sum(
            block.attention_norm.weight.numel() + block.ffn_norm.weight.numel() for block in model.blocks
        ),
    }
    if not model.config.tie_embeddings:
        groups["Output projection"] = model.lm_head.weight.numel()
    return groups


def read_history(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip() and line.endswith("\n")]


@st.cache_resource
def cached_demo():
    return load_demo()


@st.cache_resource(max_entries=2)
def cached_checkpoint(checkpoint: Path, checkpoint_mtime: int, tokenizer_mtime: int):
    return load_inference(checkpoint, resolve_device())


def training_charts(path: Path) -> None:
    try:
        rows = read_history(path)
        series = {
            name: [{"Step": row["step"], label: row[name]} for row in rows if name in row]
            for name, label in (("train_loss", "Training loss"), ("val_loss", "Validation loss"),
                                ("perplexity", "Validation perplexity"))
        }
    except (OSError, ValueError, KeyError, TypeError) as error:
        st.warning(f"Could not read training history. {error}")
        return
    if not rows:
        st.info("Run pretraining or fine-tuning to populate loss_history.jsonl.")
        return
    for column, (name, label) in zip(st.columns(3), [
        ("train_loss", "Training loss"), ("val_loss", "Validation loss"),
        ("perplexity", "Validation perplexity"),
    ]):
        if series[name]:
            column.subheader(label)
            column.line_chart(series[name], x="Step", y=label, height=225)


def main() -> None:
    st.set_page_config(page_title="mini-llm", layout="wide")
    st.title("mini-llm")
    candidates = sorted(Path("checkpoints").glob("*/best.pt"))
    checkpoints = {str(candidate): candidate for candidate in candidates}
    source = st.sidebar.selectbox("Checkpoint", [*checkpoints, "Bundled demo", "Local path"])
    checkpoint = checkpoints.get(source)
    if source == "Local path":
        path = st.sidebar.text_input("Checkpoint file", placeholder="checkpoints/pretrain/best.pt")
        checkpoint = Path(path.strip()).expanduser() if path.strip() else None
    if checkpoint is None and source == "Local path":
        st.info("Enter a checkpoint path or select the bundled demo.")
        return
    if checkpoint is None:
        model, tokenizer = cached_demo()
        st.info("Bundled demo. It learned one short continuation. Run pretraining to create your own checkpoint.")
    else:
        try:
            model, tokenizer = cached_checkpoint(
                checkpoint, checkpoint.stat().st_mtime_ns,
                checkpoint.with_name("tokenizer.json").stat().st_mtime_ns,
            )
        except (OSError, ValueError, RuntimeError) as error:
            st.error(f"Could not load this checkpoint and its neighboring tokenizer.json. {error}")
            return

    columns = st.columns(3)
    columns[0].metric("Parameters", f"{model.count_parameters():,}")
    columns[1].metric("Context length", f"{model.config.context_len:,} tokens")
    columns[2].metric("Device", str(model.embedding.weight.device))
    generate_tab, architecture_tab, training_tab = st.tabs(["Generate", "Architecture", "Training"])
    with generate_tab:
        prompt = st.text_area("Prompt", DEMO_PROMPT, height=120)
        controls = st.columns(4)
        temperature = controls[0].slider("Temperature", 0.0, 2.0, 0.0, 0.05)
        top_k = controls[1].slider("Top-k", 0, min(200, tokenizer.vocab_size), 40)
        top_p = controls[2].slider("Top-p", 0.01, 1.0, 0.95)
        max_tokens = controls[3].slider("Max new tokens", 1, 256, 48)
        chat = st.checkbox("Use chat formatting", value=checkpoint is not None and "sft" in checkpoint.parent.name)
        if st.button("Generate", type="primary"):
            config = GenerateConfig(max_tokens, temperature, top_k, top_p)
            with st.spinner("Generating"):
                result = generate_text(model, tokenizer, prompt, config, chat=chat)
            st.text(result or "The model ended the response before producing visible text.")
    with architecture_tab:
        st.subheader("Parameter breakdown")
        st.table([{"Component": name, "Parameters": count}
                  for name, count in parameter_breakdown(model).items()])
        with st.expander("Model configuration"):
            st.json(asdict(model.config))
    with training_tab:
        default_history = checkpoint.with_name("loss_history.jsonl") if checkpoint else Path(
            "checkpoints/pretrain/loss_history.jsonl"
        )
        path = st.text_input("Metrics file", str(default_history))
        training_charts(Path(path))


if __name__ == "__main__":
    main()
