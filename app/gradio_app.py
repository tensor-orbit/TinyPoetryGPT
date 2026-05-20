"""用于 checkpoint 采样的 Gradio UI。"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sample import build_prompt, generate_text  # noqa: E402


def list_checkpoints(ckpt_dir: str | Path) -> list[str]:
    """列出可供 UI 选择的 checkpoint 路径。"""
    path = Path(ckpt_dir)
    if not path.exists():
        return []
    checkpoints = sorted(path.glob("ckpt_step_*.pt"))
    final = path / "ckpt_final.pt"
    if final.exists():
        checkpoints.append(final)
    return [str(ckpt) for ckpt in checkpoints]


def create_app(ckpt_dir: str | Path):
    """创建并返回 Gradio Blocks 应用。"""
    import gradio as gr

    checkpoints = list_checkpoints(ckpt_dir)

    def run_generate(
        ckpt: str,
        theme: str,
        style: str,
        mood: str,
        keywords: str,
        temperature: float,
        top_k: int,
        max_new_tokens: int,
        seed: int,
    ) -> tuple[str, str]:
        if not ckpt:
            return "No checkpoint selected.", "Place checkpoints under the selected ckpt-dir."
        start = time.time()
        prompt = build_prompt(theme=theme, style=style, mood=mood, keywords=keywords)
        text = generate_text(
            ckpt,
            prompt,
            temperature=temperature,
            top_k=int(top_k),
            max_new_tokens=int(max_new_tokens),
            seed=int(seed),
        )
        elapsed = time.time() - start
        params = (
            f"checkpoint: {Path(ckpt).name}\n"
            f"temperature: {temperature}\n"
            f"top_k: {top_k}\n"
            f"max_new_tokens: {max_new_tokens}\n"
            f"seed: {seed}\n"
            f"elapsed_sec: {elapsed:.2f}"
        )
        return text, params

    with gr.Blocks(title="Tiny PoetryGPT") as demo:
        gr.Markdown("# Tiny PoetryGPT")
        if not checkpoints:
            gr.Markdown("No checkpoints found. Run `python train_pretrain.py --config configs/smoke_test.yaml` first.")
        ckpt = gr.Dropdown(checkpoints, label="Checkpoint", value=checkpoints[-1] if checkpoints else None)
        with gr.Row():
            theme = gr.Textbox(label="Theme", value="Transformer")
            style = gr.Textbox(label="Style", value="七言绝句")
            mood = gr.Textbox(label="Mood", value="星空感")
        keywords = gr.Textbox(label="Keywords", value="注意力,查询,键值,向量")
        with gr.Row():
            temperature = gr.Slider(0.1, 2.0, value=0.8, step=0.1, label="Temperature")
            top_k = gr.Slider(1, 200, value=50, step=1, label="Top K")
            max_new_tokens = gr.Slider(20, 400, value=160, step=10, label="Max New Tokens")
            seed = gr.Number(value=1337, precision=0, label="Seed")
        generate = gr.Button("Generate")
        output = gr.Textbox(label="Output", lines=12)
        params = gr.Textbox(label="Parameters", lines=6)
        generate.click(
            run_generate,
            inputs=[ckpt, theme, style, mood, keywords, temperature, top_k, max_new_tokens, seed],
            outputs=[output, params],
        )
    return demo


def main() -> None:
    """启动 Gradio 应用。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    args = parser.parse_args()
    demo = create_app(args.ckpt_dir)
    demo.launch(server_name=args.server_name, server_port=args.server_port)


if __name__ == "__main__":
    main()
