from __future__ import annotations

"""Gradio UI for uploading images and displaying prediction results."""

import mimetypes
import os

import gradio as gr
import requests


API_URL = os.getenv("FLOWER_API_URL", "http://127.0.0.1:8000")


def predict(image_path: str):
    """Call backend API with uploaded image and format response text."""
    if not image_path:
        return "请先上传图片。"

    mime_type, _ = mimetypes.guess_type(image_path)
    if not mime_type:
        mime_type = "image/jpeg"

    with open(image_path, "rb") as f:
        files = {"file": (os.path.basename(image_path), f, mime_type)}
        resp = requests.post(f"{API_URL}/predict", files=files, timeout=30)

    if resp.status_code != 200:
        return f"请求失败: {resp.status_code} - {resp.text}"

    data = resp.json()
    is_confident = data.get("is_confident", True)
    threshold = data.get("threshold", 0.45)
    lines = [
        f"预测类别(中文): {data.get('predicted_display_name_zh', data.get('predicted_display_name', data['predicted_class']))}",
        f"预测类别(英文): {data.get('predicted_display_name', data['predicted_class'])}",
        f"类别编号: {data['predicted_class']}",
        f"置信度: {data['confidence']:.4f}",
        f"是否通过阈值: {'是' if is_confident else '否'} (threshold={threshold:.2f})",
        "",
        "TopK:",
    ]
    for item in data["topk"]:
        lines.append(
            f"- {item.get('display_name_zh', item.get('display_name', item['class_name']))} / "
            f"{item.get('display_name', item['class_name'])} ({item['class_name']}): {item['score']:.4f}"
        )
    return "\n".join(lines)


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="filepath", label="上传花卉图片"),
    outputs=gr.Textbox(label="识别结果"),
    title="花识别演示",
    description=f"后端 API: {API_URL}",
)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
