import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gradio as gr
from rag_engine import process_and_answer

uploaded_file_path = None


def handle_upload(file):
    global uploaded_file_path
    if file is None:
        uploaded_file_path = None
        return "❌ No file uploaded."
    uploaded_file_path = file
    filename = os.path.basename(file)
    return f"✅ Uploaded: {filename}"


def ask(question):
    global uploaded_file_path
    if not uploaded_file_path:
        return "⚠️ Please upload a document first."
    if not question or not question.strip():
        return "⚠️ Please enter a question."
    try:
        result = process_and_answer(uploaded_file_path, question.strip())
        return str(result)
    except Exception as e:
        return f"❌ Error: {str(e)}"


with gr.Blocks(title="AI Knowledge Assistant") as demo:
    gr.Markdown("# 🤖 AI Knowledge Assistant")
    gr.Markdown("Upload a **PDF or TXT** file, then ask questions about its content.")

    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(
                label="📄 Upload Document",
                file_types=[".pdf", ".txt"],
                type="filepath"
            )
            upload_status = gr.Textbox(
                label="Upload Status",
                interactive=False
            )

        with gr.Column(scale=2):
            question = gr.Textbox(
                label="Your Question",
                placeholder="Ask something about the document...",
                lines=3
            )
            ask_btn = gr.Button("🔍 Ask", variant="primary")
            answer = gr.Textbox(
                label="Answer",
                interactive=False,
                lines=10
            )

    file_input.change(
        fn=handle_upload,
        inputs=file_input,
        outputs=upload_status
    )

    ask_btn.click(
        fn=ask,
        inputs=question,
        outputs=answer
    )

    question.submit(
        fn=ask,
        inputs=question,
        outputs=answer
    )

if __name__ == "__main__":
    demo.launch(share=True)