import os
import subprocess
import sys
import threading
import time
import gradio as gr

try:
    import spaces
except ImportError:
    class _DummySpaces:
        @staticmethod
        def GPU(func=None, **_kwargs):
            return func if func is not None else (lambda f: f)
    spaces = _DummySpaces()


@spaces.GPU
def gpu_warmup():
    return "ZeroGPU ready"


def _run_fastapi():
    port = os.environ.get("PORT", "7860")
    subprocess.run(
        [sys.executable, "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", str(port)],
        check=True,
    )


if __name__ == "__main__":
    threading.Thread(target=_run_fastapi, daemon=True).start()
    time.sleep(2)
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7861"))
    with gr.Blocks(title="Pothole Corridor Audit Portal") as demo:
        gr.Markdown("### Pothole Corridor Audit Portal")
        gr.Markdown(f"FastAPI backend active on port `{os.environ.get('PORT', '7860')}`.")
        btn = gr.Button("Check GPU Readiness")
        out = gr.Textbox(label="Status")
        btn.click(gpu_warmup, outputs=out)
    demo.launch(server_name="0.0.0.0", server_port=port, share=False)
