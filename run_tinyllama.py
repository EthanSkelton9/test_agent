import os
os.environ["GGML_METAL_LOG_LEVEL"] = "0" # 11/1/25 ggml logs were clutering up llm run
GGML = os.getenv("GGML_METAL_LOG_LEVEL")
print(f"Log level is {GGML}")

from llama_cpp import Llama

# Path to model file
model_path = "../tinyllama_local/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"

# Initialize the model
llm = Llama(
    model_path=model_path,
    n_ctx=2048,        # maximum context window (adjustable)
    n_threads=4,       # number of CPU threads for inference
    verbose=False,
    # n_gpu_layers=0   # uncomment or set >0 if you have GPU offload
)

# Example prompt (single turn)
prompt = (
    "<|system|>\nYou are a helpful assistant.\n</s>\n"
    "<|user|>\nWhat is the capital of France?\n</s>\n"
    "<|assistant|>"
)

# Call the model to get a completion
output = llm(prompt, max_tokens=100, stop=["</s>"])
# Extract the generated text
text = output["choices"][0]["text"].strip()
print(text)
