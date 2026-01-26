from llama_cpp import Llama
import os

model_path = r"c:\Users\yassi\Downloads\ERP-ChatBot-main (1)\ERP-ChatBot-main\rag_app\rag_files\mistral-7b-instruct-v0.2.Q4_K_M.gguf"

print(f"Testing model at: {model_path}")
print(f"File exists: {os.path.exists(model_path)}")
print(f"File size: {os.path.getsize(model_path)}")

try:
    print("Attempting to load Llama...")
    llm = Llama(
        model_path=model_path,
        n_ctx=2048, # Reduced from 4096
        n_batch=512, # Reduced from 1024
        f16_kv=False, # Save RAM
        use_mlock=False,
        verbose=True
    )
    print("SUCCESS: Model loaded!")
except Exception as e:
    print(f"FAILURE: {e}")
    import traceback
    traceback.print_exc()
