# main.py
from function_calling import run_function_call

if __name__ == "__main__":
    print("=== TinyLlama Function Calling ===")
    user_prompt = input("Ask something (e.g., 'What’s the weather in Dubai?' or 'What's the time in Asia/Dubai?'): ")
    run_function_call(user_prompt)
