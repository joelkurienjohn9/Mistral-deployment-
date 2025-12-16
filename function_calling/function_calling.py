import json
import re
import torch
from model_setup import load_model
from functions import get_weather, get_time

# ============================================================
# 🧩 Function Schema for the Model
# ============================================================
function_definitions = """
You are an assistant capable of calling two functions when needed:
1. get_weather(location: string)
2. get_time(timezone: string)

When you decide to call a function, respond ONLY in JSON like this:
{"name": "function_name", "arguments": {"key": "value"}}

### Instruction examples end here ###
Now respond ONLY to the next user query.
"""

# ============================================================
# 🚀 Function Calling Workflow
# ============================================================
def run_function_call(user_prompt: str):
    model, tokenizer = load_model()
    device = next(model.parameters()).device  # 🔹 detect model device

    # ✅ Add explicit marker separating instructions and query
    prompt = f"""{function_definitions}

User: {user_prompt}
Assistant (respond ONLY in valid JSON):
"""

    # Generate model response
    inputs = {k: v.to(device) for k, v in tokenizer(prompt, return_tensors="pt").items()}
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        temperature=0,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("\n🔹 Raw model output:\n", response)

    # ============================================================
    # 🧠 Extract and Parse JSON block safely
    # ============================================================
    try:
        # 🔹 Extract only the FIRST JSON block after 'Assistant:'
        match = re.search(r"\{.*\}", response, re.DOTALL)
        if not match:
            raise json.JSONDecodeError("No JSON found", response, 0)

        json_str = match.group(0)
        parsed = json.loads(json_str)

        fn_name = parsed.get("name", "").strip()
        args = parsed.get("arguments", {})

        # ========================================================
        # 🛠️ Function Dispatch
        # ========================================================
        if fn_name == "get_weather":
            result = get_weather(**args)
        elif fn_name == "get_time":
            result = get_time(**args)
        else:
            result = {"error": f"Unknown or unsupported function '{fn_name}'"}

        print("\n✅ Function called:", fn_name)
        print("📦 Result:", result)

        # ========================================================
        # 💬 Follow-up Natural Answer
        # ========================================================
        followup_prompt = (
            f"The function {fn_name} returned: {result}. "
            "Please answer the user naturally."
        )
        inputs = {k: v.to(device) for k, v in tokenizer(followup_prompt, return_tensors="pt").items()}
        outputs = model.generate(**inputs, max_new_tokens=200, temperature=0, do_sample=False)
        final_answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

        print("\n🤖 Assistant:", final_answer)

    except json.JSONDecodeError:
        print("\n⚠️ Model did not output valid JSON.")
    except Exception as e:
        print(f"\n❌ Error during function execution: {e}")
