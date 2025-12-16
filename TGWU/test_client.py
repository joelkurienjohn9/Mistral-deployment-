"""
Test client for Extended vLLM Server
Demonstrates function calling and image captioning features
"""
import os
from openai import OpenAI

# Initialize client
client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key=os.getenv("OPENAI_API_KEY", "my-local-vllm-key")
)


def test_basic_chat():
    """Test basic chat completion"""
    print("\n=== Test 1: Basic Chat ===")
    
    response = client.chat.completions.create(
        model="m-i-v0.3-4bit-nf4-grc-v1.0",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the capital of France?"}
        ],
        max_tokens=100
    )
    
    print(f"Response: {response.choices[0].message.content}")
    print(f"Tokens used: {response.usage.total_tokens}")


def test_function_calling():
    """Test function calling"""
    print("\n=== Test 2: Function Calling ===")
    
    functions = [
        {
            "name": "get_current_weather",
            "description": "Get the current weather in a given location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city and state, e.g. San Francisco, CA",
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "The temperature unit",
                    },
                },
                "required": ["location"],
            },
        }
    ]
    
    response = client.chat.completions.create(
        model="m-i-v0.3-4bit-nf4-grc-v1.0",
        messages=[
            {"role": "user", "content": "What's the weather like in Tokyo?"}
        ],
        functions=functions,
        function_call="auto",
        max_tokens=200
    )
    
    message = response.choices[0].message
    print(f"Response: {message}")
    
    if hasattr(message, 'function_call') and message.function_call:
        print(f"Function called: {message.function_call}")
    else:
        print(f"No function call, content: {message.content}")


def test_streaming():
    """Test streaming responses"""
    print("\n=== Test 3: Streaming ===")
    
    stream = client.chat.completions.create(
        model="m-i-v0.3-4bit-nf4-grc-v1.0",
        messages=[
            {"role": "user", "content": "Count from 1 to 5 slowly."}
        ],
        stream=True,
        max_tokens=100
    )
    
    print("Streaming response: ", end="", flush=True)
    for chunk in stream:
        if chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
    print()


def test_image_with_caption():
    """Test image understanding via caption"""
    print("\n=== Test 4: Image Understanding ===")
    
    # Example with image URL (will be captioned)
    response = client.chat.completions.create(
        model="m-i-v0.3-4bit-nf4-grc-v1.0",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe what you understand from this:"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/300px-Cat03.jpg"
                        }
                    }
                ]
            }
        ],
        max_tokens=200
    )
    
    print(f"Response: {response.choices[0].message.content}")


def test_multi_turn_conversation():
    """Test multi-turn conversation"""
    print("\n=== Test 5: Multi-turn Conversation ===")
    
    messages = [
        {"role": "system", "content": "You are a helpful math tutor."},
        {"role": "user", "content": "What is 5 + 3?"}
    ]
    
    # First turn
    response = client.chat.completions.create(
        model="m-i-v0.3-4bit-nf4-grc-v1.0",
        messages=messages,
        max_tokens=50
    )
    
    assistant_response = response.choices[0].message.content
    print(f"Assistant: {assistant_response}")
    
    # Add to conversation
    messages.append({"role": "assistant", "content": assistant_response})
    messages.append({"role": "user", "content": "Now multiply that by 2"})
    
    # Second turn
    response = client.chat.completions.create(
        model="m-i-v0.3-4bit-nf4-grc-v1.0",
        messages=messages,
        max_tokens=50
    )
    
    print(f"Assistant: {response.choices[0].message.content}")


def test_list_models():
    """Test listing available models"""
    print("\n=== Test 6: List Models ===")
    
    models = client.models.list()
    print("Available models:")
    for model in models.data:
        print(f"  - {model.id}")
        if hasattr(model, 'capabilities'):
            print(f"    Capabilities: {model.capabilities}")


def main():
    """Run all tests"""
    print("=" * 60)
    print("Extended vLLM Server Test Suite")
    print("=" * 60)
    
    try:
        test_list_models()
        test_basic_chat()
        test_streaming()
        test_multi_turn_conversation()
        test_function_calling()
        # test_image_with_caption()  # Uncomment if image captioning is enabled
        
        print("\n" + "=" * 60)
        print("✅ All tests completed!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()


