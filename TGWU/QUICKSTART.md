# Quick Start Guide - Extended vLLM Server

## What's New?

This Python-based deployment adds:
- ✅ **Function Calling**: Call external tools/functions from your LLM
- ✅ **Image Understanding**: Automatically caption images in conversations
- ✅ **Full Customization**: Extend with your own Python code

## Setup (3 Steps)

### 1. Start the Server

**Windows:**
```powershell
cd D:\code\sonono\m-based-deployment\TGWU
.\start.ps1
```

**Linux/Mac:**
```bash
cd D:\code\sonono\m-based-deployment\TGWU
chmod +x start.sh
./start.sh
```

**Manual:**
```bash
docker-compose -f docker-compose-extended.yml up -d
```

### 2. Wait for Initialization

The first startup takes 2-5 minutes to:
- Build the Docker image
- Download image captioning models
- Load your LLM

Check status:
```bash
docker-compose -f docker-compose-extended.yml logs -f vllm-extended
```

### 3. Access the UI

Open http://localhost:3000 in your browser.

## Using Function Calling

### Example 1: Weather Function

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="my-local-vllm-key"
)

response = client.chat.completions.create(
    model="m-i-v0.3-4bit-nf4-grc-v1.0",
    messages=[
        {"role": "user", "content": "What's the weather in Paris?"}
    ],
    functions=[{
        "name": "get_weather",
        "description": "Get current weather",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string"}
            },
            "required": ["location"]
        }
    }],
    function_call="auto"
)

# Model will return a function_call
print(response.choices[0].message)
```

### Example 2: Calculator Function

```python
functions = [{
    "name": "calculate",
    "description": "Perform mathematical calculations",
    "parameters": {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "Math expression like '2 + 2'"
            }
        },
        "required": ["expression"]
    }
}]

response = client.chat.completions.create(
    model="m-i-v0.3-4bit-nf4-grc-v1.0",
    messages=[
        {"role": "user", "content": "What's 25 * 4 + 10?"}
    ],
    functions=functions,
    function_call="auto"
)
```

## Using Image Understanding

### Example: Analyze an Image

```python
response = client.chat.completions.create(
    model="m-i-v0.3-4bit-nf4-grc-v1.0",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "What's in this image?"},
            {"type": "image_url", "image_url": {
                "url": "https://example.com/photo.jpg"
            }}
        ]
    }]
)

print(response.choices[0].message.content)
```

The image is automatically:
1. Downloaded by the server
2. Processed by Florence-2 vision model
3. Converted to a text caption
4. Added to the LLM's context

## Testing

Run the test suite:

```bash
cd D:\code\sonono\m-based-deployment\TGWU
python test_client.py
```

Or test individual features:

```python
# Test function calling
python -c "from test_client import test_function_calling; test_function_calling()"

# Test streaming
python -c "from test_client import test_streaming; test_streaming()"
```

## Configuration

Edit `docker-compose-extended.yml` to customize:

```yaml
environment:
  # Change the model
  - MODEL_PATH=/models/your-model-name
  
  # Use a lighter image captioning model
  - IMAGE_CAPTION_MODEL=Salesforce/blip-image-captioning-base
  
  # Adjust GPU memory
  - GPU_MEMORY_UTILIZATION=0.8
```

## Extending Functionality

### Add Your Own Functions

1. Edit `function_calling.py`:

```python
EXAMPLE_FUNCTIONS.append({
    "name": "search_database",
    "description": "Search your custom database",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string"}
        },
        "required": ["query"]
    }
})
```

2. Restart:
```bash
docker-compose -f docker-compose-extended.yml restart vllm-extended
```

### Add Custom Endpoints

Edit `vllm_server.py`:

```python
@app.post("/v1/custom/action")
async def custom_action(data: dict):
    # Your custom logic
    return {"result": "success"}
```

## Common Issues

### Port Already in Use
```bash
# Change ports in docker-compose-extended.yml
ports:
  - "8001:8000"  # Changed from 8000
```

### Out of Memory
```bash
# Reduce memory usage in docker-compose-extended.yml
- GPU_MEMORY_UTILIZATION=0.5  # Reduced from 0.62
- MAX_MODEL_LEN=1024          # Reduced from 2048
```

### Image Captioning Slow
```bash
# Use lighter model
- IMAGE_CAPTION_MODEL=Salesforce/blip-image-captioning-base
```

## Next Steps

1. ✅ **Deploy**: Follow this guide
2. 📚 **Learn**: Read `README-EXTENDED.md` for details
3. 🔧 **Customize**: Modify the Python files
4. 🚀 **Scale**: Add your own functions and features

## Getting Help

- View logs: `docker-compose -f docker-compose-extended.yml logs -f`
- Check health: http://localhost:8000/health
- API docs: http://localhost:8000/docs
- Test connection: `curl http://localhost:8000/v1/models`

## Stopping the Server

```bash
docker-compose -f docker-compose-extended.yml down
```

To stop and remove everything (including caches):
```bash
docker-compose -f docker-compose-extended.yml down -v
```

## Switching Back to Original

The original deployment is untouched:
```bash
docker-compose up -d  # Uses docker-compose.yml
```

Both can coexist on different ports!


