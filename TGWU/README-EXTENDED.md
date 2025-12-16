# Extended vLLM Deployment with Function Calling & Image Support

This is an extended version of the vLLM deployment that runs as Python code instead of using the pre-built Docker image. This allows for custom extensions including:

- 🔧 **Function Calling**: OpenAI-compatible function/tool calling
- 🖼️ **Image Understanding**: Automatic image-to-caption conversion for multimodal inputs
- 🚀 **Full API Compatibility**: Works with OpenAI client libraries
- 🎨 **Web UI**: Includes Open WebUI for easy interaction

## Architecture

```
┌─────────────────────┐
│   Open WebUI        │  (Port 3000)
│   (Frontend)        │
└──────────┬──────────┘
           │
           ↓
┌─────────────────────┐
│  vLLM Extended      │  (Port 8000)
│  Python Server      │
├─────────────────────┤
│ • Chat Completions  │
│ • Function Calling  │
│ • Image Captioning  │
└──────────┬──────────┘
           │
           ↓
┌─────────────────────┐
│   Your LLM Model    │
│   (GPU Accelerated) │
└─────────────────────┘
```

## Quick Start

### 1. Build and Start Services

```bash
# Build the custom image
docker-compose -f docker-compose-extended.yml build

# Start all services
docker-compose -f docker-compose-extended.yml up -d

# Check logs
docker-compose -f docker-compose-extended.yml logs -f vllm-extended
```

### 2. Access the Services

- **Web UI**: http://localhost:3000
- **API Endpoint**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

### 3. First Time Setup

1. Open http://localhost:3000
2. Create an admin account
3. The model should be automatically detected
4. Start chatting!

## Features

### Function Calling

The server supports OpenAI-compatible function calling. Define functions and the model will intelligently decide when to call them.

**Example with Python:**

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="my-local-vllm-key"
)

functions = [
    {
        "name": "get_weather",
        "description": "Get current weather",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City name"}
            },
            "required": ["location"]
        }
    }
]

response = client.chat.completions.create(
    model="m-i-v0.3-4bit-nf4-grc-v1.0",
    messages=[
        {"role": "user", "content": "What's the weather in Paris?"}
    ],
    functions=functions,
    function_call="auto"
)

print(response.choices[0].message)
```

### Image Understanding

Send images along with your messages and they'll be automatically converted to descriptive captions.

**Example with Python:**

```python
response = client.chat.completions.create(
    model="m-i-v0.3-4bit-nf4-grc-v1.0",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What do you see in this image?"},
                {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}}
            ]
        }
    ]
)
```

### Direct Image Captioning

```bash
curl -X POST http://localhost:8000/v1/images/caption \
  -F "file=@/path/to/image.jpg"
```

### Register Custom Functions

```bash
curl -X POST http://localhost:8000/v1/functions/register \
  -H "Content-Type: application/json" \
  -d '{
    "name": "custom_function",
    "description": "Does something useful",
    "parameters": {
      "type": "object",
      "properties": {
        "param1": {"type": "string"}
      }
    }
  }'
```

## Configuration

### Environment Variables

Edit `docker-compose-extended.yml` to configure:

| Variable | Description | Default |
|----------|-------------|---------|
| `MODEL_PATH` | Path to model inside container | `/models/m-i-v0.3-4bit-nf4-grc-v1.0` |
| `OPENAI_API_KEY` | API key for authentication | `my-local-vllm-key` |
| `IMAGE_CAPTION_MODEL` | HuggingFace model for captioning | `microsoft/Florence-2-base` |
| `ENABLE_FUNCTION_CALLING` | Enable function calling | `true` |
| `ENABLE_IMAGE_CAPTIONING` | Enable image understanding | `true` |

### Image Captioning Models

You can use different models for image captioning:

- `microsoft/Florence-2-base` (default) - Good balance of quality and speed
- `microsoft/Florence-2-large` - Better quality, slower
- `Salesforce/blip-image-captioning-base` - Lighter weight alternative

Change in `docker-compose-extended.yml`:
```yaml
- IMAGE_CAPTION_MODEL=Salesforce/blip-image-captioning-base
```

## Development Mode

For development, the source code is mounted as volumes. Edit the Python files and restart the service:

```bash
docker-compose -f docker-compose-extended.yml restart vllm-extended
```

To disable volume mounting for production, comment out these lines in `docker-compose-extended.yml`:
```yaml
# - ./vllm_server.py:/app/vllm_server.py
# - ./function_calling.py:/app/function_calling.py
# - ./image_caption.py:/app/image_caption.py
```

## File Structure

```
TGWU/
├── docker-compose.yml              # Original deployment
├── docker-compose-extended.yml     # Extended deployment
├── Dockerfile                      # Custom image definition
├── requirements.txt                # Python dependencies
├── vllm_server.py                  # Main server code
├── function_calling.py             # Function calling handler
├── image_caption.py                # Image captioning adapter
└── README-EXTENDED.md              # This file
```

## Extending Functionality

### Adding New Functions

Edit `function_calling.py` and add to `EXAMPLE_FUNCTIONS`:

```python
{
    "name": "my_custom_function",
    "description": "What it does",
    "parameters": {
        "type": "object",
        "properties": {
            "arg1": {"type": "string", "description": "Argument description"}
        },
        "required": ["arg1"]
    }
}
```

### Custom Processing

Edit `vllm_server.py` to add custom message processing, logging, or other features.

### Adding New Endpoints

Add new FastAPI endpoints to `vllm_server.py`:

```python
@app.post("/v1/custom/endpoint")
async def custom_endpoint(data: Dict[str, Any]):
    # Your custom logic
    return {"result": "success"}
```

## Troubleshooting

### Model not loading
- Check model path: `docker-compose -f docker-compose-extended.yml logs vllm-extended`
- Ensure model files exist in `../models/m-i-v0.3-4bit-nf4-grc-v1.0/`

### Out of memory
- Reduce `gpu-memory-utilization` in `vllm_server.py`
- Reduce `max-model-len` and `max_num_batched_tokens`

### Image captioning not working
- Check logs for model download progress
- Try lighter model: `Salesforce/blip-image-captioning-base`
- Disable feature: `ENABLE_IMAGE_CAPTIONING=false`

### Function calling issues
- Ensure functions are properly formatted (OpenAI schema)
- Check model supports instruction following
- Review logs for extraction errors

## Performance Tips

1. **GPU Memory**: Adjust `gpu-memory-utilization` based on your GPU
2. **Batch Size**: Increase `max_num_seqs` for better throughput (requires more memory)
3. **Context Length**: Reduce `max-model-len` if you don't need long contexts
4. **Image Model**: Use BLIP instead of Florence-2 for faster captioning

## Comparison with Original

| Feature | Original | Extended |
|---------|----------|----------|
| Deployment | Docker image | Custom Python |
| Function Calling | ❌ | ✅ |
| Image Understanding | ❌ | ✅ |
| Extensibility | Limited | Full control |
| Setup Complexity | Simple | Moderate |

## Migration from Original

To switch back to the original deployment:

```bash
# Stop extended version
docker-compose -f docker-compose-extended.yml down

# Start original version
docker-compose up -d
```

Both deployments share the same model cache and can coexist (use different ports).

## License

Same as the base vLLM project - Apache 2.0

## Support

For issues specific to this extended deployment, check:
1. Container logs: `docker-compose -f docker-compose-extended.yml logs`
2. Health endpoint: http://localhost:8000/health
3. API docs: http://localhost:8000/docs


