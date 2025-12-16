"""
Extended vLLM Server with Function Calling and Image-to-Caption Support
"""
import os
import json
import asyncio
from typing import List, Dict, Any, Optional, AsyncGenerator
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
import uvicorn
from vllm import AsyncLLMEngine, SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    UsageInfo,
    ChatCompletionResponseStreamChoice,
    DeltaMessage,
)
import time
import uuid
from datetime import datetime

from image_caption import ImageCaptionAdapter
from function_calling import FunctionCallHandler

# Global engine instance
engine: Optional[AsyncLLMEngine] = None
image_adapter: Optional[ImageCaptionAdapter] = None
function_handler: Optional[FunctionCallHandler] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown"""
    # Startup
    await initialize_engine()
    yield
    # Shutdown (cleanup if needed)
    pass


app = FastAPI(title="Extended vLLM Server", lifespan=lifespan)


class ExtendedChatCompletionRequest(BaseModel):
    """Extended chat completion request with function calling support"""
    model: str
    messages: List[Dict[str, Any]]
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9
    top_k: Optional[int] = 50
    max_tokens: Optional[int] = 512
    stream: Optional[bool] = False
    functions: Optional[List[Dict[str, Any]]] = None
    function_call: Optional[str] = None  # "auto", "none", or specific function name
    

async def initialize_engine():
    """Initialize the vLLM engine with model parameters"""
    global engine, image_adapter, function_handler
    
    # Get configuration from environment
    model_path = os.getenv("MODEL_PATH", "/models/m-i-v0.3-4bit-nf4-grc-v1.0")
    
    # Setup engine arguments (matching working docker-compose config)
    engine_args = AsyncEngineArgs(
        model=model_path,
        quantization="bitsandbytes",
        load_format="bitsandbytes",  # Required for bitsandbytes quantization
        dtype="float16",
        gpu_memory_utilization=0.62,  # Match docker-compose working config
        max_model_len=2048,  # Match docker-compose working config
        max_num_batched_tokens=2048,  # Match docker-compose working config
        max_num_seqs=1,
        kv_cache_dtype="auto",
        enable_prefix_caching=False,
        enforce_eager=True,
        kv_cache_memory_bytes=268435456,  # 256MB - Match docker-compose working config
    )
    
    # Initialize engine
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    
    # Initialize adapters
    image_adapter = ImageCaptionAdapter()
    function_handler = FunctionCallHandler()
    
    print("✅ vLLM Engine initialized successfully")
    print(f"📦 Model: {model_path}")
    print(f"🖼️  Image Adapter: Ready")
    print(f"🔧 Function Calling: Ready")


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "engine_ready": engine is not None,
        "image_adapter_ready": image_adapter is not None,
        "function_handler_ready": function_handler is not None,
    }


@app.get("/v1/models")
async def list_models():
    """List available models (OpenAI-compatible)"""
    return {
        "object": "list",
        "data": [{
            "id": "m-i-v0.3-4bit-nf4-grc-v1.0",
            "object": "model",
            "created": int(time.time()),
            "owned_by": "local",
            "capabilities": {
                "function_calling": True,
                "image_understanding": True,
            }
        }]
    }


async def process_messages_with_images(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Process messages and convert images to captions"""
    processed_messages = []
    
    for msg in messages:
        content = msg.get("content", "")
        
        # Handle array content (with images)
        if isinstance(content, list):
            text_parts = []
            for part in content:
                if part.get("type") == "text":
                    text_parts.append(part.get("text", ""))
                elif part.get("type") == "image_url":
                    # Extract image and caption it
                    image_url = part.get("image_url", {}).get("url", "")
                    caption = await image_adapter.caption_image(image_url)
                    text_parts.append(f"[Image: {caption}]")
            
            processed_messages.append({
                "role": msg["role"],
                "content": " ".join(text_parts)
            })
        else:
            processed_messages.append(msg)
    
    return processed_messages


def format_prompt_with_functions(messages: List[Dict[str, Any]], functions: Optional[List[Dict[str, Any]]]) -> str:
    """Format prompt with function definitions if provided"""
    prompt_parts = []
    
    # Add function definitions at the start if available
    if functions:
        functions_text = function_handler.format_functions_for_prompt(functions)
        prompt_parts.append(functions_text)
    
    # Add conversation history
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        
        if role == "system":
            prompt_parts.append(f"System: {content}")
        elif role == "user":
            prompt_parts.append(f"User: {content}")
        elif role == "assistant":
            prompt_parts.append(f"Assistant: {content}")
        elif role == "function":
            func_name = msg.get("name", "unknown")
            prompt_parts.append(f"Function Result ({func_name}): {content}")
    
    # Add final prompt for assistant response
    prompt_parts.append("Assistant:")
    
    return "\n\n".join(prompt_parts)


@app.post("/v1/chat/completions")
async def create_chat_completion(request: ExtendedChatCompletionRequest):
    """Create chat completion with function calling support"""
    
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    
    try:
        # Process images in messages
        processed_messages = await process_messages_with_images(request.messages)
        
        # Format prompt
        prompt = format_prompt_with_functions(processed_messages, request.functions)
        
        # Setup sampling parameters
        sampling_params = SamplingParams(
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            max_tokens=request.max_tokens,
        )
        
        # Generate response
        request_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
        
        if request.stream:
            return StreamingResponse(
                stream_completion(request_id, prompt, sampling_params, request.model, request.functions),
                media_type="text/event-stream"
            )
        else:
            # Non-streaming response
            results = engine.generate(prompt, sampling_params, request_id)
            
            final_output = None
            async for result in results:
                final_output = result
            
            if final_output is None:
                raise HTTPException(status_code=500, detail="Generation failed")
            
            output_text = final_output.outputs[0].text
            
            # Check for function call in response
            function_call_data = None
            if request.functions and request.function_call != "none":
                function_call_data = function_handler.extract_function_call(output_text)
            
            # Build response
            message = {
                "role": "assistant",
                "content": output_text if not function_call_data else None,
            }
            
            if function_call_data:
                message["function_call"] = function_call_data
            
            response = ChatCompletionResponse(
                id=request_id,
                object="chat.completion",
                created=int(time.time()),
                model=request.model,
                choices=[
                    ChatCompletionResponseChoice(
                        index=0,
                        message=ChatMessage(**message),
                        finish_reason="function_call" if function_call_data else "stop",
                    )
                ],
                usage=UsageInfo(
                    prompt_tokens=len(prompt.split()),  # Approximate
                    completion_tokens=len(output_text.split()),  # Approximate
                    total_tokens=len(prompt.split()) + len(output_text.split()),
                ),
            )
            
            return response
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


async def stream_completion(
    request_id: str,
    prompt: str,
    sampling_params: SamplingParams,
    model: str,
    functions: Optional[List[Dict[str, Any]]]
):
    """Stream completion tokens"""
    results = engine.generate(prompt, sampling_params, request_id)
    
    # Send initial chunk
    chunk = {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": ""},
                "finish_reason": None,
            }
        ],
    }
    yield f"data: {json.dumps(chunk)}\n\n"
    
    # Stream tokens
    accumulated_text = ""
    async for result in results:
        if result.outputs:
            text = result.outputs[0].text
            new_text = text[len(accumulated_text):]
            accumulated_text = text
            
            if new_text:
                chunk = {
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": new_text},
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(chunk)}\n\n"
    
    # Check for function call
    function_call_data = None
    if functions:
        function_call_data = function_handler.extract_function_call(accumulated_text)
    
    # Send final chunk
    chunk = {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": "function_call" if function_call_data else "stop",
            }
        ],
    }
    
    if function_call_data:
        chunk["choices"][0]["delta"]["function_call"] = function_call_data
    
    yield f"data: {json.dumps(chunk)}\n\n"
    yield "data: [DONE]\n\n"


@app.post("/v1/images/caption")
async def caption_image(file: UploadFile = File(...)):
    """Caption an uploaded image"""
    try:
        # Read image file
        image_data = await file.read()
        
        # Generate caption
        caption = await image_adapter.caption_image_bytes(image_data)
        
        return {
            "caption": caption,
            "filename": file.filename,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/functions/register")
async def register_function(function_def: Dict[str, Any]):
    """Register a new function for function calling"""
    try:
        function_handler.register_function(function_def)
        return {"status": "success", "function": function_def["name"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/v1/functions/list")
async def list_functions():
    """List all registered functions"""
    return {
        "functions": function_handler.list_functions()
    }


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "0.0.0.0")
    
    print(f"🚀 Starting Extended vLLM Server on {host}:{port}")
    
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info",
    )


