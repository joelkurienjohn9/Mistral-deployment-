"""
Image Caption Adapter for vLLM Server
Converts images to text descriptions using Florence-2 or similar models
"""
import base64
import io
from typing import Optional
from PIL import Image
import torch
from transformers import AutoProcessor, AutoModelForCausalLM
import aiofiles
import httpx
from urllib.parse import urlparse


class ImageCaptionAdapter:
    """Handles image-to-text conversion for multimodal support"""
    
    def __init__(self, model_name: str = "microsoft/Florence-2-base"):
        """
        Initialize the image captioning model
        
        Args:
            model_name: HuggingFace model to use for captioning
        """
        self.model_name = model_name
        self.model = None
        self.processor = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load model lazily on first use
        self._initialized = False
    
    def _ensure_initialized(self):
        """Lazy load the model"""
        if self._initialized:
            return
        
        print(f"🖼️  Loading image captioning model: {self.model_name}")
        try:
            self.processor = AutoProcessor.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            ).to(self.device)
            
            self._initialized = True
            print(f"✅ Image captioning model loaded on {self.device}")
        except Exception as e:
            print(f"⚠️  Failed to load captioning model: {e}")
            print("   Image captioning will return placeholder text")
            self._initialized = False
    
    async def caption_image(self, image_source: str) -> str:
        """
        Generate caption for an image from URL or base64 data
        
        Args:
            image_source: URL or base64-encoded image data
            
        Returns:
            Text caption describing the image
        """
        try:
            # Parse image source
            if image_source.startswith("data:image"):
                # Base64 encoded image
                image = self._decode_base64_image(image_source)
            elif image_source.startswith("http://") or image_source.startswith("https://"):
                # URL
                image = await self._download_image(image_source)
            else:
                # Assume file path
                image = Image.open(image_source)
            
            return await self._generate_caption(image)
            
        except Exception as e:
            print(f"⚠️  Error captioning image: {e}")
            return "[Image: Unable to process image]"
    
    async def caption_image_bytes(self, image_data: bytes) -> str:
        """
        Generate caption for image from bytes
        
        Args:
            image_data: Raw image bytes
            
        Returns:
            Text caption describing the image
        """
        try:
            image = Image.open(io.BytesIO(image_data))
            return await self._generate_caption(image)
        except Exception as e:
            print(f"⚠️  Error captioning image: {e}")
            return "[Image: Unable to process image]"
    
    def _decode_base64_image(self, data_url: str) -> Image.Image:
        """Decode base64 image data"""
        # Extract base64 data
        if "base64," in data_url:
            base64_data = data_url.split("base64,")[1]
        else:
            base64_data = data_url
        
        # Decode and open image
        image_data = base64.b64decode(base64_data)
        return Image.open(io.BytesIO(image_data))
    
    async def _download_image(self, url: str) -> Image.Image:
        """Download image from URL"""
        async with httpx.AsyncClient() as client:
            response = await client.get(url, timeout=10.0)
            response.raise_for_status()
            return Image.open(io.BytesIO(response.content))
    
    async def _generate_caption(self, image: Image.Image) -> str:
        """
        Generate caption for PIL image
        
        Args:
            image: PIL Image object
            
        Returns:
            Text caption
        """
        self._ensure_initialized()
        
        # If model failed to load, return placeholder
        if not self._initialized or self.model is None:
            return "[Image: Image captioning not available]"
        
        try:
            # Convert to RGB if needed
            if image.mode != "RGB":
                image = image.convert("RGB")
            
            # Prepare inputs
            task = "<CAPTION>"  # Florence-2 task for detailed captioning
            inputs = self.processor(
                text=task,
                images=image,
                return_tensors="pt"
            ).to(self.device)
            
            # Generate caption
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_length=512,
                    num_beams=3,
                    do_sample=False,
                )
            
            # Decode output
            generated_text = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )[0]
            
            # Clean up caption
            caption = self._clean_caption(generated_text)
            
            return caption
            
        except Exception as e:
            print(f"⚠️  Error generating caption: {e}")
            return "[Image: Unable to generate caption]"
    
    def _clean_caption(self, text: str) -> str:
        """Clean up generated caption text"""
        # Remove task prefix if present
        text = text.replace("<CAPTION>", "").strip()
        
        # Capitalize first letter
        if text:
            text = text[0].upper() + text[1:]
        
        # Ensure it ends with period
        if text and not text.endswith((".", "!", "?")):
            text += "."
        
        return text


# Simple fallback captioner using BLIP (lighter weight alternative)
class SimpleCaptionAdapter:
    """Lightweight captioning adapter using BLIP"""
    
    def __init__(self):
        self.model_name = "Salesforce/blip-image-captioning-base"
        self.model = None
        self.processor = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._initialized = False
    
    def _ensure_initialized(self):
        """Lazy load the model"""
        if self._initialized:
            return
        
        try:
            from transformers import BlipProcessor, BlipForConditionalGeneration
            
            print(f"🖼️  Loading BLIP captioning model")
            self.processor = BlipProcessor.from_pretrained(self.model_name)
            self.model = BlipForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            ).to(self.device)
            
            self._initialized = True
            print(f"✅ BLIP model loaded on {self.device}")
        except Exception as e:
            print(f"⚠️  Failed to load BLIP model: {e}")
            self._initialized = False
    
    async def caption_image(self, image_source: str) -> str:
        """Generate caption (compatible with ImageCaptionAdapter)"""
        self._ensure_initialized()
        
        if not self._initialized:
            return "[Image: Image captioning not available]"
        
        try:
            # Load image (simplified for example)
            if image_source.startswith("http"):
                async with httpx.AsyncClient() as client:
                    response = await client.get(image_source, timeout=10.0)
                    image = Image.open(io.BytesIO(response.content))
            else:
                image = Image.open(image_source)
            
            if image.mode != "RGB":
                image = image.convert("RGB")
            
            # Generate caption
            inputs = self.processor(image, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                out = self.model.generate(**inputs, max_length=100)
            
            caption = self.processor.decode(out[0], skip_special_tokens=True)
            
            return caption.capitalize() + "."
            
        except Exception as e:
            print(f"⚠️  Error with BLIP captioning: {e}")
            return "[Image: Unable to generate caption]"


if __name__ == "__main__":
    # Test the adapter
    import asyncio
    
    async def test():
        adapter = ImageCaptionAdapter()
        
        # Test with a sample image URL
        test_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/1200px-Cat03.jpg"
        
        print("Testing image captioning...")
        caption = await adapter.caption_image(test_url)
        print(f"Caption: {caption}")
    
    asyncio.run(test())

