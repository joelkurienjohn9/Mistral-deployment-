"""
Function Calling Handler for vLLM Server
Implements OpenAI-compatible function calling
"""
import json
import re
from typing import List, Dict, Any, Optional


class FunctionCallHandler:
    """Handles function calling capabilities"""
    
    def __init__(self):
        self.registered_functions: Dict[str, Dict[str, Any]] = {}
    
    def register_function(self, function_def: Dict[str, Any]):
        """Register a function definition"""
        name = function_def.get("name")
        if not name:
            raise ValueError("Function must have a name")
        
        self.registered_functions[name] = function_def
        print(f"✅ Registered function: {name}")
    
    def list_functions(self) -> List[Dict[str, Any]]:
        """List all registered functions"""
        return list(self.registered_functions.values())
    
    def format_functions_for_prompt(self, functions: List[Dict[str, Any]]) -> str:
        """
        Format function definitions for the LLM prompt
        
        Converts OpenAI function format into a natural language description
        that the model can understand
        """
        if not functions:
            return ""
        
        prompt_parts = [
            "You have access to the following functions. Use them when appropriate:",
            ""
        ]
        
        for func in functions:
            name = func.get("name", "unknown")
            description = func.get("description", "No description")
            parameters = func.get("parameters", {})
            
            # Format function signature
            prompt_parts.append(f"Function: {name}")
            prompt_parts.append(f"Description: {description}")
            
            # Format parameters
            if parameters and parameters.get("properties"):
                prompt_parts.append("Parameters:")
                props = parameters.get("properties", {})
                required = parameters.get("required", [])
                
                for param_name, param_info in props.items():
                    param_type = param_info.get("type", "any")
                    param_desc = param_info.get("description", "")
                    is_required = "required" if param_name in required else "optional"
                    
                    prompt_parts.append(f"  - {param_name} ({param_type}, {is_required}): {param_desc}")
            
            prompt_parts.append("")
        
        prompt_parts.append(
            "To call a function, respond with a JSON object in this format:\n"
            '{"function_call": {"name": "function_name", "arguments": {"arg1": "value1"}}}\n'
        )
        
        return "\n".join(prompt_parts)
    
    def extract_function_call(self, text: str) -> Optional[Dict[str, Any]]:
        """
        Extract function call from model output
        
        Looks for JSON patterns that indicate a function call
        """
        # Try to find JSON object with function_call
        patterns = [
            r'\{[\s\S]*"function_call"[\s\S]*\}',  # {"function_call": {...}}
            r'\{[\s\S]*"name"[\s\S]*"arguments"[\s\S]*\}',  # Direct format
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                try:
                    json_str = match.group(0)
                    data = json.loads(json_str)
                    
                    # Handle different formats
                    if "function_call" in data:
                        return data["function_call"]
                    elif "name" in data and "arguments" in data:
                        return data
                except json.JSONDecodeError:
                    continue
        
        # Try alternative patterns (markdown code blocks)
        code_block_pattern = r'```(?:json)?\s*\n([\s\S]*?)\n```'
        match = re.search(code_block_pattern, text)
        if match:
            try:
                json_str = match.group(1)
                data = json.loads(json_str)
                
                if "function_call" in data:
                    return data["function_call"]
                elif "name" in data and "arguments" in data:
                    return data
            except json.JSONDecodeError:
                pass
        
        return None
    
    def validate_function_call(self, function_call: Dict[str, Any]) -> bool:
        """Validate a function call against registered functions"""
        name = function_call.get("name")
        
        if not name:
            return False
        
        if name not in self.registered_functions:
            return False
        
        # Validate arguments against schema
        func_def = self.registered_functions[name]
        required_params = func_def.get("parameters", {}).get("required", [])
        arguments = function_call.get("arguments", {})
        
        # Check all required parameters are present
        for param in required_params:
            if param not in arguments:
                return False
        
        return True
    
    def execute_function(self, function_call: Dict[str, Any]) -> Any:
        """
        Execute a function call
        
        Note: This is a placeholder. In production, you would implement
        actual function execution logic here, possibly with sandboxing
        """
        name = function_call.get("name")
        arguments = function_call.get("arguments", {})
        
        # For now, return a mock response
        return {
            "function": name,
            "result": f"Function {name} called with arguments: {arguments}",
            "status": "success"
        }


# Example function definitions for common use cases
EXAMPLE_FUNCTIONS = [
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
                    "description": "The unit for temperature",
                },
            },
            "required": ["location"],
        },
    },
    {
        "name": "search_documents",
        "description": "Search through documents or knowledge base",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of results to return",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "execute_code",
        "description": "Execute Python code in a sandboxed environment",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "The Python code to execute",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in seconds",
                },
            },
            "required": ["code"],
        },
    },
]


if __name__ == "__main__":
    # Test the function calling handler
    handler = FunctionCallHandler()
    
    # Register example functions
    for func in EXAMPLE_FUNCTIONS:
        handler.register_function(func)
    
    # Test formatting
    prompt = handler.format_functions_for_prompt(EXAMPLE_FUNCTIONS)
    print("=== Function Prompt ===")
    print(prompt)
    print()
    
    # Test extraction
    test_response = """
    Based on your request, I need to check the weather.
    {"function_call": {"name": "get_current_weather", "arguments": {"location": "San Francisco, CA", "unit": "celsius"}}}
    """
    
    function_call = handler.extract_function_call(test_response)
    print("=== Extracted Function Call ===")
    print(json.dumps(function_call, indent=2))
    print()
    
    # Test validation
    is_valid = handler.validate_function_call(function_call)
    print(f"Valid: {is_valid}")


