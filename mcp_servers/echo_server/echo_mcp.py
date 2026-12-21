#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Echo MCP Server - Simple example server for testing MCP infrastructure.
"""
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp_server_base import MCPServerBase, TransportType, create_server, run_server


class EchoServer(MCPServerBase):
    """Simple echo server with basic tools."""
    
    async def register_tools(self):
        @self.tool("echo", "Echo back the input message", 
                   {"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]})
        async def echo(args):
            return f"Echo: {args.get('message', '')}"
        
        @self.tool("add", "Add two numbers",
                   {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]})
        async def add(args):
            return args["a"] + args["b"]
        
        @self.tool("multiply", "Multiply two numbers",
                   {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]})
        async def multiply(args):
            return args["a"] * args["b"]
    
    async def register_resources(self):
        @self.resource("echo://config", "config", "Server configuration", "application/json")
        async def config_resource(args):
            import json
            return json.dumps({"server": "echo_server", "version": "1.0.0"}, indent=2)
    
    async def register_prompts(self):
        @self.prompt("greeting", "Generate a greeting", [{"name": "name", "description": "Name to greet", "required": True}])
        async def greeting_prompt(args):
            name = args.get("name", "World")
            return f"Hello, {name}! Welcome to the echo server."


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", choices=["stdio", "http", "sse"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()
    
    server = EchoServer(
        name="echo-server",
        version="1.0.0",
        transport=TransportType(args.transport),
        host=args.host,
        port=args.port
    )
    
    import asyncio
    asyncio.run(run_server(server))