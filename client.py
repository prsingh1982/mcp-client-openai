import asyncio
import sys
import logging
import json
import os
import re

from typing import Optional
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.sse import sse_client

#from anthropic import Anthropic
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/mcp_client.log"),
        logging.StreamHandler()
    ]
)


class MCPClient:
    def __init__(self):
        self.session: Optional[ClientSession] = None
        self.exit_stack = AsyncExitStack()
        #self.anthropic = Anthropic()
        self.openai = AsyncOpenAI(api_key=os.environ['LLM_TOKEN'], base_url=os.environ['LLM_ENDPOINT'])
        logger.info(f"Initialized MCPClient with OpenAI as the LLM provider")

    async def connect_to_sse_server(self, server_url: str):
        """Connect to an SSE MCP Server"""
        logger.debug(f"Connecting to SSE MCP Server at {server_url}")

        self._streams_context = sse_client(url=server_url)
        streams = await self._streams_context.__aenter__()

        self._session_context = ClientSession(*streams)
        self.session = await self._session_context.__aenter__()

        # Initialize
        await self.session.initialize()

        # List available tools
        response = await self.session.list_tools()
        tools = response.tools
        logger.info(f"Connected to SSE MCP Server at {server_url}. Available tools: {[tool.name for tool in tools]}")

    
    async def connect_to_stdio_server(self, server_script_path: str):
        """Connect to a stdio MCP Server."""
        is_python = False
        is_javascript = False
        command = None
        args = [server_script_path]

        # Determine if the server is a file path or npm package
        if server_script_path.startswith("@") or "\\" not in server_script_path:
            # Assume it is an npm package
            is_javascript = True
            command = "npx"
        else:
            # It is a file path
            is_python = server_script_path.endswith(".py")
            is_javascript = server_script_path.endswith(".js")
            if not (is_python or is_javascript):
                raise ValueError("Server script must be a .py or .js file, or a npm package")
            
            command = "python" if is_python else "node"

        server_params = StdioServerParameters(
            command = command,
            args = args,
            env = None
        )

        logger.debug(f"Connecting to stdio MCP server with command: {command} and args: {args}")

        # Start the Server
        stdio_transport = await self.exit_stack.enter_async_context(stdio_client(server_params))
        self.stdio, self.writer = stdio_transport
        self.session = await self.exit_stack.enter_async_context(ClientSession(self.stdio, self.writer)) 

        await self.session.initialize()

        # List available Tools
        response = await self.session.list_tools()
        tools = response.tools
        logger.info(f"Connected to MCP Servber. Available tools: {[tool.name for tool in tools]}")
    

    async def connect_to_server(self, server_path_or_url: str):
        """Connect to an MCP server (either stdio or SSE).."""

        # Check if input is a URL (for SSE server)
        url_pattern = re.compile(r'^https?://')

        if url_pattern.match(server_path_or_url):
            # It is a URL, connect to SSE server
            await self.connect_to_sse_server(server_path_or_url)
        else:
            # It is a script path, connect to stdio server
            await self.connect_to_stdio_server(server_path_or_url)

    async def process_query(self, query: str, previous_messages: list=None) -> tuple[str, list]:
        """Process a query using MCP server and available tools."""
        #model = "claude-3-5-sonnet-20241022"
        #model = "meta-llama/llama-3.3-70b-instruct:free"
        model = os.environ['LLM_MODEL']

        if not self.session:
            raise RuntimeError("Client session is not initialized")
        
        messages = []
        if previous_messages:
            messages.extend(previous_messages)
        
        messages.append(
            {
                "role":"user",
                "content":query
            }
        )

        response = await self.session.list_tools()
                
        available_tools = [{
            "name": tool.name,
            "description": tool.description,
            "input_schema": dict(tool.inputSchema) if tool.inputSchema else {}
        } for tool in response.tools]

        openai_tools = [{
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"]
            }
        } for tool in available_tools]

        # Initialize Claude API call
        logger.info(f"Sending query to {model}...")
        #response = self.anthropic.messages.create(
        #    model = model,
        #    messages = messages,
        #    tools = available_tools,
        #    max_tokens = 1000
        #)

        response = await self.openai.chat.completions.create(
            model=model,
            messages=messages,
            tools=openai_tools,
            tool_choice="auto",
            stream=False
        )

        # Process response and handle tool calls
        
        if response.choices is not None and response.choices[0].message is not None:
            response_message = response.choices[0].message
        else:
            response_message = ""
            

        final_text = []
        
        # Process tool calls if any
        if response_message.tool_calls:
            final_text.append(response_message.content or "")

            # Add the assistant''s response to messages
            messages.append({
                "role": "assistant",
                "content": response_message.content,
                "tool_calls": response_message.tool_calls
            }) 

            for tool_call in response_message.tool_calls:
                function_name = tool_call.function.name
                function_args = json.loads(tool_call.function.arguments)

                # Execute tool call
                logger.debug(f"Calling tool {function_name} with args {function_args}...")
                final_text.append(f"[Calling tool {function_name} with args {function_args}]")
                result = await self.session.call_tool(function_name, function_args)
                final_text.append(f"[tool results: {result}]")

                # Add tool result  to messages
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result.content
                })

            # Get the final response aafter tool calls
            logger.debug("Getting next response from OpenAI....")
            next_response = await self.openai.chat.completions.create(
                model=model,
                messages = messages,
                stream=False
            )

            logger.debug("Response from OpenAI:", next_response.choices[0].message)
            final_text.append(next_response.choices[0].message.content)
            messages.append({
                "role": "assistant",
                "content": next_response.choices[0].message.content
            })
        else:
            final_text.append(response_message.content)

        return "\n".join(final_text), messages

    async def chat_loop(self):
        """Run an interactive chat look with server"""
        previous_messages = []
        print("Type 'refresh' to clear conversation history.")
        print(f"Using {os.environ['LLM_MODEL']} as the LLM provider.")
        print("Type your query or 'quit' to exit.")

        while True:
            try:
                query = input("\nQuery: ").strip()
                if query.lower() == "quit":
                    break

                # Check if user wants to refresh conversation (history)
                if query.lower() == "refresh":
                    previous_messages = []
                    print("Conversation history cleared.")
                    continue
                
                response, previous_messages = await self.process_query(query, previous_messages=previous_messages)
                print("\nResponse:", response)
            except Exception as e:
                logger.exception("Error in chat loop")
                print("Error:", str(e))

    
    async def cleanup(self):
        """Clean up resources"""
        await self.exit_stack.aclose()
        if hasattr(self, '_session_context') and self._session_context:
            await self._session_context.__aexit__(None, None, None)
        if hasattr(self, '_streams_context') and self._streams_context:
            await self._streams_context.__aexit__(None, None, None)

async def main():
    if len(sys.argv)<2:
        print("Usage: python client.py <server_script_paath_or_url")
        print("Examples:")
        print(" - stdio MCP server (npm): python client.py @playwright/mcp@latest")
        print(" - stdio MCP server (python): python client.py ./weather.py")
        print(" - SSE MCP server: python client.py http://localhost:3000/mcp")
        sys.exit(1)

    client = MCPClient()
    try:
        await client.connect_to_server(sys.argv[1])
        await client.chat_loop()
    finally:
        await client.cleanup()
        print("\nMCP Client Closed!")

if __name__=="__main__":
    asyncio.run(main())
