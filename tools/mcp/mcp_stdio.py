#!/usr/bin/env python3
"""Zero-dependency Python stdlib JSON-RPC 2.0 Stdio MCP Server Harness.

Implements the Model Context Protocol (MCP) over newline-delimited JSON-RPC 2.0
on stdin/stdout:
  - initialize (protocolVersion: "2024-11-05")
  - notifications/initialized
  - ping
  - tools/list
  - tools/call

Also supports immediate CLI invocation for local scripts and smoke tests:
  python3 <server>.py --list
  python3 <server>.py --call <tool_name> '<json_args>'
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import traceback
from dataclasses import dataclass
from typing import Any, Callable

PROTOCOL_VERSION = "2024-11-05"


@dataclass
class ToolDef:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]


class McpStdioServer:
    """Minimal, strict JSON-RPC 2.0 Stdio MCP server."""

    def __init__(self, name: str, version: str = "5.0.0", description: str = "") -> None:
        self.name = name
        self.version = version
        self.description = description
        self._tools: dict[str, ToolDef] = {}
        self._initialized = False

    def tool(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any] | None = None,
    ) -> Callable[[Callable[[dict[str, Any]], Any]], Callable[[dict[str, Any]], Any]]:
        """Decorator registering an MCP tool handler taking a dict of arguments."""
        schema = input_schema or {"type": "object", "properties": {}, "additionalProperties": False}

        def _decorator(fn: Callable[[dict[str, Any]], Any]) -> Callable[[dict[str, Any]], Any]:
            self._tools[name] = ToolDef(
                name=name,
                description=description,
                input_schema=schema,
                handler=fn,
            )
            return fn

        return _decorator

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "inputSchema": t.input_schema,
            }
            for t in self._tools.values()
        ]

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> tuple[Any, bool]:
        """Execute a registered tool while shielding stdout from stray prints."""
        if name not in self._tools:
            return {"error": f"Unknown tool: {name}", "available_tools": list(self._tools.keys())}, True
        args = arguments if isinstance(arguments, dict) else {}
        captured_out = io.StringIO()
        try:
            with contextlib.redirect_stdout(captured_out):
                result = self._tools[name].handler(args)
            return result, False
        except Exception as exc:
            err_payload = {
                "error": str(exc),
                "type": type(exc).__name__,
                "traceback": traceback.format_exc(),
            }
            stray = captured_out.getvalue().strip()
            if stray:
                err_payload["captured_stdout"] = stray[-2000:]
            return err_payload, True

    def _json_dumps(self, obj: Any) -> str:
        return json.dumps(obj, ensure_ascii=False, default=str)

    def _make_response(self, req_id: Any, result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _make_error(self, req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
        err: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            err["data"] = data
        return {"jsonrpc": "2.0", "id": req_id, "error": err}

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request/notification dict."""
        if not isinstance(msg, dict):
            return self._make_error(None, -32600, "Invalid Request: expected JSON object")

        method = msg.get("method")
        req_id = msg.get("id")
        is_notification = "id" not in msg
        params = msg.get("params")
        if params is None:
            params = {}

        if not isinstance(method, str):
            if is_notification:
                return None
            return self._make_error(req_id, -32600, "Invalid Request: missing string method")

        if method == "initialize":
            self._initialized = True
            return self._make_response(
                req_id,
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {"listChanged": False},
                    },
                    "serverInfo": {
                        "name": self.name,
                        "version": self.version,
                    },
                },
            )

        if method in ("notifications/initialized", "initialized"):
            self._initialized = True
            return None if is_notification else self._make_response(req_id, {})

        if method == "notifications/cancelled":
            return None

        if method == "ping":
            return None if is_notification else self._make_response(req_id, {})

        if method == "tools/list":
            return self._make_response(req_id, {"tools": self.list_tools()})

        if method == "tools/call":
            if not isinstance(params, dict):
                return self._make_error(req_id, -32602, "Invalid params: expected object")
            tool_name = params.get("name")
            if not isinstance(tool_name, str) or not tool_name:
                return self._make_error(req_id, -32602, "Invalid params: missing tool name")
            tool_args = params.get("arguments") or {}
            if not isinstance(tool_args, dict):
                return self._make_error(req_id, -32602, "Invalid params: arguments must be an object")

            result, is_error = self.call_tool(tool_name, tool_args)
            text = result if isinstance(result, str) else json.dumps(result, indent=2, ensure_ascii=False, default=str)
            return self._make_response(
                req_id,
                {
                    "content": [{"type": "text", "text": text}],
                    "isError": is_error,
                },
            )

        if is_notification:
            return None
        return self._make_error(req_id, -32601, f"Method not found: {method}")

    def run_stdio(self) -> None:
        """Main newline-delimited JSON-RPC 2.0 stdin/stdout loop."""
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                resp = self._make_error(None, -32700, f"Parse error: {exc}")
                sys.stdout.write(self._json_dumps(resp) + "\n")
                sys.stdout.flush()
                continue

            resp = self.handle_message(msg)
            if resp is not None:
                sys.stdout.write(self._json_dumps(resp) + "\n")
                sys.stdout.flush()

    def run_cli(self, argv: list[str] | None = None) -> int:
        """Dispatch CLI flags (--list, --call <tool> '<json>') or enter Stdio MCP mode."""
        args = list(sys.argv[1:] if argv is None else argv)
        if not args:
            self.run_stdio()
            return 0

        if args[0] in ("--list", "-l"):
            print(json.dumps({"server": self.name, "version": self.version, "tools": self.list_tools()}, indent=2))
            return 0

        if args[0] == "--call":
            if len(args) < 2:
                sys.stderr.write("Usage: --call <tool_name> ['<json_args>']\n")
                return 2
            tool_name = args[1]
            raw_json = args[2] if len(args) >= 3 else "{}"
            try:
                tool_args = json.loads(raw_json)
            except json.JSONDecodeError as exc:
                sys.stderr.write(f"Invalid JSON arguments: {exc}\n")
                return 2
            if not isinstance(tool_args, dict):
                sys.stderr.write("Tool arguments must decode to a JSON object.\n")
                return 2
            result, is_error = self.call_tool(tool_name, tool_args)
            print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
            return 1 if is_error else 0

        if args[0] in ("--help", "-h"):
            print(
                f"{self.name} v{self.version} — MCP Stdio Server (protocol {PROTOCOL_VERSION})\n"
                f"Usage:\n"
                f"  <server>                        Run as JSON-RPC 2.0 Stdio MCP server\n"
                f"  <server> --list                 Print available tool schemas as JSON\n"
                f"  <server> --call <tool> '<json>' Invoke a tool directly from the CLI\n"
            )
            return 0

        sys.stderr.write(f"Unknown argument: {args[0]} (try --help, --list, or --call)\n")
        return 2
