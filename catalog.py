"""Validate the bounded tool language before a dry-run is produced."""

import json
import re
from pathlib import Path


def load_tools(path=None):
    tools = json.loads(Path(path or Path(__file__).with_name("tools.json")).read_text())
    if not isinstance(tools, list) or not 1 <= len(tools) <= 10:
        raise ValueError("Provide one to ten tools")
    names = set()
    for tool in tools:
        if not isinstance(tool, dict) or set(tool) != {"name", "description", "parameters"}:
            raise ValueError("Invalid tool definition")
        name = tool["name"]
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", name) or name in names:
            raise ValueError("Invalid or duplicate tool name")
        names.add(name)
        if not isinstance(tool["description"], str) or not tool["description"].strip():
            raise ValueError("Tool description is required")
        schema = tool["parameters"]
        if not isinstance(schema, dict) or schema.get("type") != "object":
            raise ValueError("Parameters must be an object schema")
        if set(schema) - {"type", "properties", "required", "additionalProperties"}:
            raise ValueError("Unsupported parameter schema keyword")
        props = schema.get("properties")
        if not isinstance(props, dict) or schema.get("additionalProperties") is not False:
            raise ValueError("Parameters require properties and additionalProperties=false")
        required = schema.get("required", [])
        if not isinstance(required, list) or any(not isinstance(k, str) or k not in props for k in required) or len(set(required)) != len(required):
            raise ValueError("Invalid required fields")
        for spec in props.values():
            if not isinstance(spec, dict) or not isinstance(spec.get("type"), str) or spec["type"] not in {"string", "integer", "boolean"}:
                raise ValueError("Only scalar parameter schemas are supported")
            if set(spec) - {"type", "enum", "minimum", "maximum"}:
                raise ValueError("Unsupported scalar schema keyword")
            for bound in ("minimum", "maximum"):
                if bound in spec and (spec["type"] != "integer" or type(spec[bound]) is not int):
                    raise ValueError("Integer bounds required")
            if "minimum" in spec and "maximum" in spec and spec["minimum"] > spec["maximum"]:
                raise ValueError("Reversed bounds")
            if "enum" in spec:
                if not isinstance(spec["enum"], list) or not spec["enum"]:
                    raise ValueError("Enum requires values")
                for value in spec["enum"]:
                    validate_value(value, {k: v for k, v in spec.items() if k != "enum"})
    return tools


def validate_value(value, spec):
    expected = {"string": str, "integer": int, "boolean": bool}[spec["type"]]
    if type(value) is not expected:
        raise ValueError(f"Expected {spec['type']}")
    if isinstance(value, str) and (not value.strip() or len(value) > 500):
        raise ValueError("Text must contain 1–500 characters")
    if "enum" in spec and not any(type(value) is type(item) and value == item for item in spec["enum"]):
        raise ValueError("Value is outside the allowed enum")
    if "minimum" in spec and value < spec["minimum"]:
        raise ValueError("Value is below minimum")
    if "maximum" in spec and value > spec["maximum"]:
        raise ValueError("Value is above maximum")


def validate_calls(calls, tools):
    if not isinstance(calls, list) or len(calls) > 10:
        raise ValueError("Expected at most ten calls")
    catalog = {tool["name"]: tool for tool in tools}
    for call in calls:
        if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
            raise ValueError("Call requires exactly name and arguments")
        if not isinstance(call["name"], str) or call["name"] not in catalog:
            raise ValueError("Unknown tool")
        args = call["arguments"]
        schema = catalog[call["name"]]["parameters"]
        if not isinstance(args, dict) or set(args) - set(schema["properties"]):
            raise ValueError("Unknown arguments")
        if any(key not in args for key in schema.get("required", [])):
            raise ValueError("Missing required arguments")
        for key, value in args.items():
            validate_value(value, schema["properties"][key])
    return calls


def dry_run(calls, tools):
    validate_calls(calls, tools)
    return [{"tool": call["name"], "arguments": call["arguments"],
             "status": "no action requested" if call["name"] == "no_action" else "dry run only",
             "executed": False} for call in calls]
