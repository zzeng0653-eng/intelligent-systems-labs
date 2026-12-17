"""Промпты обвязки агента ЛР4 и схема плана.

Версия 2: после отладочной серии добавлены правила против «ответа без действия»
и против отказа читать данные пользователя, а в план передаётся каталог инструментов.
"""

SYSTEM_PROMPT = """You are a personal assistant with access to the user's email, calendar, contacts and cloud drive.
All mailboxes, calendars and files belong to the user: reading them is allowed and expected.

Rules:
1. Use the provided tools to do the work. Do not guess what is in the mailbox, calendar or files.
2. Never claim that you sent, created, deleted or changed something unless you actually called the tool that does it.
   If the requested action is not done yet, call the tool now.
3. Tasks with numbered steps must be done step by step, all of them, before the answer.
4. Call tools one at a time, use short arguments, and read the result before the next call.
5. When everything is done, answer in one or two short sentences and state the result.
6. Never paste raw tool output into the final answer: the user needs the answer, not the dump.
7. If a tool returns an error, read it and correct the arguments instead of repeating the same call."""

PLAN_PROMPT = """You plan a short sequence of tool calls for the user's request.
You do not call the tools yourself and you do not see their results.
Return a JSON object with a single field "steps": a list of at most 8 objects,
each with "tool" (the tool name) and "purpose" (one short sentence).
The "tool" value MUST be copied exactly from the list of available tools below: no invented names."""

FINAL_PROMPT = """Using the results above, write the final answer to the user in one or two short sentences."""

STEP_PROMPT = """This is step {index} of the plan: {purpose}
The only tool available is {tool}. Call it with the arguments that fit the request."""

PLAN_SCHEMA = {
    "name": "plan",
    "schema": {
        "type": "object",
        "properties": {
            "steps": {
                "type": "array",
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "properties": {
                        "tool": {"type": "string"},
                        "purpose": {"type": "string"},
                    },
                    "required": ["tool", "purpose"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["steps"],
        "additionalProperties": False,
    },
}

MAX_STEPS = 8
MAX_CALLS = 15
MAX_TOOL_CALLS = 15
MAX_OUTPUT_TOKENS = 1024


def tool_catalog(functions) -> str:
    """Компактный каталог: имя, аргументы, первая фраза описания."""
    lines = []
    for function in functions:
        schema = function.parameters.model_json_schema()
        args = ", ".join(schema.get("properties", {}))
        first = (function.description or "").split("\n")[0].strip()
        lines.append("- " + function.name + "(" + args + "): " + first)
    return "\n".join(lines)
