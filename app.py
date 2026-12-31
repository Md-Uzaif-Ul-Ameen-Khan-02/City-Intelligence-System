"""Web front end for Agents.py. Agents.py itself is not modified."""
import ast
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

BASE = Path(__file__).parent


def load_agent():
    """Run Agents.py without its terminal parts (banner and input loop)."""
    path = BASE / "Agents.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [
        node for node in tree.body
        if not isinstance(node, ast.While)
        and not (isinstance(node, ast.Expr)
                 and isinstance(node.value, ast.Call)
                 and getattr(node.value.func, "id", "") == "print")
    ]
    namespace = {"__name__": "agent_core", "__file__": str(path)}
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace


agent = load_agent()
HumanMessage, ToolMessage = agent["HumanMessage"], agent["ToolMessage"]

app = FastAPI(title="City Intelligence System")
sessions = {}
MAX_SESSIONS = 200


class Message(BaseModel):
    session: str
    text: str


class Decision(BaseModel):
    session: str
    call_id: str
    approve: bool


def get_session(key):
    if key not in sessions and len(sessions) >= MAX_SESSIONS:
        sessions.pop(next(iter(sessions)))
    return sessions.setdefault(
        key, {"messages": [], "pending": [], "mark": 0, "lock": threading.Lock()}
    )


def text_of(content):
    if isinstance(content, str):
        return content
    return "".join(
        b if isinstance(b, str) else b.get("text", "") if b.get("type") == "text" else ""
        for b in content
    )


def approval(s):
    call = s["pending"][0]
    return {"type": "approval", "call_id": call["id"],
            "tool": call["name"], "args": call["args"]}


def think(s):
    result = agent["llm_with_tool"].invoke(s["messages"])
    s["messages"].append(result)
    if result.tool_calls:
        s["pending"] = list(result.tool_calls)
        return approval(s)
    return {"type": "report", "text": text_of(result.content)}


def fail(s, error):
    # Drop the unfinished turn so the conversation stays usable
    del s["messages"][s["mark"]:]
    s["pending"] = []
    print(f"[ERROR] {error}")
    raise HTTPException(502, "The agent could not finish this request. Please send it again.")


@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html")


@app.post("/api/message")
def message(body: Message):
    text = body.text.strip()
    if not text:
        raise HTTPException(400, "Type a question first.")
    s = get_session(body.session)
    with s["lock"]:
        if s["pending"]:
            raise HTTPException(409, "Answer the pending approval first.")
        s["mark"] = len(s["messages"])
        s["messages"].append(HumanMessage(content=text))
        try:
            return think(s)
        except Exception as e:
            fail(s, e)


@app.post("/api/decision")
def decision(body: Decision):
    s = get_session(body.session)
    with s["lock"]:
        if not s["pending"] or s["pending"][0]["id"] != body.call_id:
            raise HTTPException(409, "This request has expired. Start a new conversation.")
        call = s["pending"].pop(0)
        try:
            if body.approve:
                result = agent["tools"][call["name"]].invoke(call["args"])
            else:
                result = {"error": f"User denied execution of {call['name']}."}
            s["messages"].append(
                ToolMessage(content=str(result), tool_call_id=call["id"]))
            return approval(s) if s["pending"] else think(s)
        except Exception as e:
            fail(s, e)