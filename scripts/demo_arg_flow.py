"""演示：工具参数错误从「模型原始输出」到「回填给模型的消息」的完整数据流转。

只做数据展示，不做断言。运行后把结果写进 demo_out.txt（UTF-8），避免控制台编码干扰。
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from my_agent.config.schema import Config  # noqa: E402
from my_agent.llm.tool_args import parse_tool_arguments  # noqa: E402
from my_agent.models.messages import Message, ToolCallRequest  # noqa: E402
from my_agent.models.tools import ToolContext, ToolInvocation  # noqa: E402
from my_agent.tools.fs_read import ReadTool  # noqa: E402
from my_agent.tools.registry import ToolRegistry  # noqa: E402

OUT: list[str] = []


def emit(line: str = "") -> None:
    """收集一行输出。

    Args:
        line: 文本。
    """
    OUT.append(line)


async def run_case(title: str, raw: str, *, workdir: Path, schema: dict) -> None:
    """跑一个案例并打印每一步的真实值。

    Args:
        title: 案例标题。
        raw: 模型给出的原始参数串。
        workdir: 工作目录。
        schema: Read 工具的 JSON Schema。
    """
    emit("=" * 78)
    emit(f"案例：{title}")
    emit("=" * 78)
    emit("① 模型原始输出 raw_arguments ：")
    emit(f"   {raw!r}")
    emit("")

    result = parse_tool_arguments(raw, schema=schema)
    emit("② parse_tool_arguments() 产出 ArgParseResult：")
    emit(f"   status   = {result.status.value}")
    emit(f"   repaired = {result.repaired}")
    emit(f"   arguments= {result.arguments!r}")
    emit(f"   error    = {result.error!r}")
    for note in result.notes:
        emit(f"   note     = {note}")
    emit("")

    call = ToolCallRequest(
        id="call_1",
        name="Read",
        arguments=result.arguments,
        raw_arguments=raw,
    )
    emit("③ 组装成 ToolCallRequest（进入 Query 的 tool_calls）：")
    emit(f"   id={call.id} name={call.name}")
    emit(f"   arguments    = {call.arguments!r}")
    emit(f"   raw_arguments= {call.raw_arguments!r}")
    emit("")

    inv = ToolInvocation(call_id=call.id, tool=call.name, arguments=dict(call.arguments),
                         spec=ReadTool().spec)
    emit("④ Query._step_act 构造 ToolInvocation（送权限流水线）：")
    emit(f"   arguments = {inv.arguments!r}")
    emit("")

    registry = ToolRegistry()
    registry.register(ReadTool())
    ctx = ToolContext(
        session_id="sess-demo",
        turn_index=1,
        cwd=str(workdir),
        project_root=str(workdir),
        config=Config(),
        artifact_dir=str(workdir / ".myagent"),
        permission_checked=True,
        call_id=call.id,
    )
    tool_result = await registry.execute(inv, ctx)
    emit("⑤ ToolRegistry.execute() 产出 ToolResult：")
    emit(f"   ok    = {tool_result.ok}")
    emit(f"   error = {tool_result.error!r}")
    emit(f"   content= {tool_result.content[:120]!r}")
    emit("")

    message = Message(
        role="tool",
        content=tool_result.as_model_text(),
        tool_call_id=call.id,
        name=call.name,
    )
    emit("⑥ 回填给模型的 role='tool' 消息 content：")
    emit(f"   {message.content!r}")
    emit("")


async def main() -> int:
    """跑三个案例。

    Returns:
        退出码。
    """
    workdir = ROOT / ".tmp" / "demo-arg-flow"
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "hello.txt").write_text("hello world\n", encoding="utf-8")
    schema = ReadTool().spec.parameters

    await run_case(
        "A：markdown 围栏 + 尾逗号（应修复后正常执行）",
        '```json\n{"file_path": "hello.txt",}\n```',
        workdir=workdir,
        schema=schema,
    )
    await run_case(
        "B：字符串未闭合（修复器拒绝凭空补全 → INVALID）",
        '{"file_path": "hello.txt',
        workdir=workdir,
        schema=schema,
    )
    await run_case(
        "C：JSON 合法但类型不符（schema 校验挡下 → INVALID）",
        json.dumps({"file_path": 123}, ensure_ascii=False),
        workdir=workdir,
        schema=schema,
    )

    (ROOT / "demo_out.txt").write_text("\n".join(OUT), encoding="utf-8")
    print("written")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
