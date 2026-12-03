"""Headless TUI smoke test: commands, completion, load, one chat turn (uses a compressed model in $LZLLM_HOME).

  python tests/test_tui.py [model] [screenshot-dir]"""
import asyncio, sys
from lzllm.tui import LzllmApp, Prompt

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen2.5-0.5B-Instruct-speed"
SHOT = sys.argv[2] if len(sys.argv) > 2 else None


async def main():
    app = LzllmApp()
    async with app.run_test(size=(120, 36)) as pilot:
        inp = app.query_one(Prompt)

        async def type_(line, enter=True):
            inp.value = line; inp.cursor_position = len(line)
            await pilot.pause(0.2)
            if enter: await pilot.press("enter"); await pilot.pause(0.3)

        for _ in range(60):                          # GPU detection runs in a worker
            await pilot.pause(0.5)
            if app.gpus is not None: break
        await type_("/lo", enter=False); await pilot.press("tab")
        print("complete '/lo' ->", repr(inp.value))
        await type_(f"/load {MODEL[:6]}", enter=False); await pilot.press("tab")
        print(f"complete model ->", repr(inp.value))
        await type_("/list")
        await type_("/set temperature 0"); await type_("/set max_tokens 40")
        await type_("/bogus")
        await type_(f"/load {MODEL} --ctx 4096")
        for _ in range(240):
            await pilot.pause(0.5)
            if app.engine is not None and "gpu" not in app.busy: break
        print("loaded:", app.model_name, "busy:", app.busy)
        await type_("富士山の高さは？")
        for _ in range(240):
            await pilot.pause(0.5)
            if len(app.messages) >= 2 and "gpu" not in app.busy: break
        print("reply:", app.messages[-1]["content"][:200])
        print("status:", app.query_one("#status").render())
        if SHOT:
            app.save_screenshot("tui.svg", path=SHOT)

asyncio.run(main())
