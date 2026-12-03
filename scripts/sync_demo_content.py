from __future__ import annotations

from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_script(script_name: str) -> None:
    script_path = PROJECT_ROOT / "scripts" / script_name
    print("=" * 70)
    print(f"执行内容同步：{script_name}")

    subprocess.run(
        [sys.executable, str(script_path)],
        cwd=PROJECT_ROOT,
        check=True,
    )


def main() -> None:
    run_script("seed_demo_faq.py")
    run_script("ingest_documents.py")
    print("=" * 70)
    print("FAQ和文档知识库同步完成")
    print("重启app.py后生效")


if __name__ == "__main__":
    main()
