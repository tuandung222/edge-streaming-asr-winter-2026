"""Validate C++20 native CLI build/run, Quarto links, workflows, docs chunks & hygiene."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
import yaml

from edge_asr.paths import get_native_dir, get_project_root

_PY_BLOCK_RE = re.compile(r"```\{python[^}]*\}\n(.*?)```", re.DOTALL)
_MERMAID_RE = re.compile(r"```\{mermaid\}\n(.*?)```", re.DOTALL)


def _extract_hrefs(items: list) -> list[str]:
    out: list[str] = []
    for item in items:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict):
            if "href" in item and isinstance(item["href"], str):
                out.append(item["href"])
            if "contents" in item and isinstance(item["contents"], list):
                out.extend(_extract_hrefs(item["contents"]))
    return out


def test_native_cpp20_cli_builds_and_passes(tmp_path: Path) -> None:
    if not shutil.which("cmake"):
        pytest.skip("cmake not installed")
    build_dir = tmp_path / "build-native"
    subprocess.run(
        ["cmake", "-B", str(build_dir), "-S", str(get_native_dir()), "-DCMAKE_BUILD_TYPE=Release"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(["cmake", "--build", str(build_dir), "-j"], check=True, capture_output=True)
    res = subprocess.run(
        [str(build_dir / "edge_asr_cli")], check=True, capture_output=True, text=True
    )
    assert "status=PASS" in res.stdout
    assert "drops=0" in res.stdout
    assert "ctc_ok=1" in res.stdout


def test_quarto_config_and_workflows_valid() -> None:
    root = get_project_root()
    cfg = yaml.safe_load((root / "_quarto.yml").read_text(encoding="utf-8"))
    for rel in _extract_hrefs(cfg["website"]["sidebar"]["contents"]) + _extract_hrefs(
        cfg["website"]["navbar"]["left"]
    ):
        assert (root / rel).is_file(), f"Missing Quarto target: {rel}"

    wfs = sorted((root / ".github" / "workflows").glob("*.yml"))
    assert len(wfs) == 3
    for wf in wfs:
        data = yaml.safe_load(wf.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and "name" in data and "jobs" in data


def test_no_leaks_and_vietnamese_prose_hygiene() -> None:
    root = get_project_root()
    targets = (
        [root / "README.md", root / "index.qmd"]
        + sorted((root / "docs").glob("*.qmd"))
        + sorted((root / "reports").glob("*.qmd"))
        + sorted((root / "src").rglob("*.py"))
        + sorted((root / "labs").glob("*.py"))
        + sorted((root / "scripts").glob("*.py"))
        + sorted((root / "native").rglob("*.*"))
        + sorted(p for p in (root / "android").rglob("*") if p.is_file())
    )
    banned = [
        "zero-slop",
        "sạch quyền riêng tư",
        "sạch PII",
        "Hồi quy Chất lượng",
        "bắt hồi quy",
        "SoC dị thể",
        "kỹ thuật sản xuất",
        "mẫu mã",
        "chuyển hệ",
        "Quy tắc mang về",
        "thu hồi tiến trình",
        "mô hình phân tích",
        "Để ý điều gì trước khi chạy",
        "Rút ra gì?",
    ]
    for path in targets:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        assert "file://" not in text, f"file:// leak in {path.relative_to(root)}"
        assert "/Users/" not in text, f"/Users/ leak in {path.relative_to(root)}"
        if path.suffix in {".qmd", ".md"}:
            for phrase in banned:
                assert phrase not in text, f"Banned phrase '{phrase}' in {path.relative_to(root)}"
            cleaned = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
            assert "``" not in cleaned, f"Broken empty backticks in {path.relative_to(root)}"
            for mermaid in _MERMAID_RE.findall(text):
                assert "$0" not in mermaid, f"Unescaped $0 in Mermaid: {path.relative_to(root)}"


def _doc_qmds() -> list[Path]:
    return sorted((get_project_root() / "docs").glob("[0-9][0-9]-*.qmd"))


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive:UserWarning")
@pytest.mark.parametrize("qmd_path", _doc_qmds(), ids=lambda p: p.name)
def test_docs_depth_structure_and_python_chunks(
    qmd_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = qmd_path.read_text(encoding="utf-8")
    assert len(content.splitlines()) >= 170, f"{qmd_path.name} is too thin"
    assert "```{mermaid}" in content
    assert ".callout-warning" in content
    assert ".callout-tip" in content
    assert "<details>" in content
    assert "Tài liệu tham khảo" in content

    blocks = _PY_BLOCK_RE.findall(content)
    assert len(blocks) >= 2
    monkeypatch.setenv("MPLBACKEND", "Agg")
    prev_cwd = Path.cwd()
    ns: dict = {"__name__": "__main__"}
    try:
        os.chdir(qmd_path.parent)
        for idx, code in enumerate(blocks, 1):
            exec(compile(code, f"{qmd_path.name}#chunk{idx}", "exec"), ns)
    finally:
        plt.close("all")
        os.chdir(prev_cwd)
