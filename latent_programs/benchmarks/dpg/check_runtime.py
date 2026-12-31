"""Run in the separate CPython 3.8 judge venv, before fetching the model."""

import platform
import sys
from importlib import import_module, metadata
from pathlib import Path


def check_versions(pins, version=metadata.version):
    problems = []
    for line in pins.splitlines():
        if not line or line.startswith(("#", "--")):
            continue
        name, expected = line.split("==")
        try:
            actual = version(name)
        except metadata.PackageNotFoundError:
            actual = "absent"
        if actual != expected:
            problems.append(f"{name}: expected {expected}, found {actual}")
    if problems:
        raise RuntimeError("\n".join(problems))


def main():
    if (
        sys.version_info[:2] != (3, 8)
        or sys.platform != "linux"
        or platform.machine() != "x86_64"
    ):
        raise RuntimeError(
            "Use the isolated Linux x86-64 CPython 3.8 judge environment"
        )
    check_versions(Path(__file__).with_name("requirements-judge.txt").read_text())
    # ModelScope is lazy. Import the real entry point, including its OFA and
    # fairseq dependencies, rather than relying on 'import modelscope'.
    for name, symbol in (
        ("accelerate.utils", "gather_object"),
        ("modelscope.pipelines", "pipeline"),
        (
            "modelscope.pipelines.multi_modal.visual_question_answering_pipeline",
            "VisualQuestionAnsweringPipeline",
        ),
        ("modelscope.models.multi_modal.mplug.modeling_mplug", "MPlug"),
        ("modelscope.models.multi_modal.mplug.clip.clip", "load_from_config"),
    ):
        getattr(import_module(name), symbol)
        print("Imported", name, symbol, flush=True)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    # Exercise the CUDA runtime, including a real kernel on this architecture.
    torch.ones(1, device="cuda").add_(1)
    torch.cuda.synchronize()
    print("CUDA", torch.version.cuda, torch.cuda.get_device_name(0))


if __name__ == "__main__":
    main()
