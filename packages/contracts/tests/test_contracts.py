import subprocess
import sys

import pytest
from pydantic import ValidationError

from contracts import SpeakerEmbedding


def test_no_text_of_a_voice_embedding_shows_its_values():
    """They are biometric data (ADR-0013)."""
    vector = [0.7310731, 0.7310731]
    embedding = SpeakerEmbedding(speaker="SPEAKER_00", vector=vector, seconds=12)
    assert "10731" not in f"{embedding} {embedding!r}"

    with pytest.raises(ValidationError) as refused:
        SpeakerEmbedding.model_validate(
            {"speaker": vector, "vector": [vector], "seconds": 12}
        )
    assert "10731" not in f"{refused.value} {refused.value!r}"


BLOCK_TORCH = """
import sys

class BlockTorch:
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError(f"contracts must not import {name}")

sys.meta_path.insert(0, BlockTorch())
import contracts
"""


def test_imports_without_torch():
    # The workspace venv has torch, so hide it from the import system in a fresh interpreter.
    result = subprocess.run(
        [sys.executable, "-c", BLOCK_TORCH], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
