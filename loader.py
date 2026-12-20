import os
from datetime import datetime
from llama_index.core import SimpleDirectoryReader


def make_metadata(tool_name):
    def get_meta(file_path):
        return {
            "tool": tool_name,
            "file_name": os.path.basename(file_path),
            "file_path": os.path.abspath(file_path),
            "last_modified": datetime.fromtimestamp(os.path.getmtime(file_path)).isoformat(),
        }
    return get_meta


def load_documents():
    kiro_docs = SimpleDirectoryReader(
        input_dir="../streeng_kiro",
        required_exts=[".md"],
        file_metadata=make_metadata("kiro"),
    ).load_data()

    claude_docs = SimpleDirectoryReader(
        input_dir="../libary_app",
        recursive=True,
        required_exts=[".md"],
        exclude_hidden=False,
        exclude=["venv/**", ".git/**", "**/.pytest_cache/**"],
        file_metadata=make_metadata("claude_code"),
    ).load_data()

    return kiro_docs + claude_docs