import re
import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
src_dir = root_dir / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from gym_support.server import app as fastapi_app

async def app(scope, receive, send):
    if scope["type"] == "http":
        path = scope.get("path", "")
        # Strip internal handler prefix and /api prefixes
        if path.startswith("/api/index.py"):
            path = path[len("/api/index.py"):] or "/"
        
        path = re.sub(r"^(/api)+", "", path) or "/"
        if not path.startswith("/"):
            path = "/" + path

        scope["path"] = path

    await fastapi_app(scope, receive, send)
