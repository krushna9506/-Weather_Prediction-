"""
Hugging Face Spaces entrypoint (Gradio SDK, CPU Basic 16 GB RAM).
Serves the built React TSX frontend + FastAPI 10-model ML backend on port 7860.
"""

import os
import uvicorn
from api import app

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
