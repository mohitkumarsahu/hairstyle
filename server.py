import os
import uvicorn
from fastapi import FastAPI
from main import app as main_app
from facebook_poster.fb_server import app as fb_app

# Create the master app
app = FastAPI(title="Unified StyleMorph AI Server")

# Mount the Facebook service under the /fb prefix
# This allows it to run on the same port as the main app
app.mount("/fb", fb_app)

# Mount the main application routes
# Note: We mount main_app after fb_app or use specific route merging 
# since main_app also has a root "/" route.
app.mount("/", main_app)

if __name__ == "__main__":
    # Hugging Face Spaces provides the PORT environment variable (default 7860)
    port = int(os.getenv("PORT", 7860))
    # We use 0.0.0.0 to allow external access within the container
    uvicorn.run(app, host="0.0.0.0", port=port)
