from fastapi import FastAPI, Request, HTTPException, Form
from fastapi.responses import RedirectResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import httpx
import base64
import os
import uuid
import json
try:
    from .config import FB_APP_ID, FB_APP_SECRET, REDIRECT_URI, FB_USER_ACCESS_TOKEN
except ImportError:
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from config import FB_APP_ID, FB_APP_SECRET, REDIRECT_URI, FB_USER_ACCESS_TOKEN

app = FastAPI(title="Facebook Poster Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/fetch_pages")
async def fetch_pages():
    """Fetch all managed pages using the stored FB_USER_ACCESS_TOKEN."""
    if not FB_USER_ACCESS_TOKEN or FB_USER_ACCESS_TOKEN == "YOUR_LONG_LIVED_ACCESS_TOKEN_HERE":
        raise HTTPException(status_code=400, detail="FB_USER_ACCESS_TOKEN is not configured in config.py")
    
    async with httpx.AsyncClient() as client:
        try:
            pages_resp = await client.get(
                "https://graph.facebook.com/v18.0/me/accounts",
                params={"access_token": FB_USER_ACCESS_TOKEN}
            )
            pages_data = pages_resp.json()
            
            if "error" in pages_data:
                return JSONResponse(status_code=400, content={"error": "Failed to fetch pages", "details": pages_data})
            
            # Return only id and name for selection
            return [{"id": p["id"], "name": p["name"]} for p in pages_data.get("data", [])]
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

@app.post("/post_multi")
async def post_multi(image_base64: str = Form(...), caption: str = Form(default=""), page_ids: str = Form(...)):
    """Post to multiple selected pages."""
    if not FB_USER_ACCESS_TOKEN or FB_USER_ACCESS_TOKEN == "YOUR_LONG_LIVED_ACCESS_TOKEN_HERE":
        raise HTTPException(status_code=400, detail="FB_USER_ACCESS_TOKEN is not configured")
    
    selected_ids = [pid.strip() for pid in page_ids.split(",") if pid.strip()]
    if not selected_ids:
        raise HTTPException(status_code=400, detail="No pages selected")

    # Fetch all pages to get their specific Page Access Tokens
    async with httpx.AsyncClient() as client:
        pages_resp = await client.get(
            "https://graph.facebook.com/v18.0/me/accounts",
            params={"access_token": FB_USER_ACCESS_TOKEN}
        )
        all_pages = pages_resp.json().get("data", [])
        
        # Filter for selected pages
        target_pages = [p for p in all_pages if p["id"] in selected_ids]
        
        if not target_pages:
            raise HTTPException(status_code=400, detail="Selected pages not found in managed accounts")

        # Convert base64 to bytes
        if "," in image_base64:
            header, encoded = image_base64.split(",", 1)
        else:
            encoded = image_base64
        img_bytes = base64.b64decode(encoded)

        results = []
        for page in target_pages:
            try:
                post_resp = await client.post(
                    f"https://graph.facebook.com/v18.0/{page['id']}/photos",
                    params={
                        "access_token": page['access_token'],
                        "caption": caption
                    },
                    files={"source": ("image.png", img_bytes, "image/png")}
                )
                res_data = post_resp.json()
                results.append({
                    "page": page["name"], 
                    "status": "success" if "id" in res_data else "error",
                    "id": res_data.get("id"),
                    "details": res_data if "id" not in res_data else None
                })
            except Exception as e:
                results.append({"page": page["name"], "status": "error", "error": str(e)})
        
        return {"results": results}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8101)
