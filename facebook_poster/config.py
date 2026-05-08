import os
from dotenv import load_dotenv

# Load environment variables from the root .env file
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

FB_APP_ID = os.getenv("FB_APP_ID")
FB_APP_SECRET = os.getenv("FB_APP_SECRET")
REDIRECT_URI = os.getenv("FB_REDIRECT_URI", "http://localhost:8101/callback")

# Add your long-lived User Access Token here to skip the login redirect
FB_USER_ACCESS_TOKEN = os.getenv("FB_USER_ACCESS_TOKEN")
