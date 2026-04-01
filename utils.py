import os
#from dotenv import load_dotenv
import json
import base64
from google.auth.transport.requests import Request
from google.oauth2.service_account import Credentials


def authenticate():

    

    # Get project ID from environment variables
    PROJECT_ID = os.getenv("PROJECT_ID")

    return None, PROJECT_ID