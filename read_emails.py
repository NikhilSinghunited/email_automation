import os
import base64
import re
from bs4 import BeautifulSoup
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
 
CLIENT_SECRET_FILE = "credentials.json"
TOKEN_FILE = "token.json"
SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
 
def authenticate_gmail():
    creds = None
    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)
 
    if not creds or not creds.valid:
        flow = InstalledAppFlow.from_client_secrets_file(CLIENT_SECRET_FILE, SCOPES)
        creds = flow.run_local_server(port=8080)
        with open(TOKEN_FILE, "w") as token:
            token.write(creds.to_json())
 
    return creds
 
def get_gmail_service():
    creds = authenticate_gmail()
    return build("gmail", "v1", credentials=creds)
 
def clean_body(raw_body):
    """Strip HTML tags and keep readable text."""
    if not raw_body:
        return ""
    # Detect if it's HTML
    if "<html" in raw_body.lower():
        soup = BeautifulSoup(raw_body, "html.parser")
        text = soup.get_text()
        text = re.sub(r"\n\s*\n", "\n\n", text)  # clean extra newlines
        return text.strip()
    return raw_body.strip()
def _extract_body_from_payload(payload):
    """Prefer text/plain, fallback to text/html. Handles nested parts."""
    def decode(part_body):
        data = part_body.get("data")
        if not data:
            return ""
        return base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")

    mime = payload.get("mimeType", "")
    body = payload.get("body", {}) or {}

    # single-part
    if "data" in body and body["data"]:
        return decode(body)

    # multi-part
    parts = payload.get("parts", []) or []
    # try text/plain first
    for part in parts:
        if part.get("mimeType") == "text/plain":
            b = _extract_body_from_payload(part)
            if b:
                return b
    # fallback to text/html
    for part in parts:
        if part.get("mimeType") == "text/html":
            b = _extract_body_from_payload(part)
            if b:
                return b
    # nested multiparts (alternative/mixed)
    for part in parts:
        b = _extract_body_from_payload(part)
        if b:
            return b
    return ""

 
def read_emails(max_results=10, unread_only=False, inbox_only=True, q_extra=""):
    service = get_gmail_service()

    # Query build: Inbox + (optional) extras. UNREAD sirf tab jab unread_only=True
    q_parts = []
    if inbox_only:
        q_parts.append("in:inbox")           # Inbox tak limit
    if unread_only:
        q_parts.append("is:unread")          # sirf unread chahiye to
    if q_extra:
        q_parts.append(q_extra)              # e.g., 'category:primary' ya 'newer_than:3d'
    query = " ".join(q_parts).strip()

    results = service.users().messages().list(
        userId="me",
        maxResults=max_results,
        q=query,
        includeSpamTrash=False,
        labelIds=["INBOX"] if inbox_only else None
    ).execute()

    messages = results.get("messages", []) or []
    emails = []
    for msg in messages:
        msg_data = service.users().messages().get(userId="me", id=msg["id"]).execute()
        headers = msg_data["payload"]["headers"]
        subject = sender = None
        for h in headers:
            if h.get("name") == "Subject":
                subject = h.get("value")
            elif h.get("name") == "From":
                sender = h.get("value")

        body_text = clean_body(_extract_body_from_payload(msg_data["payload"]))
        emails.append({
            "id": msg["id"],
            "from": sender,
            "subject": subject,
            "snippet": msg_data.get("snippet", ""),
            "body": body_text
        })
    return emails

 
if __name__ == "__main__":
    emails = read_emails(10)
    for idx, email in enumerate(emails, 1):
        print(f"\n--- Email {idx} ---")
        print(f"From: {email['from']}")
        print(f"Subject: {email['subject']}")
        print(f"Body:\n{email['body']}...")  # Show first 500 chars clean
 