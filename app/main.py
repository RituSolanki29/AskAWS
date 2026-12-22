from fastapi import FastAPI

app = FastAPI(
    title="AskAWS API",
    description="AI-powered AWS Cloud Troubleshooting Assistant",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Welcome to AskAWS!",
        "status": "Application is running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "AskAWS"
    }