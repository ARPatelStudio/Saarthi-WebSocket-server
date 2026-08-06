import json
import logging
import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from typing import List

# Setup Logging for Render Dashboard
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("JarvisOmniServer")

# FastAPI App Initialization
app = FastAPI(title="Saarthi Live Omni-Engine", version="2.0")

# CORS Middleware (To allow cross-device and admin panel access if needed)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ConnectionManager:
    """
    WebSocket connections ko manage karne ka master class.
    Yeh active phones (clients) ka track rakhega.
    """
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(f"🟢 New Client Connected. Total active: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
            logger.info(f"🔴 Client Disconnected. Total active: {len(self.active_connections)}")

    async def send_json(self, message: dict, websocket: WebSocket):
        try:
            await websocket.send_json(message)
        except Exception as e:
            logger.error(f"Failed to send message: {e}")

manager = ConnectionManager()

@app.get("/")
async def root():
    return {"status": "Supreme Mainframe is Online.", "service": "WebSocket Audio Streaming API"}

@app.websocket("/ws/live_chat")
async def live_chat_endpoint(websocket: WebSocket):
    """
    Yeh wahi endpoint hai jahan Android ka LiveAudioEngine judega.
    URL: wss://<aapka-naya-render-url>.onrender.com/ws/live_chat
    """
    await manager.connect(websocket)
    try:
        while True:
            # 1. Android se JSON data receive karna
            raw_data = await websocket.receive_text()
            payload = json.loads(raw_data)
            
            msg_type = payload.get("type")

            # --------------------------------------------------------
            # 🫀 HEARTBEAT LISTENER: Render ka 100s timeout beat karne ke liye
            # --------------------------------------------------------
            if msg_type == "heartbeat":
                logger.info("💓 Heartbeat received from Android.")
                # Respond to Android so the connection stays fully active
                await manager.send_json({
                    "type": "heartbeat_ack",
                    "status": "alive"
                }, websocket)

            # --------------------------------------------------------
            # 🔐 INIT LISTENER: Jab Android pehli baar connect hota hai
            # --------------------------------------------------------
            elif msg_type == "init":
                client_name = payload.get("client", "Unknown")
                logger.info(f"🛠️ Handshake successful with: {client_name}")
                await manager.send_json({
                    "type": "system",
                    "reply": "Connection established with Supreme Mainframe.",
                    "action": "NONE"
                }, websocket)

            # --------------------------------------------------------
            # 🎤 AUDIO STREAM LISTENER: Raw Audio Chunks Processing
            # --------------------------------------------------------
            elif msg_type == "audio_stream":
                base64_audio = payload.get("data")
                logger.info("🎵 Audio chunk received.")
                
                # Boss, yahan par hum future mein Base64 audio decode karke
                # Groq Whisper API (STT) ko async bhejna shuru karenge.
                # Abhi ke liye ACK bhej rahe hain taaki pipeline test ho sake.
                
                await asyncio.sleep(0.1) # Simulating AI processing delay
                await manager.send_json({
                    "type": "ai_response",
                    "reply": "Boss, audio stream receive ho rahi hai. AI routing pending hai.",
                    "action": "NONE"
                }, websocket)

            # --------------------------------------------------------
            # 💬 TEXT COMMAND LISTENER: Normal Text Fallback
            # --------------------------------------------------------
            elif msg_type == "text_command":
                user_text = payload.get("data")
                logger.info(f"💬 Text command received: {user_text}")
                
                # Yahan LLM (Llama 3.3) processing hogi
                await manager.send_json({
                    "type": "ai_response",
                    "reply": f"Ji boss, maine command receive kar li hai: '{user_text}'",
                    "action": "NONE"
                }, websocket)

            else:
                logger.warning(f"⚠️ Unknown message type: {msg_type}")

    except WebSocketDisconnect:
        logger.warning("⚠️ WebSocket disconnected cleanly by the client.")
        manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"💀 WebSocket Exception: {e}")
        manager.disconnect(websocket)

if __name__ == "__main__":
    import uvicorn
    # Local testing ke liye: uvicorn main:app --host 0.0.0.0 --port 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)
