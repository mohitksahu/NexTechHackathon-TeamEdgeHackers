# enhanced_camera_stream.py
from flask import Flask, Response, render_template_string, jsonify
import cv2
import threading
import time
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

class WebcamStreamer:
    def __init__(self, camera_index=0):
        self.camera_index = camera_index
        self.video = None
        self.lock = threading.Lock()
        self.is_streaming = False
        self.frame_count = 0
        
        self.initialize_camera()
    
    def initialize_camera(self):
        """Initialize the webcam"""
        try:
            self.video = cv2.VideoCapture(self.camera_index)
            
            if not self.video.isOpened():
                raise Exception(f"Cannot open camera {self.camera_index}")
            
            # Set optimal camera properties
            self.video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.video.set(cv2.CAP_PROP_FPS, 30)
            self.video.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce latency
            
            logger.info("Camera initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize camera: {e}")
            self.video = None
            return False
    
    def get_frame(self):
        """Capture and return a frame from the webcam"""
        if self.video is None:
            return None
        
        with self.lock:
            success, frame = self.video.read()
        
        if not success:
            logger.warning("Failed to read frame from camera")
            return None
        
        try: 
            # Encode frame as JPEG
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 85]
            result, encoded_img = cv2.imencode('.jpg', frame, encode_param)
            
            if result:
                self.frame_count += 1
                return encoded_img.tobytes()
            else:
                return None
                
        except Exception as e:
            logger.error(f"Error processing frame: {e}")
            return None
    
    def get_camera_info(self):
        """Get camera information"""
        if self.video is None:
            return None
        
        return {
            'width': int(self.video.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(self.video.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': int(self.video.get(cv2.CAP_PROP_FPS)),
            'frame_count': self.frame_count,
            'is_opened': self.video.isOpened()
        }
    
    def __del__(self):
        """Clean up resources"""
        if self.video is not None:
            self.video.release()

# Global camera instance
camera = WebcamStreamer()

def generate_frames():
    """Generator function for video frames"""
    while True:
        frame = camera.get_frame()
        if frame is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        else:
            # If no frame, wait a bit and try again
            time.sleep(0.1)

@app.route('/')
def index():
    """Main page with video stream"""
    html_template = '''
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Webcam Stream</title>
        <style>
            body {
                font-family: 'Arial', sans-serif;
                margin: 0;
                padding: 20px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
            }
            
            .container {
                max-width: 900px;
                margin: 0 auto;
                background: white;
                border-radius: 15px;
                padding: 30px;
                box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            }
            
            h1 {
                text-align: center;
                color: #333;
                margin-bottom: 30px;
            }
            
            .video-container {
                text-align: center;
                margin: 20px 0;
            }
            
            .video-frame {
                border: 3px solid #333;
                border-radius: 10px;
                max-width: 100%;
                height: auto;
                box-shadow: 0 5px 15px rgba(0,0,0,0.3);
            }
            
            .info-panel {
                background: #f8f9fa;
                padding: 20px;
                border-radius: 8px;
                margin: 20px 0;
            }
            
            .status {
                display: flex;
                justify-content: space-between;
                margin: 10px 0;
            }
            
            .refresh-btn {
                background: #667eea;
                color: white;
                border: none;
                padding: 10px 20px;
                border-radius: 5px;
                cursor: pointer;
                font-size: 16px;
                margin: 10px 5px;
            }
            
            .refresh-btn:hover {
                background: #5a6fd8;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>📹 Live Webcam Stream</h1>
            
            <div class="video-container">
                <img class="video-frame" src="/video_feed" alt="Webcam feed">
            </div>
            
            <div class="info-panel">
                <h3>Stream Information</h3>
                <div class="status">
                    <span><strong>URL:</strong></span>
                    <span>http://localhost:5000</span>
                </div>
                <div class="status">
                    <span><strong>Video Feed:</strong></span>
                    <span>http://localhost:5000/video_feed</span>
                </div>
                <div class="status">
                    <span><strong>Status:</strong></span>
                    <span id="status">🟢 Streaming</span>
                </div>
            </div>
            
            <div style="text-align: center;">
                <button class="refresh-btn" onclick="location.reload()">🔄 Refresh</button>
                <button class="refresh-btn" onclick="checkStatus()">📊 Check Status</button>
            </div>
        </div>
        
        <script>
            function checkStatus() {
                fetch('/status')
                    .then(response => response.json())
                    .then(data => {
                        const statusEl = document.getElementById('status');
                        if (data.camera_available) {
                            statusEl.innerHTML = '🟢 Streaming - Frame: ' + data.frame_count;
                        } else {
                            statusEl.innerHTML = '🔴 Camera not available';
                        }
                    })
                    .catch(error => {
                        console.error('Error:', error);
                        document.getElementById('status').innerHTML = '🔴 Error checking status';
                    });
            }
            
            // Auto-refresh status every 5 seconds
            setInterval(checkStatus, 5000);
        </script>
    </body>
    </html>
    '''
    return render_template_string(html_template)

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def status():
    """API endpoint to check camera status"""
    camera_info = camera.get_camera_info()
    
    if camera_info:
        return jsonify({
            'camera_available': True,
            'width': camera_info['width'],
            'height': camera_info['height'],
            'fps': camera_info['fps'],
            'frame_count': camera_info['frame_count'],
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
        })
    else:
        return jsonify({
            'camera_available': False,
            'error': 'Camera not accessible',
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
        })

if __name__ == '__main__':
    print("=" * 50)
    print("🚀 Starting Webcam Stream Server")
    print("=" * 50)
    print("📷 Initializing camera...")
    
    if camera.video is not None:
        print("✅ Camera initialized successfully")
        print("🌐 Server starting on: http://localhost:5000")
        print("📺 Video feed URL: http://localhost:5000/video_feed")
        print("📊 Status API: http://localhost:5000/status")
        print("=" * 50)
        print("Press Ctrl+C to stop the server")
        
        try:
            app.run(host='localhost', port=5000, debug=False, threaded=True)
        except KeyboardInterrupt:
            print("\n🛑 Server stopped by user")
        except Exception as e:
            print(f"❌ Server error: {e}")
    else:
        print("❌ Failed to initialize camera")
        print("Please check if your webcam is connected and not being used by another application")